import os
import shutil
import tempfile
from typing import List, Dict, Any, Optional

from profuse.data.dataset import ProteinDataset
from profuse.models.baselines.alignment_based import AlignmentBasedBaseline
from profuse.models.baselines.utils import (
    check_executable,
    run_command_with_error_handling,
)


class FoldseekBaseline(AlignmentBasedBaseline):
    """
    Foldseek-based baseline.

    This class matches the Foldseek CLI interface but deliberately does NOT
    implement how structures are collected from the ProteinDataset.

    You must provide:
      - db_input_dir: directory or file suitable for `foldseek createdb` for TRAIN structures
      - query_input_dir: directory containing query structure files, where each query
        is looked up as:  <query_input_dir>/<protein_id><structure_suffix>

    Example:
        db_input_dir = "/path/to/train_structures"        # contains train PDB/mmCIF
        query_input_dir = "/path/to/query_structures"     # contains test PDB/mmCIF
        structure_suffix = ".cif"  # or ".pdb"
    """

    def __init__(
        self,
        max_predictions: int = -1,
        scoring_scheme: str = "bitscore",
        k: int = 1000,
        coverage_threshold: Optional[float] = None,
        evalue_threshold: float = 1e-3,
        sensitivity: float = 9.5,
        foldseek_exe: str = "foldseek",
        outfmt: str = "query,target,evalue,bits,qcov,pident,qlen,tlen,alnlen",
        work_dir: str = "./models/baselines/foldseek",
        db_basename: str = "foldseek_db",
        db_input_dir: str | None = None,
        query_input_dir: str | None = None,
        structure_suffix: str = ".pdb",
    ):
        """
        Args:
            max_predictions: Max GO terms to return.
            scoring_scheme: Name of scoring scheme (see scoring_schemes.py).
            k: Top-k hits to consider per query.
            coverage_threshold: Minimum query coverage (fraction, 0–1).
            evalue_threshold: E-value cutoff for Foldseek search.
            sensitivity: Foldseek -s parameter (float).
            foldseek_exe: Foldseek executable (default: "foldseek").
            outfmt: Foldseek --format-output string (must include fields
                    compatible with AlignmentHit, e.g. qcov,pident,qlen,tlen,alnlen).
            work_dir: Directory to store DB and tmp files.
            db_basename: Basename for Foldseek DB.
            db_input_dir: Path to structure collection for training DB.
                         This is passed to `foldseek createdb` as input.
            query_input_dir: Directory containing structure files for queries.
            structure_suffix: Suffix appended to protein_id for query structure
                              files, e.g. ".pdb" or ".cif".
        """
        super().__init__(
            max_predictions=max_predictions,
            scoring_scheme=scoring_scheme,
            k=k,
            coverage_threshold=coverage_threshold,
            evalue_threshold=evalue_threshold,
            work_dir=work_dir,
            db_basename=db_basename,
        )

        self.sensitivity = float(sensitivity)
        self.foldseek_exe = check_executable(foldseek_exe)
        self.outfmt = outfmt

        self.db_input_dir = db_input_dir
        self.query_input_dir = query_input_dir
        self.structure_suffix = structure_suffix

    # ------------------------------------------------------------------ #
    # Database creation
    # ------------------------------------------------------------------ #

    def _build_database(self, train_data: ProteinDataset) -> None:
        """
        Build Foldseek database from training structures.

        NOTE:
            We do NOT derive structures from `train_data` here.
            Instead, you must set `self.db_input_dir` to something Foldseek
            can consume (e.g., a directory with PDB/mmCIF files, or a fasta/struct list).

            Command used:
                foldseek createdb <db_input_dir> <db_path>
        """
        if self.db_input_dir is None:
            raise RuntimeError(
                "FoldseekBaseline requires `db_input_dir` to be set to a directory "
                "or file that Foldseek can index. "
                "Example: a directory of PDB/mmCIF files for the training set."
            )

        # db_input_dir can be a directory or a file; Foldseek handles it.
        run_command_with_error_handling(
            [
                self.foldseek_exe,
                "createdb",
                self.db_input_dir,
                self.db_path,
            ],
            "create Foldseek database",
        )

    # ------------------------------------------------------------------ #
    # Alignment search
    # ------------------------------------------------------------------ #

    def _run_alignment_search(self, query_seq: str, query_id: str) -> List[Dict[str, Any]]:
        """
        Run Foldseek search for a single query protein.

        NOTE:
            `query_seq` is unused here; we rely entirely on structures.
            The query structure is expected at:
                <query_input_dir>/<query_id><structure_suffix>

            Command sequence:
                foldseek createdb <query_struct> <query_db>
                foldseek search   <query_db> <db_path> <aln_db> <tmp_dir> -e ... -s ...
                foldseek convertalis <query_db> <db_path> <aln_db> result.tsv --format-output <outfmt>
        """
        if self.query_input_dir is None:
            raise RuntimeError(
                "FoldseekBaseline requires `query_input_dir` to be set to a directory "
                "containing query structure files named '<protein_id><structure_suffix>'."
            )

        query_struct = os.path.join(self.query_input_dir, f"{query_id}{self.structure_suffix}")
        if not os.path.exists(query_struct):
            raise FileNotFoundError(
                f"Foldseek query structure for '{query_id}' not found at {query_struct}"
            )

        tmp = tempfile.mkdtemp(prefix=f"foldseek_{query_id}_", dir=self.work_dir)

        query_db = os.path.join(tmp, "query_db")
        aln_db = os.path.join(tmp, "aln_db")
        result_tsv = os.path.join(tmp, "result.tsv")

        try:
            # 1) Create query DB
            run_command_with_error_handling(
                [self.foldseek_exe, "createdb", query_struct, query_db],
                "create Foldseek query DB",
                success_message=None,
            )

            # 2) Search
            tmp_search_dir = os.path.join(tmp, "tmp")
            os.makedirs(tmp_search_dir, exist_ok=True)

            run_command_with_error_handling(
                [
                    self.foldseek_exe,
                    "search",
                    query_db,
                    self.db_path,
                    aln_db,
                    tmp_search_dir,
                    "-e",
                    str(self.evalue_threshold),
                    "-s",
                    str(self.sensitivity),
                    "--max-seqs",
                    str(self.k + 10),
                ],
                "Foldseek search",
                success_message=None,
            )

            # 3) Convert alignments ⇒ TSV
            run_command_with_error_handling(
                [
                    self.foldseek_exe,
                    "convertalis",
                    query_db,
                    self.db_path,
                    aln_db,
                    result_tsv,
                    "--format-output",
                    self.outfmt,
                ],
                "Foldseek convertalis",
                success_message=None,
            )

            hits: List[Dict[str, Any]] = []

            if os.path.exists(result_tsv):
                with open(result_tsv) as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue

                        parts = line.split("\t")
                        if len(parts) < 9:
                            continue

                        (
                            qseqid,
                            sseqid,
                            evalue,
                            bits,
                            qcov,
                            pident,
                            qlen,
                            tlen,
                            alnlen,
                        ) = parts[:9]

                        # exclude self-hits
                        if sseqid == query_id:
                            continue

                        hit = {
                            "qseqid": qseqid,
                            "sseqid": sseqid,
                            "bitscore": float(bits),
                            "evalue": float(evalue),
                            # Foldseek/MMSeqs2-style: qcov/pident often in [0,1]; multiply to percent
                            "pident": float(pident) * 100.0,
                            "qcovs": float(qcov) * 100.0,
                            "qlen": int(qlen),
                            "slen": int(tlen),
                            "length": int(alnlen),
                        }
                         
                        if self.coverage_threshold is not None:
                            hits.append(hit)
                        else:
                            if hit["qcovs"] >= self.coverage_threshold * 100.0:
                                hits.append(hit)

            return hits

        finally:
            shutil.rmtree(tmp, ignore_errors=True)
