import os
import shutil
import tempfile
from typing import List, Dict, Any, Optional, Literal

from profuse.data.dataset import ProteinDataset
from profuse.models.baselines.alignment_based import AlignmentBasedBaseline
from profuse.models.baselines.utils import (
    check_executable,
    run_command_with_error_handling,
)

_VALID_SIMILARITY_METRICS = ("pident", "tm_score")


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
        outfmt: str = "query,target,evalue,bits,qcov,pident,qlen,tlen,alnlen,alntmscore",
        work_dir: str = "./models/baselines/foldseek",
        db_basename: str = "foldseek_db",
        db_input_dir: str | None = None,
        query_input_dir: str | None = None,
        structure_suffix: str = ".pdb",
        similarity_metric: str = "pident",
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
            outfmt: Foldseek --format-output string.  Must contain the fields
                    used by AlignmentHit.  Default includes ``alntmscore`` so
                    TM-score is always available.
            work_dir: Directory to store DB and tmp files.
            db_basename: Basename for Foldseek DB.
            db_input_dir: Path to structure collection for training DB.
                         This is passed to `foldseek createdb` as input.
            query_input_dir: Directory containing structure files for queries.
            structure_suffix: Suffix appended to protein_id for query structure
                              files, e.g. ".pdb" or ".cif".
            similarity_metric: Which structural metric to expose per hit.
                               ``"pident"`` (default) uses percent identity;
                               ``"tm_score"`` uses Foldseek's alntmscore (0–1).
                               When ``"tm_score"`` is selected, ``alntmscore``
                               must be present in *outfmt* and the scoring
                               scheme should be ``"tm_score"`` or
                               ``"max_tm_score"``.
        """
        if similarity_metric not in _VALID_SIMILARITY_METRICS:
            raise ValueError(
                f"similarity_metric must be one of {_VALID_SIMILARITY_METRICS}, "
                f"got '{similarity_metric}'."
            )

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
        self.similarity_metric = similarity_metric

        # Validate that alntmscore is in outfmt when tm_score is selected
        if similarity_metric == "tm_score" and "alntmscore" not in outfmt.split(","):
            raise ValueError(
                "similarity_metric='tm_score' requires 'alntmscore' to be present "
                "in outfmt. Add 'alntmscore' to the outfmt string."
            )

        self.db_input_dir = db_input_dir
        self.query_input_dir = query_input_dir
        self.structure_suffix = structure_suffix

        # Pre-compute field index map for TSV parsing
        self._outfmt_fields: List[str] = outfmt.split(",")
        self._field_idx: Dict[str, int] = {f: i for i, f in enumerate(self._outfmt_fields)}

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
    # TSV row → hit dict
    # ------------------------------------------------------------------ #

    def _parse_hit_row(self, parts: List[str], query_id: str) -> Optional[Dict[str, Any]]:
        """
        Parse one TSV row output by ``foldseek convertalis`` into a raw hit dict.

        Returns ``None`` if the row is malformed or is a self-hit.
        """
        idx = self._field_idx
        n = len(self._outfmt_fields)
        if len(parts) < n:
            return None

        try:
            qseqid = parts[idx["query"]]
            sseqid = parts[idx["target"]]

            if sseqid == query_id:
                return None  # skip self-hit

            hit: Dict[str, Any] = {
                "qseqid": qseqid,
                "sseqid": sseqid,
                "bitscore": float(parts[idx["bits"]]),
                "evalue": float(parts[idx["evalue"]]),
                "pident": float(parts[idx["pident"]]),   # already 0–100
                "qcovs": float(parts[idx["qcov"]]),       # already 0–100
                "qlen": int(parts[idx["qlen"]]),
                "slen": int(parts[idx["tlen"]]),
                "length": int(parts[idx["alnlen"]]),
                "tm_score": float(parts[idx["alntmscore"]]) if "alntmscore" in idx else None,
            }
        except (ValueError, KeyError):
            return None

        # Coverage filter (threshold is in 0–1 range, qcovs is 0–100)
        if self.coverage_threshold is not None:
            if hit["qcovs"] < self.coverage_threshold * 100.0:
                return None

        return hit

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
                    "-e", str(self.evalue_threshold),
                    "-s", str(self.sensitivity),
                    "--max-seqs", str(self.k + 10),
                    "-a",   # required for backtrace (needed by alntmscore, qcov, pident etc.)
                ],
                "Foldseek search",
            )

            # 3) Convert alignments → TSV
            run_command_with_error_handling(
                [
                    self.foldseek_exe,
                    "convertalis",
                    query_db,
                    self.db_path,
                    aln_db,
                    result_tsv,
                    "--format-output", self.outfmt,
                ],
                "Foldseek convertalis",
            )

            hits: List[Dict[str, Any]] = []

            if os.path.exists(result_tsv):
                with open(result_tsv) as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        hit = self._parse_hit_row(line.split("\t"), query_id)
                        if hit is not None:
                            hits.append(hit)

            return hits

        finally:
            shutil.rmtree(tmp, ignore_errors=True)
