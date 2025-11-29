import os
import shutil
import tempfile
import logging
from typing import List, Dict, Any, Union, Optional

from profuse.data.dataset import ProteinDataset
from profuse.models.baselines.alignment_based import AlignmentBasedBaseline
from profuse.models.baselines.utils import (
    write_fasta_from_dataset,
    check_executable,
    run_command_with_error_handling,
)


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MMSeqs2Baseline(AlignmentBasedBaseline):
    """
    MMSeqs2 search baseline.
    """

    SENSITIVITY_MAP = {
        "fast": 1.0,
        "mid-sensitive": 4.0,
        "sensitive": 5.7,
        "more-sensitive": 7.5,
        "ultra-sensitive": 10,
    }

    def __init__(
        self,
        scoring_scheme: str = "bitscore",
        k: Optional[int] = None,
        coverage_threshold: Optional[float] = None,
        evalue_threshold: Optional[float] = None,
        sensitivity: Optional[Union[float, str]] = None,
        max_predictions: Optional[int] = -1,
        mmseqs_exe: str = "mmseqs",
        outfmt: str = "query,target,evalue,bits,qcov,pident,qlen,tlen,alnlen",
        work_dir: str = "./models/baselines/mmseqs2",
        db_basename: str = "mmseqs2_db",
    ):

        if k is None:
            k = 300   # MMseqs default
        if evalue_threshold is None:
            evalue_threshold = 1e-3
        if max_predictions is None:
            max_predictions = -1
        if sensitivity is None:
            sensitivity = 7.5  # or map from SENSITIVITY_MAP if string
    
      
        if isinstance(sensitivity, str):
            if sensitivity not in self.SENSITIVITY_MAP:
                raise ValueError(
                    f"Invalid MMSeqs2 sensitivity '{sensitivity}'. "
                    f"Valid options: {list(self.SENSITIVITY_MAP.keys())} "
                    f"or numeric value."
                )
            sensitivity = self.SENSITIVITY_MAP[sensitivity]

        try:
            self.sensitivity = float(sensitivity)
        except Exception:
            raise ValueError(f"MMSeqs2 sensitivity must be numeric, got: {sensitivity}")
        
        super().__init__(
            max_predictions=max_predictions,
            scoring_scheme=scoring_scheme,
            k=k,
            coverage_threshold=coverage_threshold,
            evalue_threshold=evalue_threshold,
            work_dir=work_dir,
            db_basename=db_basename,
        )

        self.sensitivity = sensitivity
        self.mmseqs_exe = check_executable(mmseqs_exe)
        self.outfmt = outfmt

        logger.info(f"Initialized MMSeqs2Baseline with parameters: "
                    f"scoring_scheme={scoring_scheme}, k={k}, "
                    f"coverage_threshold={coverage_threshold}, "
                    f"evalue_threshold={evalue_threshold}, "
                    f"sensitivity={self.sensitivity}, "
                    f"max_predictions={max_predictions}, "
                    f"work_dir={work_dir}, db_basename={db_basename}")
    

    # ------------------------------------------------------------------ #
    # Database creation
    # ------------------------------------------------------------------ #

    def _build_database(self, train_data: ProteinDataset):
        fasta_path = os.path.join(self.work_dir, f"{self.db_basename}.fasta")
        write_fasta_from_dataset(fasta_path, train_data)

        cmd = [self.mmseqs_exe, "createdb", fasta_path, self.db_path]
        run_command_with_error_handling(cmd, "create MMSeqs2 database")

    # ------------------------------------------------------------------ #
    # Alignment search
    # ------------------------------------------------------------------ #

    def _run_alignment_search(self, query_seq: str, query_id: str) -> List[Dict[str, Any]]:
        # Use system temp directory instead of work_dir to avoid noexec mount issues
        tmp = tempfile.mkdtemp(prefix=f"mmseqs_{query_id}_")

        query_fasta = os.path.join(tmp, "query.fasta")
        with open(query_fasta, "w") as f:
            f.write(f">{query_id}\n{query_seq}\n")

        query_db = os.path.join(tmp, "query_db")
        result_db = os.path.join(tmp, "result_db")
        result_tsv = os.path.join(tmp, "result.tsv")

        try:
            run_command_with_error_handling([self.mmseqs_exe, "createdb", query_fasta, query_db],
                                            "create query DB", None)

            tmp_search_dir = os.path.join(tmp, "tmp")
            os.makedirs(tmp_search_dir, exist_ok=True)

            run_command_with_error_handling([
                self.mmseqs_exe,
                "search",
                query_db,
                self.db_path,
                result_db,
                tmp_search_dir,
                "-e", str(self.evalue_threshold),
                "-s", str(self.sensitivity),
                "--max-seqs", str(self.k),
            ], "MMSeqs2 search", None)

            run_command_with_error_handling([
                self.mmseqs_exe,
                "convertalis",
                query_db,
                self.db_path,
                result_db,
                result_tsv,
                "--format-output", self.outfmt,
            ], "convertalis", None)

            hits = []
            with open(result_tsv) as f:
                for line in f:
                    if not line.strip():
                        continue

                    parts = line.split("\t")
                    if len(parts) < 9:
                        continue

                    qseqid, sseqid, evalue, bits, qcov, pident, qlen, tlen, alnlen = parts[:9]
                    if sseqid == query_id:
                        continue

                    hit = {
                        "qseqid": qseqid,
                        "sseqid": sseqid,
                        "bitscore": float(bits),
                        "evalue": float(evalue),
                        "pident": float(pident) * 100,
                        "qcovs": float(qcov) * 100,
                        "qlen": int(qlen),
                        "slen": int(tlen),
                        "length": int(alnlen),
                    }
                    if self.coverage_threshold is None:
                       hits.append(hit)  # If no coverage threshold is set, accept all hits
                    else:
                       if hit["qcovs"] >= self.coverage_threshold * 100:
                           hits.append(hit)

            return hits

        finally:
            shutil.rmtree(tmp, ignore_errors=True)
