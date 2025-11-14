import os
import shutil
import tempfile
import logging 
from typing import List, Dict, Any, Optional

from profuse.data.dataset import ProteinDataset
from profuse.models.baselines.alignment_based import AlignmentBasedBaseline
from profuse.models.baselines.utils import (
    write_fasta_from_dataset,
    check_executable,
    run_command_with_error_handling,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BlastBaseline(AlignmentBasedBaseline):
    """
    BLAST-based baseline. Produces standard hit-dicts for scoring.py.
    """

    def __init__(
        self,
        scoring_scheme: str = "bitscore",
        k: Optional[int] = None,
        coverage_threshold: Optional[float] = None,
        evalue_threshold: Optional[float] = None,
        max_predictions: Optional[int] = None,
        blast_exe: str = "blastp",
        outfmt: str = "6 qseqid sseqid bitscore evalue pident qcovs qlen slen length",
        work_dir: str = "./models/baselines/blast",
        db_basename: str = "blast_db",
    ):
        if k is None:
            k = 500
        if max_predictions is None:
            max_predictions = -1
        if evalue_threshold is None:
            evalue_threshold = 10

        super().__init__(
            max_predictions=max_predictions,
            scoring_scheme=scoring_scheme,
            k=k,
            coverage_threshold=coverage_threshold,
            evalue_threshold=evalue_threshold,
            work_dir=work_dir,
            db_basename=db_basename,
        )

        self.blast_exe = check_executable(blast_exe)
        self.outfmt = outfmt

        logger.info(f"Initialized BLASTBaseline with parameters: "
            f"scoring_scheme={scoring_scheme}, k={self.k}, "
            f"coverage_threshold={self.coverage_threshold}, "
            f"evalue_threshold={self.evalue_threshold}, "
            f"max_predictions={self.max_predictions}, "
            f"work_dir={self.work_dir}, db_basename={self.db_basename}")
    # ------------------------------------------------------------------ #
    # Database creation
    # ------------------------------------------------------------------ #

    def _build_database(self, train_data: ProteinDataset):
        fasta_path = f"{self.db_path}.fasta"
        write_fasta_from_dataset(fasta_path, train_data)

        cmd = ["makeblastdb", "-in", fasta_path, "-dbtype", "prot", "-out", self.db_path]
        run_command_with_error_handling(cmd, "create BLAST database")

    # ------------------------------------------------------------------ #
    # Alignment search
    # ------------------------------------------------------------------ #

    def _run_alignment_search(self, query_seq: str, query_id: str) -> List[Dict[str, Any]]:
        query_file = os.path.join(self.work_dir, f"{query_id}.fasta")
        with open(query_file, "w") as f:
            f.write(f">{query_id}\n{query_seq}\n")

        cmd = [
            self.blast_exe,
            "-query", query_file,
            "-db", self.db_path,
            "-evalue", str(self.evalue_threshold),
            "-outfmt", self.outfmt,
            "-max_target_seqs", str(self.k),
        ]

        result = run_command_with_error_handling(cmd, "run BLAST search")

        hits = []
        for line in result.stdout.strip().split("\n"):
            if not line.strip():
                continue

            parts = line.split("\t")
            if len(parts) < 9:
                continue

            qseqid, sseqid, bitscore, evalue, pident, qcovs, qlen, slen, length = parts[:9]
            if sseqid == query_id:
                continue

            hit = {
                "qseqid": qseqid,
                "sseqid": sseqid,
                "bitscore": float(bitscore),
                "evalue": float(evalue),
                "pident": float(pident),
                "qcovs": float(qcovs),
                "qlen": int(qlen),
                "slen": int(slen),
                "length": int(length),
            }

            if self.coverage_threshold is None:
                hits.append(hit)
            else:
                if hit["qcovs"] >= self.coverage_threshold * 100:
                    hits.append(hit)

        return hits
