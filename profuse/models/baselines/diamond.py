import os
import tempfile
from typing import List, Dict, Any, Optional

from profuse.data.dataset import ProteinDataset
from profuse.models.baselines.alignment_based import AlignmentBasedBaseline
from profuse.models.baselines.utils import (
    write_fasta_from_dataset,
    check_executable,
    run_command_with_error_handling,
)


class DiamondBaseline(AlignmentBasedBaseline):
    """
    DIAMOND-based baseline.
    """


    VALID_SENSITIVITY = {
        "fast",
        "mid-sensitive",
        "sensitive",
        "more-sensitive",
        "very-sensitive",
        "ultra-sensitive",
    }
    def __init__(
        self,
        scoring_scheme: str = "bitscore",
        k: Optional[int] = None,
        coverage_threshold: Optional[float] = None,
        evalue_threshold: Optional[float] = None,
        sensitivity: str = "sensitive",
        max_predictions: Optional[int] = None,
        diamond_exe: str = "diamond",
        outfmt: str = "6",
        work_dir: str = "./models/baselines/diamond",
        db_basename: str = "diamond_db",
    ):
        if k is None:
            k = 25
        if max_predictions is None:
            max_predictions = -1
        if evalue_threshold is None:
            evalue_threshold = 0.001

        super().__init__(
            max_predictions=max_predictions,
            scoring_scheme=scoring_scheme,
            k=k,
            coverage_threshold=coverage_threshold,
            evalue_threshold=evalue_threshold,
            work_dir=work_dir,
            db_basename=db_basename,
        )

        if sensitivity not in self.VALID_SENSITIVITY:
            raise ValueError(
                f"Invalid DIAMOND sensitivity '{sensitivity}'. "
                f"Valid options: {list(self.VALID_SENSITIVITY)}"
            )

        self.sensitivity = sensitivity
        self.diamond_exe = check_executable(diamond_exe)
        self.outfmt = outfmt

    # ------------------------------------------------------------------ #
    # Database creation
    # ------------------------------------------------------------------ #

    def _build_database(self, train_data: ProteinDataset):
        fasta_path = os.path.join(self.work_dir, f"{self.db_basename}.fasta")
        write_fasta_from_dataset(fasta_path, train_data)

        cmd = [
            self.diamond_exe,
            "makedb",
            "--in", fasta_path,
            "--db", self.db_path,
        ]
        run_command_with_error_handling(cmd, "create DIAMOND database")

    # ------------------------------------------------------------------ #
    # Alignment search
    # ------------------------------------------------------------------ #

    def _run_alignment_search(self, query_seq: str, query_id: str) -> List[Dict[str, Any]]:
        query_file = os.path.join(self.work_dir, f"{query_id}.fasta")
        with open(query_file, "w") as f:
            f.write(f">{query_id}\n{query_seq}\n")

        cmd = [
            self.diamond_exe,
            "blastp",
            "--query", query_file,
            "--db", self.db_path,
            "--outfmt", self.outfmt,
            "--evalue", str(self.evalue_threshold),
            "--max-target-seqs", str(self.k),
            f"--{self.sensitivity}",
        ]

        result = run_command_with_error_handling(cmd, "run DIAMOND search")

        hits = []
        qlen = len(query_seq)

        for line in result.stdout.strip().split("\n"):
            if not line.strip():
                continue

            parts = line.split("\t")
            if len(parts) < 12:
                continue

            qseqid, sseqid, pident, length, *_rest, evalue, bitscore = parts[:12]
            if sseqid == query_id:
                continue

            qstart = int(parts[6])
            qend = int(parts[7])
            qcovs = (qend - qstart + 1) / qlen * 100.0

            hit = {
                "qseqid": qseqid,
                "sseqid": sseqid,
                "bitscore": float(bitscore),
                "evalue": float(evalue),
                "pident": float(pident),
                "qcovs": qcovs,
                "qlen": qlen,
                "slen": int(length),
                "length": int(length),
            }
            if self.coverage_threshold is None:
                hits.append(hit)
            else:   
                if hit["qcovs"] >= self.coverage_threshold * 100:
                    hits.append(hit)

        return hits
