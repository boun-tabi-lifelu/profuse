import os
import subprocess
import tempfile
from typing import List, Tuple, Literal, Dict, Any
from profuse.data.dataset import ProteinDataset
from profuse.models.baselines.alignment_based import AlignmentBasedBaseline
from profuse.models.baselines.utils import (
    write_fasta_from_dataset,
    check_executable,
    run_command_with_error_handling,
)


class BlastBaseline(AlignmentBasedBaseline):
    def __init__(
        self,
        max_predictions: int = 100,
        scoring_scheme: Literal["best_hit", "top_k", "frequency_weighted"] = "top_k",
        k: int = 5,
        coverage_threshold: float = 0.5,
        evalue_threshold: float = 1e-5,
        blast_exe: str = "blastp",
        output_format: Literal[
            "6 sseqid bitscore",
            "6 sseqid evalue",
            "6 sseqid pident",
            "6 sseqid bitscore evalue",
            "6 sseqid bitscore pident",
            "6 sseqid evalue pident",
            "6 sseqid bitscore evalue pident",
        ] = "6 sseqid bitscore",
    ):
        """
        Initialize BLAST baseline predictor for GO term prediction.

        Args:
            aspect: GO aspect to predict ("MFO", "BPO", or "CCO")
            max_predictions: Maximum number of predictions to return
            scoring_scheme: Method for transferring GO terms from hits
                - "best_hit": Only use GO terms from the top hit
                - "top_k": Use GO terms from top k hits (union)
                - "frequency_weighted": Weight GO terms by frequency across hits
            k: Number of top hits to consider from alignment search
            coverage_threshold: Minimum query coverage for hits
            evalue_threshold: Maximum e-value for hits
            blast_exe: BLAST executable name (blastp by default)
            output_format: BLAST output format string. Available options:
                - "6 sseqid bitscore": Subject ID + bit score (default, best for similarity)
                - "6 sseqid evalue": Subject ID + E-value (statistical significance)
                - "6 sseqid pident": Subject ID + percent identity (sequence similarity %)
                - "6 sseqid bitscore evalue": Subject ID + bit score + E-value
                - "6 sseqid bitscore pident": Subject ID + bit score + percent identity
                - "6 sseqid evalue pident": Subject ID + E-value + percent identity
                - "6 sseqid bitscore evalue pident": Subject ID + all three scores

                Format explanation:
                - Format 6 = tabular output (tab-separated values)
                - sseqid = subject sequence ID (hit protein ID)
                - bitscore = bit score (higher = better alignment)
                - evalue = expectation value (lower = more significant)
                - pident = percent identity (% of identical residues)
        """
        super().__init__(
            max_predictions=max_predictions,
            scoring_scheme=scoring_scheme,
            k=k,
            coverage_threshold=coverage_threshold,
            evalue_threshold=evalue_threshold,
        )
        self.blast_exe = check_executable(blast_exe)  # Validate executable exists
        self.output_format = output_format
        self.db_path = None
        self.temp_dir = None

    def _build_database(self, train_data: ProteinDataset) -> None:
        """
        Build BLAST database from training data.

        Args:
            train_data: ProteinDataset containing training proteins and their annotations
        """
        self.temp_dir = tempfile.mkdtemp(prefix="blast_db_")
        self.db_path = os.path.join(self.temp_dir, "blast_db")
        fasta_path = f"{self.db_path}.fasta"

        # Use utility function to write FASTA file
        write_fasta_from_dataset(fasta_path, train_data)

        cmd = ["makeblastdb", "-in", fasta_path, "-dbtype", "prot", "-out", self.db_path]

        # Use utility function for command execution with better error handling
        run_command_with_error_handling(
            cmd,
            operation_name="create BLAST database",
            success_message=f"BLAST database created at {self.db_path}",
        )

    def _run_alignment_search(self, query_seq: str, query_id: str) -> List[Dict[str, Any]]:
        """
        Run BLAST search against the database.

        Args:
            query_seq: Query protein sequence
            query_id: Query protein ID (to exclude self-hits)

        Returns:
            List of alignment hit dictionaries with keys: qseqid, sseqid, evalue, bitscore, qcovs
        """
        query_file = os.path.join(self.temp_dir, f"query_{query_id}.fasta")
        with open(query_file, "w") as f:
            f.write(f">{query_id}\n{query_seq}\n")

        cmd = [
            self.blast_exe,
            "-query",
            query_file,
            "-db",
            self.db_path,
            "-evalue",
            str(self.evalue_threshold),
            "-outfmt",
            "6 qseqid sseqid evalue bitscore qcovs",  # Standard format for alignment hits
            "-max_target_seqs",
            str(self.k + 10),
        ]

        # Use utility function for command execution with better error handling
        result = run_command_with_error_handling(
            cmd, operation_name="run BLAST search", success_message=None
        )
        hits = []

        # Parse output - format: qseqid sseqid evalue bitscore qcovs
        for line in result.stdout.strip().split("\n"):
            if line:
                parts = line.split("\t")
                if len(parts) >= 5:
                    qseqid, sseqid, evalue, bitscore, qcovs = parts[:5]

                    if sseqid != query_id:  # Exclude self-hits
                        hit = {
                            "qseqid": qseqid,
                            "sseqid": sseqid,
                            "evalue": float(evalue),
                            "bitscore": float(bitscore),
                            "qcovs": float(qcovs),
                        }

                        # Apply coverage threshold
                        if hit["qcovs"] >= self.coverage_threshold * 100:  # qcovs is percentage
                            hits.append(hit)

        # Sort hits by bitscore (higher is better)
        hits.sort(key=lambda x: x["bitscore"], reverse=True)
        return hits[: self.k]

    def __del__(self):
        """Clean up temporary files."""
        try:
            if (
                hasattr(self, "temp_dir")
                and self.temp_dir is not None
                and os.path.exists(self.temp_dir)
            ):
                import shutil

                shutil.rmtree(self.temp_dir, ignore_errors=True)
        except (AttributeError, TypeError, OSError):
            pass
