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


class DiamondBaseline(AlignmentBasedBaseline):
    def __init__(
        self,
        max_predictions: int = 100,
        scoring_scheme: Literal["best_hit", "top_k", "frequency_weighted"] = "top_k",
        k: int = 5,
        coverage_threshold: float = 0.5,
        evalue_threshold: float = 1e-5,
        sensitivity: Literal[
            "fast",
            "mid-sensitive",
            "sensitive",
            "more-sensitive",
            "very-sensitive",
            "ultra-sensitive",
        ] = "sensitive",
        diamond_exe: str = "diamond",
    ):
        """
        Initialize DIAMOND baseline predictor for GO term prediction.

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
            sensitivity: DIAMOND sensitivity mode for speed vs accuracy trade-off
            diamond_exe: DIAMOND executable name (diamond by default)
        """
        super().__init__(
            max_predictions=max_predictions,
            scoring_scheme=scoring_scheme,
            k=k,
            coverage_threshold=coverage_threshold,
            evalue_threshold=evalue_threshold,
        )
        self.sensitivity = sensitivity
        self.diamond_exe = check_executable(diamond_exe)  # Validate executable exists
        self.db_path = None
        self.temp_dir = None

    def _build_database(self, train_data: ProteinDataset) -> None:
        """
        Build DIAMOND database from training data.

        Args:
            train_data: ProteinDataset containing training proteins and their annotations
        """
        self.temp_dir = tempfile.mkdtemp(prefix="diamond_db_")
        fasta_path = os.path.join(self.temp_dir, "database.fasta")
        self.db_path = os.path.join(self.temp_dir, "database.dmnd")

        # Use utility function to write FASTA file
        write_fasta_from_dataset(fasta_path, train_data)

        cmd = [
            self.diamond_exe,
            "makedb",
            "--in",
            fasta_path,
            "--db",
            self.db_path.replace(".dmnd", ""),
        ]

        run_command_with_error_handling(
            cmd,
            operation_name="create DIAMOND database",
            success_message=f"DIAMOND database created at {self.db_path}",
        )

    def _run_alignment_search(self, query_seq: str, query_id: str) -> List[Dict[str, Any]]:
        """
        Run DIAMOND search against the database.

        Args:
            query_seq: Query protein sequence
            query_id: Query protein ID (to exclude self-hits)

        Returns:
            List of alignment hit dictionaries with keys: qseqid, sseqid, evalue, bitscore, qcovs
        """
        query_file = os.path.join(self.temp_dir, f"query_{query_id}.fasta")
        with open(query_file, "w") as f:
            f.write(f">{query_id}\n{query_seq}\n")

        output_file = os.path.join(self.temp_dir, f"output_{query_id}.tsv")

        cmd = [
            self.diamond_exe,
            "blastp",
            "--query",
            query_file,
            "--db",
            self.db_path.replace(".dmnd", ""),
            "--out",
            output_file,
            "--outfmt",
            "6 qseqid sseqid evalue bitscore qcovhsp",  # Standard format for alignment hits
            "--evalue",
            str(self.evalue_threshold),
            "--max-target-seqs",
            str(self.k + 10),
            f"--{self.sensitivity}",
        ]

        try:
            run_command_with_error_handling(
                cmd,
                operation_name="run DIAMOND search",
                success_message=None,  # Don't print success for each search
            )
            hits = []

            if os.path.exists(output_file):
                with open(output_file, "r") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            parts = line.split("\t")
                            if len(parts) >= 5:
                                qseqid, sseqid, evalue, bitscore, qcovhsp = parts[:5]

                                if sseqid != query_id:  # Exclude self-hits
                                    hit = {
                                        "qseqid": qseqid,
                                        "sseqid": sseqid,
                                        "evalue": float(evalue),
                                        "bitscore": float(bitscore),
                                        "qcovs": float(
                                            qcovhsp
                                        ),  # Coverage (use qcovhsp from DIAMOND)
                                    }

                                    # Apply coverage threshold
                                    if (
                                        hit["qcovs"] >= self.coverage_threshold * 100
                                    ):  # qcovhsp is percentage
                                        hits.append(hit)

            # Sort hits by bitscore (higher is better)
            hits.sort(key=lambda x: x["bitscore"], reverse=True)
            return hits[: self.k]

        except RuntimeError:
            print(f"DIAMOND search failed for query {query_id}")
            return []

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
