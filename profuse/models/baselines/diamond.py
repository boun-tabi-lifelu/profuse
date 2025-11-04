import os
import shutil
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
        scoring_scheme: Literal[
            "best_hit",
            "s1_bitscore",
            "s2_bitscore_identity",
            "s3_evalue_identity",
            "s4_bitscore_coverage",
            "s5_evalue_coverage",
            "s6_bitscore_identity_coverage",
            "s7_template_frequency",
            "s8_max_query_norm_identity",
            "s9_max_target_norm_identity",
            "s10_max_alignment_norm_identity",
            "s11_max_identity",
        ] = "best_hit",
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
        output_format: Literal[
            "6",
        ] = "6",
        work_dir: str = "./models/baselines/diamond",
        db_basename: str = "diamond_db",
    ):
        """
        Initialize DIAMOND baseline predictor for GO term prediction.

        Args:
            aspect: GO aspect to predict ("MFO", "BPO", or "CCO")
            max_predictions: Maximum number of predictions to return
            scoring_scheme: Method for transferring GO terms from hits
                - "best_hit": Only use GO terms from the top hit
            k: Number of top hits to consider from alignment search
            coverage_threshold: Minimum query coverage for hits
            evalue_threshold: Maximum e-value for hits
            sensitivity: DIAMOND sensitivity mode for speed vs accuracy trade-off
            diamond_exe: DIAMOND executable name (diamond by default)
            output_format: DIAMOND output format for alignment results
                - "6": Standard tabular format (qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore)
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
        self.output_format = output_format
        self._work_dir = os.path.abspath(work_dir)
        os.makedirs(self._work_dir, exist_ok=True)
        self.db_basename = db_basename

    def _build_database(self, train_data: ProteinDataset) -> None:
        """
        Build DIAMOND database from training data.

        Args:
            train_data: ProteinDataset containing training proteins and their annotations
        """
        if self._work_dir is None:
            self._work_dir = tempfile.mkdtemp(prefix=f"{self.db_basename}_")
        fasta_path = os.path.join(self._work_dir, f"{self.db_basename}.fasta")
        self.db_path = os.path.join(self._work_dir, self.db_basename)  # Don't add .dmnd extension

        # Use utility function to write FASTA file
        write_fasta_from_dataset(fasta_path, train_data)

        cmd = [
            self.diamond_exe,
            "makedb",
            "--in",
            fasta_path,
            "--db",
            self.db_path,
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
        query_file = os.path.join(self._work_dir, f"query_{query_id}.fasta")
        with open(query_file, "w") as f:
            f.write(f">{query_id}\n{query_seq}\n")

        cmd = [
            self.diamond_exe,
            "blastp",
            "--query",
            query_file,
            "--db",
            self.db_path,
            "--outfmt",
            self.output_format,  # Use the configurable output format
            "--evalue",
            str(self.evalue_threshold),
            "--max-target-seqs",
            str(self.k + 10),
            f"--{self.sensitivity}",
        ]

        try:
            # Use utility function for command execution with better error handling
            result = run_command_with_error_handling(
                cmd,
                operation_name="run DIAMOND search",
                success_message=None,  # Don't print success for each search
            )
            hits = []

            # Parse output - DIAMOND outfmt 6 format: qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore
            for line in result.stdout.strip().split("\n"):
                line = line.strip()
                if line:
                    parts = line.split("\t")
                    
                    # Handle standard format 6 (12 fields)
                    if len(parts) >= 12:
                        (
                            qseqid,
                            sseqid,
                            pident,
                            length,
                            mismatch,
                            gapopen,
                            qstart,
                            qend,
                            sstart,
                            send,
                            evalue,
                            bitscore,
                        ) = parts[:12]

                        if sseqid != query_id:  # Exclude self-hits
                            # Calculate query coverage manually (Diamond doesn't provide qcovhsp in standard format)
                            qlen = len(query_seq)
                            qcovs = (int(qend) - int(qstart) + 1) / qlen * 100

                            hit = {
                                "qseqid": qseqid,
                                "sseqid": sseqid,
                                "evalue": float(evalue),
                                "bitscore": float(bitscore),
                                "qcovs": qcovs,
                                "pident": float(pident),
                                "qlen": qlen,
                                "slen": int(length),  # Approximation - length is alignment length, not subject length
                                "length": int(length),
                            }

                            # Apply coverage threshold
                            if hit["qcovs"] >= self.coverage_threshold * 100:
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
