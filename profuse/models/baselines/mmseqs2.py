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


class MMSeqs2Baseline(AlignmentBasedBaseline):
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
        sensitivity: str = "sensitive",
        mmseqs_exe: str = "mmseqs",
        output_format: Literal[
            "query,target,evalue,bits,qcov,pident,qlen,tlen,alnlen",
        ] = "query,target,evalue,bits,qcov,pident,qlen,tlen,alnlen",
        work_dir: str = "./models/baselines/mmseqs2",
        db_basename: str = "mmseqs2_db",
    ):
        """
        Initialize MMSeqs2 baseline predictor for GO term prediction.

        Args:
            aspect: GO aspect to predict ("MFO", "BPO", or "CCO")
            max_predictions: Maximum number of predictions to return
            scoring_scheme: Method for transferring GO terms from hits
                - "best_hit": Only use GO terms from the top hit
            k: Number of top hits to consider from alignment search
            coverage_threshold: Minimum query coverage for hits
            evalue_threshold: Maximum e-value for hits
            sensitivity: MMSeqs2 sensitivity level
                - "fast": 1.0 (faster)
                - "mid-sensitive": 4.0 (fast)
                - "sensitive": 7.5 (sensitive, default)
                - "more-sensitive": 7.5 (sensitive)
                - "very-sensitive": 7.5 (sensitive)
                - "ultra-sensitive": 7.5 (sensitive)
            mmseqs_exe: MMSeqs2 executable name (mmseqs by default)
            output_format: MMSeqs2 output format for alignment results
        """
        super().__init__(
            max_predictions=max_predictions,
            scoring_scheme=scoring_scheme,
            k=k,
            coverage_threshold=coverage_threshold,
            evalue_threshold=evalue_threshold,
        )

        sensitivity_map = {
            "fast": 1.0,
            "mid-sensitive": 4.0,
            "sensitive": 7.5,
            "more-sensitive": 7.5,
            "very-sensitive": 7.5,
            "ultra-sensitive": 7.5,
        }

        if isinstance(sensitivity, str):
            self.sensitivity = sensitivity_map.get(sensitivity, 7.5)
        else:
            self.sensitivity = float(sensitivity)

        self.mmseqs_exe = check_executable(mmseqs_exe)  # Validate executable exists
        self.output_format = output_format
        self._work_dir = os.path.abspath(work_dir)
        os.makedirs(self._work_dir, exist_ok=True)
        self.db_basename = db_basename

    def _build_database(self, train_data: ProteinDataset) -> None:
        """
        Build MMSeqs2 database from training data.

        Args:
            train_data: ProteinDataset containing training proteins and their annotations
        """
        if self._work_dir is None:
            self._work_dir = tempfile.mkdtemp(prefix=f"{self.db_basename}_")
        fasta_path = os.path.join(self._work_dir, f"{self.db_basename}.fasta")
        self.db_path = os.path.join(self._work_dir, self.db_basename)

        # Use utility function to write FASTA file
        write_fasta_from_dataset(fasta_path, train_data)

        cmd = [self.mmseqs_exe, "createdb", fasta_path, self.db_path]

        run_command_with_error_handling(
            cmd,
            operation_name="create MMSeqs2 database",
            success_message=f"MMSeqs2 database created at {self.db_path}",
        )

    def _run_alignment_search(self, query_seq: str, query_id: str) -> List[Dict[str, Any]]:
        """
        Run MMSeqs2 search against the database.

        Args:
            query_seq: Query protein sequence
            query_id: Query protein ID (to exclude self-hits)

        Returns:
            List of alignment hit dictionaries with keys: qseqid, sseqid, evalue, bitscore, qcovs
        """
        # Create unique temporary subdirectory for this search to avoid conflicts
        search_temp_dir = tempfile.mkdtemp(prefix=f"mmseqs_search_{query_id}_", dir=self._work_dir)
        
        query_fasta = os.path.join(search_temp_dir, "query.fasta")
        with open(query_fasta, "w") as f:
            f.write(f">{query_id}\n{query_seq}\n")

        query_db = os.path.join(search_temp_dir, "query_db")
        result_db = os.path.join(search_temp_dir, "result_db")
        result_tsv = os.path.join(search_temp_dir, "result.tsv")

        try:
            cmd_createdb = [self.mmseqs_exe, "createdb", query_fasta, query_db]
            run_command_with_error_handling(
                cmd_createdb, operation_name="create query database", success_message=None
            )

            tmpdir = os.path.join(search_temp_dir, "search_tmp")
            os.makedirs(tmpdir, exist_ok=True)

            cmd_search = [
                self.mmseqs_exe,
                "search",
                query_db,
                self.db_path,
                result_db,
                tmpdir,
                "-e",
                str(self.evalue_threshold),
                "-s",
                str(self.sensitivity),
                "--max-seqs",
                str(self.k + 10),
            ]
            run_command_with_error_handling(
                cmd_search, operation_name="run MMSeqs2 search", success_message=None
            )

            cmd_convert = [
                self.mmseqs_exe,
                "convertalis",
                query_db,
                self.db_path,
                result_db,
                result_tsv,
                "--format-output",
                self.output_format,  # Use the configurable output format
            ]
            run_command_with_error_handling(
                cmd_convert, operation_name="convert search results", success_message=None
            )

            hits = []
            if os.path.exists(result_tsv):
                with open(result_tsv, "r") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            parts = line.split("\t")
                            
                            # Only handle comprehensive format (9 fields)
                            if len(parts) >= 9:
                                (
                                    query_name,
                                    sseqid,
                                    evalue,
                                    bitscore,
                                    qcov,
                                    pident,
                                    qlen,
                                    tlen,
                                    alnlen,
                                ) = parts[:9]

                                if sseqid != query_id:  # Exclude self-hits
                                    hit = {
                                        "qseqid": query_name,
                                        "sseqid": sseqid,
                                        "evalue": float(evalue),
                                        "bitscore": float(bitscore),
                                        "qcovs": float(qcov) * 100,  # Convert to percentage
                                        "pident": float(pident) * 100,  # Convert to percentage
                                        "qlen": int(qlen),
                                        "slen": int(tlen),
                                        "length": int(alnlen),
                                    }

                                    # Apply coverage threshold
                                    if hit["qcovs"] >= self.coverage_threshold * 100:
                                        hits.append(hit)

            # Sort hits by bitscore (higher is better)
            hits.sort(key=lambda x: x["bitscore"], reverse=True)
            
            # Clean up search-specific temporary files
            try:
                shutil.rmtree(search_temp_dir, ignore_errors=True)
            except (OSError, TypeError):
                pass
                
            return hits[: self.k]

        except RuntimeError:
            print(f"MMSeqs2 search failed for {query_id}")
            # Clean up on error
            try:
                shutil.rmtree(search_temp_dir, ignore_errors=True)
            except (OSError, TypeError):
                pass
            return []
        except Exception as e:
            print(f"Unexpected error during MMSeqs2 search for {query_id}: {e}")
            # Clean up on error
            try:
                shutil.rmtree(search_temp_dir, ignore_errors=True)
            except (OSError, TypeError):
                pass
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
