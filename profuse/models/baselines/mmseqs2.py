import os
import shutil
import tempfile
import logging
from typing import List, Dict, Any, Union, Optional, Tuple

from profuse.data.dataset import ProteinDataset, ProteinRecord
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

    def _extra_config(self) -> Dict[str, Any]:
        return {"sensitivity": self.sensitivity, "mmseqs_exe": self.mmseqs_exe, "outfmt": self.outfmt}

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
                        "pident": float(pident),
                        "qcovs": float(qcov),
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

    # ------------------------------------------------------------------ #
    # Batch alignment search (much faster for many queries)
    # ------------------------------------------------------------------ #

    def _run_batch_alignment_search(
        self, records: List[Dict[str, Any]], num_threads: int = 0
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Run MMseqs2 search for all query sequences at once.
        
        This is orders of magnitude faster than running one search per protein
        because MMSeqs2 is optimized for multi-query searches.
        
        Args:
            records: List of dicts with 'protein_id' and 'sequence' keys
            num_threads: Number of threads for MMSeqs2 (0 = auto-detect CPU count)
            
        Returns:
            Dict mapping protein_id -> list of hits
        """
        if not records:
            return {}

        # Auto-detect thread count if not specified
        if num_threads <= 0:
            num_threads = os.cpu_count() or 4
        
        logger.info(f"Running MMSeqs2 batch search with {num_threads} threads for {len(records)} queries")

        tmp = tempfile.mkdtemp(prefix="mmseqs_batch_")
        query_fasta = os.path.join(tmp, "queries.fasta")
        query_db = os.path.join(tmp, "query_db")
        result_db = os.path.join(tmp, "result_db")
        result_tsv = os.path.join(tmp, "result.tsv")

        try:
            # Write all queries to a single FASTA file
            logger.info(f"Writing {len(records)} queries to FASTA...")
            with open(query_fasta, "w") as f:
                for rec in records:
                    f.write(f">{rec['protein_id']}\n{rec['sequence']}\n")

            # Create query database
            logger.info("Creating query database...")
            run_command_with_error_handling(
                [self.mmseqs_exe, "createdb", query_fasta, query_db],
                "create batch query DB",
                None,
            )

            tmp_search_dir = os.path.join(tmp, "tmp")
            os.makedirs(tmp_search_dir, exist_ok=True)

            # Run single search for all queries with proper threading
            logger.info(f"Running MMSeqs2 search (sensitivity={self.sensitivity}, e-value={self.evalue_threshold})...")
            run_command_with_error_handling(
                [
                    self.mmseqs_exe,
                    "search",
                    query_db,
                    self.db_path,
                    result_db,
                    tmp_search_dir,
                    "-e", str(self.evalue_threshold),
                    "-s", str(self.sensitivity),
                    "--max-seqs", str(self.k),
                    "--threads", str(num_threads),
                ],
                "MMSeqs2 batch search",
                None,
            )

            # Convert results
            logger.info("Converting alignment results to TSV...")
            run_command_with_error_handling(
                [
                    self.mmseqs_exe,
                    "convertalis",
                    query_db,
                    self.db_path,
                    result_db,
                    result_tsv,
                    "--format-output", self.outfmt,
                    "--threads", str(num_threads),
                ],
                "convertalis",
                None,
            )

            # Parse results grouped by query
            logger.info("Parsing alignment results...")
            hits_by_query: Dict[str, List[Dict[str, Any]]] = {rec['protein_id']: [] for rec in records}
            
            with open(result_tsv) as f:
                for line in f:
                    if not line.strip():
                        continue

                    parts = line.split("\t")
                    if len(parts) < 9:
                        continue

                    qseqid, sseqid, evalue, bits, qcov, pident, qlen, tlen, alnlen = parts[:9]
                    
                    # Skip self-hits
                    if sseqid == qseqid:
                        continue

                    hit = {
                        "qseqid": qseqid,
                        "sseqid": sseqid,
                        "bitscore": float(bits),
                        "evalue": float(evalue),
                        "pident": float(pident),
                        "qcovs": float(qcov),
                        "qlen": int(qlen),
                        "slen": int(tlen),
                        "length": int(alnlen),
                    }

                    # Apply coverage threshold if set
                    if self.coverage_threshold is None or hit["qcovs"] >= self.coverage_threshold * 100:
                        if qseqid in hits_by_query:
                            hits_by_query[qseqid].append(hit)

            return hits_by_query

        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def predict_batch_with_scores(
        self, items: List[Tuple[str, Any]], num_threads: int = 0
    ) -> List[Tuple[str, str, float]]:
        """
        Predict GO terms + scores for a batch of proteins efficiently.
        
        This runs a SINGLE MMSeqs2 search for ALL proteins in the batch,
        which is orders of magnitude faster than running one search per protein.
        
        Args:
            items: List of (protein_id, ProteinRecord) tuples
            num_threads: Number of threads for MMSeqs2 (0 = auto-detect CPU count)
            
        Returns:
            List of (protein_uid, GO_term, score) tuples
        """
        if not items:
            return []

        # Ensure train_records is loaded (for inference mode)
        self.ensure_train_records_loaded()

        # Prepare records for batch search
        records = [
            {"protein_id": pid, "sequence": rec.sequence, "uid": rec.uid}
            for pid, rec in items
        ]

        # Run batch alignment search (SINGLE MMSeqs2 call for ALL queries)
        hits_by_query = self._run_batch_alignment_search(records, num_threads=num_threads)

        # Log some stats for debugging
        total_hits = sum(len(hits) for hits in hits_by_query.values())
        queries_with_hits = sum(1 for hits in hits_by_query.values() if hits)
        logger.info(f"Batch search: {len(records)} queries, {queries_with_hits} with hits, {total_hits} total hits")

        # Process results
        results = []
        for pid, rec in items:
            raw_hits = hits_by_query.get(pid, [])
            if not raw_hits:
                continue

            hits = self._convert_hits(raw_hits)
            if not hits:
                continue

            if self.scoring_scheme_name == "best_hit":
                if hits:
                    top = hits[0]
                    go_terms = self.train_records[top.sseqid].get_go_terms()
                    if self.max_predictions is not None and self.max_predictions >= 0:
                        go_terms = go_terms[:self.max_predictions]
                    for go in go_terms:
                        results.append((rec.uid, go, 1.0))
            else:
                term_scores = self._score(hits)
                for ts in term_scores:
                    results.append((rec.uid, ts.term, ts.score))

        logger.info(f"Generated {len(results)} predictions from batch")
        return results
