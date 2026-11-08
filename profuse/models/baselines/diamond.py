import os
import tempfile
import shutil
import logging
from typing import List, Dict, Any, Optional, Tuple

from profuse.data.dataset import ProteinDataset
from profuse.models.baselines.alignment_based import AlignmentBasedBaseline
from profuse.models.baselines.utils import (
    write_fasta_from_dataset,
    check_executable,
    run_command_with_error_handling,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DiamondBaseline(AlignmentBasedBaseline):
    """
    DIAMOND-based baseline.
    """


    # "default" passes no mode flag (DIAMOND's default mode, used by DeepGOPlus);
    # in DIAMOND 2.x it sits between --fast and --mid-sensitive.
    VALID_SENSITIVITY = {
        "default",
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

    def _extra_config(self) -> Dict[str, Any]:
        return {"sensitivity": self.sensitivity, "diamond_exe": self.diamond_exe, "outfmt": self.outfmt}

    def _sensitivity_args(self) -> List[str]:
        return [] if self.sensitivity == "default" else [f"--{self.sensitivity}"]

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
            *self._sensitivity_args(),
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

    # ------------------------------------------------------------------ #
    # Batch alignment search (much faster for many queries)
    # ------------------------------------------------------------------ #

    def _run_batch_alignment_search(
        self, records: List[Dict[str, Any]], num_threads: int = 0
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Run DIAMOND search for all query sequences at once.
        
        Args:
            records: List of dicts with 'protein_id' and 'sequence' keys
            num_threads: Number of threads for DIAMOND (0 = auto-detect CPU count)
            
        Returns:
            Dict mapping protein_id -> list of hits
        """
        if not records:
            return {}

        # Auto-detect thread count if not specified
        if num_threads <= 0:
            num_threads = os.cpu_count() or 4
        
        logger.info(f"Running DIAMOND batch search with {num_threads} threads for {len(records)} queries")

        tmp = tempfile.mkdtemp(prefix="diamond_batch_")
        query_fasta = os.path.join(tmp, "queries.fasta")
        result_tsv = os.path.join(tmp, "result.tsv")

        try:
            # Write all queries to a single FASTA file
            logger.info(f"Writing {len(records)} queries to FASTA...")
            with open(query_fasta, "w") as f:
                for rec in records:
                    f.write(f">{rec['protein_id']}\n{rec['sequence']}\n")

            # Run single DIAMOND search for all queries
            logger.info(f"Running DIAMOND search (e-value={self.evalue_threshold})...")
            run_command_with_error_handling(
                [
                    self.diamond_exe,
                    "blastp",
                    "--query", query_fasta,
                    "--db", self.db_path,
                    "--out", result_tsv,
                    "--outfmt", self.outfmt,
                    "--evalue", str(self.evalue_threshold),
                    "--max-target-seqs", str(self.k),
                    *self._sensitivity_args(),
                    "--threads", str(num_threads),
                ],
                "DIAMOND batch search",
                None,
            )

            # Parse results grouped by query
            logger.info("Parsing alignment results...")
            hits_by_query: Dict[str, List[Dict[str, Any]]] = {rec['protein_id']: [] for rec in records}
            
            # Build a dict to get qlen for each query
            qlen_map = {rec['protein_id']: len(rec['sequence']) for rec in records}
            
            with open(result_tsv) as f:
                for line in f:
                    if not line.strip():
                        continue

                    parts = line.split("\t")
                    if len(parts) < 12:
                        continue

                    qseqid, sseqid, pident, length, *_rest, evalue, bitscore = parts[:12]
                    
                    # Skip self-hits
                    if sseqid == qseqid:
                        continue

                    qstart = int(parts[6])
                    qend = int(parts[7])
                    qlen = qlen_map.get(qseqid, 0)
                    if qlen == 0:
                        continue
                        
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
        
        This runs a SINGLE DIAMOND search for ALL proteins in the batch.
        
        Args:
            items: List of (protein_id, ProteinRecord) tuples
            num_threads: Number of threads for DIAMOND (0 = auto-detect CPU count)
            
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

        # Run batch alignment search (SINGLE DIAMOND call for ALL queries)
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
