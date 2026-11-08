import os
import shutil
import tempfile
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

    def _extra_config(self) -> Dict[str, Any]:
        return {"blast_exe": self.blast_exe, "outfmt": self.outfmt}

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

    # ------------------------------------------------------------------ #
    # Batch alignment search (much faster for many queries)
    # ------------------------------------------------------------------ #

    def _run_batch_alignment_search(
        self, records: List[Dict[str, Any]], num_threads: int = 0
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Run BLAST search for all query sequences at once.
        
        Args:
            records: List of dicts with 'protein_id' and 'sequence' keys
            num_threads: Number of threads for BLAST (0 = auto-detect CPU count)
            
        Returns:
            Dict mapping protein_id -> list of hits
        """
        if not records:
            return {}

        # Auto-detect thread count if not specified
        if num_threads <= 0:
            num_threads = os.cpu_count() or 4
        
        logger.info(f"Running BLAST batch search with {num_threads} threads for {len(records)} queries")

        tmp = tempfile.mkdtemp(prefix="blast_batch_")
        query_fasta = os.path.join(tmp, "queries.fasta")
        result_tsv = os.path.join(tmp, "result.tsv")

        try:
            # Write all queries to a single FASTA file
            logger.info(f"Writing {len(records)} queries to FASTA...")
            with open(query_fasta, "w") as f:
                for rec in records:
                    f.write(f">{rec['protein_id']}\n{rec['sequence']}\n")

            # Run single BLAST search for all queries
            logger.info(f"Running BLAST search (e-value={self.evalue_threshold})...")
            run_command_with_error_handling(
                [
                    self.blast_exe,
                    "-query", query_fasta,
                    "-db", self.db_path,
                    "-out", result_tsv,
                    "-evalue", str(self.evalue_threshold),
                    "-outfmt", self.outfmt,
                    "-max_target_seqs", str(self.k),
                    "-num_threads", str(num_threads),
                ],
                "BLAST batch search",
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

                    qseqid, sseqid, bitscore, evalue, pident, qcovs, qlen, slen, length = parts[:9]
                    
                    # Skip self-hits
                    if sseqid == qseqid:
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
        
        This runs a SINGLE BLAST search for ALL proteins in the batch.
        
        Args:
            items: List of (protein_id, ProteinRecord) tuples
            num_threads: Number of threads for BLAST (0 = auto-detect CPU count)
            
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

        # Run batch alignment search (SINGLE BLAST call for ALL queries)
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
