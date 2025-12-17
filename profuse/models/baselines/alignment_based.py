import os
import pickle
import logging
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Tuple
from tqdm import tqdm
from profuse.data.dataset import ProteinDataset, ProteinRecord
from profuse.models.baselines.base import Baseline
from profuse.models.hub import ProfuseHubArtifactMixin
from tqdm import tqdm
from profuse.models.baselines.scoring import (
    AlignmentHit,
    get_scoring_scheme,
    TermScore,
)

logger = logging.getLogger(__name__)


class AlignmentBasedBaseline(Baseline, ProfuseHubArtifactMixin):
    """
    Abstract alignment-based baseline for BLAST, DIAMOND, MMseqs2, etc.

    Responsibilities:
    - Build a searchable database from training proteins
    - Run alignment tool to produce hits
    - Convert hits into AlignmentHit objects
    - Delegate scoring to scoring strategy classes (S1–S11)
    """

    def __init__(
        self,
        scoring_scheme: str = "bitscore",   
        k: int = 5,
        coverage_threshold: float = 0.5,
        evalue_threshold: float = 1e-5,
        max_predictions: int = -1,
        work_dir: str = "./models/baselines/alignment_based",
        db_basename: str = "database",
    ):
        self.max_predictions = max_predictions
        self.scoring_scheme_name = scoring_scheme
        self.k = k
        self.coverage_threshold = coverage_threshold
        self.evalue_threshold = evalue_threshold

         

        # artifact directory for hub storage
        self._work_dir = os.path.abspath(work_dir)
        os.makedirs(self._work_dir, exist_ok=True)
        self.db_basename = db_basename
        self.db_path = os.path.join(self._work_dir, db_basename)

        self.train_records: Dict[str, ProteinRecord] = {}
        train_annotations_path = os.path.join(self._work_dir, "annotations.tsv")
        if os.path.exists(train_annotations_path):
            # load existing annotations if available
            ds = ProteinDataset.load_annotations(str(train_annotations_path))
            self.train_records = {uid: ProteinRecord(uid=uid, go_annotations=ann) for uid, ann in ds.items()}

        
    # ----------------------------------------------------------------------
    # Artifact interface
    # ----------------------------------------------------------------------

    @property
    def work_dir(self) -> str:
        return self._work_dir

    def artifact_dir(self) -> str:
        return self._work_dir

    def restore_artifact(self, root: str) -> None:
        self._work_dir = os.path.abspath(root)
        base = os.path.basename(self.db_path)
        self.db_path = os.path.join(self._work_dir, base)

    def _extra_config(self) -> Dict[str, Any]:
        return {}

    def to_config_dict(self) -> Dict[str, Any]:
        base = dict(
            max_predictions=self.max_predictions,
            scoring_scheme=self.scoring_scheme_name,
            k=self.k,
            coverage_threshold=self.coverage_threshold,
            evalue_threshold=self.evalue_threshold,
            work_dir=self._work_dir,
            db_basename=os.path.basename(self.db_path),
        )
        base.update(self._extra_config())
        return base

    @classmethod
    def from_config_dict(cls, cfg: Dict[str, Any]):
        return cls(**cfg)

    # ----------------------------------------------------------------------
    # Abstract methods for subclasses (BLAST, MMseqs2, DIAMOND)
    # ----------------------------------------------------------------------

    @abstractmethod
    def _build_database(self, train_data: ProteinDataset) -> None:
        raise NotImplementedError

    @abstractmethod
    def _run_alignment_search(self, query_seq: str, query_id: str) -> List[Dict[str, Any]]:
        """
        Should return list of hits as raw dicts with fields:
            qseqid, sseqid, bitscore, evalue, pident, qcovs,
            qlen, slen, length
        """
        raise NotImplementedError

    # ----------------------------------------------------------------------
    # Training
    # ----------------------------------------------------------------------

    def train(self, train_dataset: ProteinDataset) -> None:
        """
        Build database and store training records (for GO term lookup). 
        """
        self.train_records = train_dataset.records
        self._build_database(train_dataset)
        # Save train_records for inference mode
        self._save_train_records()

    def _save_train_records(self) -> None:
        """Save train_records to disk for later inference."""
        records_path = os.path.join(self._work_dir, "train_records.pkl")
        with open(records_path, "wb") as f:
            pickle.dump(self.train_records, f)
        logger.info(f"Saved {len(self.train_records)} train records to {records_path}")

    def _load_train_records(self) -> bool:
        """Load train_records from disk. Returns True if successful."""
        records_path = os.path.join(self._work_dir, "train_records.pkl")
        if os.path.exists(records_path):
            with open(records_path, "rb") as f:
                self.train_records = pickle.load(f)
            logger.info(f"Loaded {len(self.train_records)} train records from {records_path}")
            return True
        return False

    def ensure_train_records_loaded(self) -> None:
        """
        Ensure train_records is loaded for inference.
        Call this before running predictions if model wasn't trained in this session.
        """
        if not self.train_records:
            if not self._load_train_records():
                raise FileNotFoundError(
                    f"No train_records found at {self._work_dir}/train_records.pkl. "
                    f"Please run training (mode=train_eval) first to generate this file."
                )

    # ----------------------------------------------------------------------
    # Hit conversion
    # ----------------------------------------------------------------------

    def _convert_hits(self, raw_hits: List[Dict[str, Any]]) -> List[AlignmentHit]:
        """
        Convert alignment-tool output into AlignmentHit dataclasses.
        """
        return [
            AlignmentHit(
                qseqid=h["qseqid"],
                sseqid=h["sseqid"],
                bitscore=float(h["bitscore"]),
                evalue=float(h["evalue"]),
                pident=float(h["pident"]),
                qcovs=float(h["qcovs"]),
                qlen=int(h["qlen"]),
                slen=int(h["slen"]),
                length=int(h["length"]),
            )
            for h in raw_hits
            if h["sseqid"] in self.train_records  # ensure valid target
        ]

    # ----------------------------------------------------------------------
    # Alignment API: reuse baselines for splitting and diagnostics
    # ----------------------------------------------------------------------

    def align(self, protein_id: str, record: ProteinRecord) -> List[AlignmentHit]:
        """
        Run underlying aligner and return standardized AlignmentHit objects.
        Useful for splitting (max similarity to train) and diagnostics.
        """
        if self.train_records is None or len(self.train_records) == 0:
            raise ValueError("Model not trained yet. Call train().")

        raw_hits = self._run_alignment_search(record.sequence, protein_id)
        if not raw_hits:
            return []
        return self._convert_hits(raw_hits)

    def max_similarity_to_train(
        self,
        test_data: ProteinDataset,
        metric: str = "pident",
        *,
        num_workers: int = 1,
        default: float = 0.0,
    ) -> Dict[str, float]:
        """
        Compute per-test protein maximum similarity to ANY training protein,
        according to a hit-level metric from AlignmentHit:
          - "pident" (percent identity)
          - "qcovs" (query coverage)
          - "bitscore"
          - "lddt" (Foldseek)
        Returns: {protein_id: max(metric over hits)}.
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed

        items = list(test_data.records.items())

        def _one(pid: str, rec: ProteinRecord) -> Tuple[str, float]:
            hits = self.align(pid, rec)
            if not hits:
                return pid, float(default)
            best = float(default)
            for h in hits:
                v = getattr(h, metric, None)
                if v is None:
                    continue
                fv = float(v)
                if fv > best:
                    best = fv
            return pid, best

        if not num_workers or num_workers <= 1:
            out: Dict[str, float] = {}
            for pid, rec in tqdm(items, desc=f"Aligning ({metric})"):
                k, v = _one(pid, rec)
                out[k] = v
            return out

        out: Dict[str, float] = {}
        with ThreadPoolExecutor(max_workers=num_workers) as ex:
            futs = [ex.submit(_one, pid, rec) for pid, rec in items]
            for fut in tqdm(as_completed(futs), total=len(futs), desc=f"Aligning ({metric})"):
                pid, v = fut.result()
                out[pid] = v
        return out
    
    # ----------------------------------------------------------------------
    # Prediction
    # ----------------------------------------------------------------------

    def _score(self, hits: List[AlignmentHit]) -> List[TermScore]:
        """
        Delegate to scoring strategies (S1–S11).
        """
        scheme = get_scoring_scheme(self.scoring_scheme_name)
        return scheme.score(
            hits=hits,
            train_records=self.train_records,
            max_predictions=self.max_predictions,
        )

    def predict(self, protein_id: str, record: ProteinRecord) -> List[str]:
        """
        Predict GO terms (no scores).
        """
        if self.train_records is None:
            raise ValueError("Model not trained yet. Call train().")

        raw_hits = self._run_alignment_search(record.sequence, protein_id)
        if not raw_hits:
            return []

        # convert to AlignmentHit objects
        hits = self._convert_hits(raw_hits)

        # best-hit special case
        if self.scoring_scheme_name == "best_hit":
            if not hits:
                return []
            top = hits[0]
            return self.train_records[top.sseqid].get_go_terms()[: self.max_predictions]

        # S1–S11 strategy scoring
        term_scores = self._score(hits)
        return [ts.term for ts in term_scores]

    def predict_with_scores(
        self, protein_id: str, record: ProteinRecord
    ) -> List[Tuple[str, float]]:
        """
        Predict GO terms + numeric scores.
        """
        if self.train_records is None:
            raise ValueError("Model not trained yet. Call train().")

        raw_hits = self._run_alignment_search(record.sequence, protein_id)
        if not raw_hits:
            return []

        hits = self._convert_hits(raw_hits)
        if self.scoring_scheme_name == "best_hit":
            if not hits:
                return []
            top = hits[0]
            return [
                (go, 1.0)
                for go in self.train_records[top.sseqid].get_go_terms()
            ][: self.max_predictions]

        term_scores = self._score(hits)
        return [(ts.term, ts.score) for ts in term_scores]

    def predict_data(self, test_dataset: ProteinDataset, with_scores: bool = True, num_workers: int = 1):
        items = list(test_dataset.records.items())
        if not num_workers or num_workers <= 1:
            # Sequential
            if with_scores:
                results = []
                for pid, rec in tqdm(items, desc="Evaluating baseline"):
                    for term, score in self.predict_with_scores(pid, rec):
                        results.append((rec.uid, term, score))
                return results
            else:
                results = []
                for pid, rec in tqdm(items, desc="Evaluating baseline"):
                    for term in self.predict(pid, rec):
                        results.append((rec.uid, term))
                return results
        
        # Parallel
        from concurrent.futures import ThreadPoolExecutor, as_completed
        results = []
        with ThreadPoolExecutor(max_workers=num_workers) as ex:

            if with_scores:
                futures = {
                    ex.submit(self.predict_with_scores, pid, rec): rec
                    for pid, rec in items
                }
                for fut in tqdm(as_completed(futures), total=len(futures), desc="Evaluating baseline"):
                    rec = futures[fut]
                    for term, score in fut.result():
                        results.append((rec.uid, term, score))
            else:
                futures = {
                    ex.submit(self.predict, pid, rec): rec
                    for pid, rec in items
                }
                for fut in tqdm(as_completed(futures), total=len(futures), desc="Evaluating baseline"):
                    rec = futures[fut]
                    for term in fut.result():
                        results.append((rec.uid, term))

        return results
    def predict_data(self, test_dataset: ProteinDataset, with_scores: bool = True, num_workers: int = 1):
        items = list(test_dataset.records.items())
        if not num_workers or num_workers <= 1:
            # Sequential
            if with_scores:
                results = []
                for pid, rec in tqdm(items, desc="Evaluating baseline"):
                    for term, score in self.predict_with_scores(pid, rec):
                        results.append((rec.uid, term, score))
                return results
            else:
                results = []
                for pid, rec in tqdm(items, desc="Evaluating baseline"):
                    for term in self.predict(pid, rec):
                        results.append((rec.uid, term))
                return results
        
        # Parallel
        from concurrent.futures import ThreadPoolExecutor, as_completed
        results = []
        with ThreadPoolExecutor(max_workers=num_workers) as ex:

            if with_scores:
                futures = {
                    ex.submit(self.predict_with_scores, pid, rec): rec
                    for pid, rec in items
                }
                for fut in tqdm(as_completed(futures), total=len(futures), desc="Evaluating baseline"):
                    rec = futures[fut]
                    for term, score in fut.result():
                        results.append((rec.uid, term, score))
            else:
                futures = {
                    ex.submit(self.predict, pid, rec): rec
                    for pid, rec in items
                }
                for fut in tqdm(as_completed(futures), total=len(futures), desc="Evaluating baseline"):
                    rec = futures[fut]
                    for term in fut.result():
                        results.append((rec.uid, term))

        return results

    def align(self, protein_id: str, record: ProteinRecord) -> List[AlignmentHit]:
        """
        Run the underlying aligner and return standardized AlignmentHit objects.
        Useful for evaluation & *splitting* (max sim to train), not only GO prediction.
        """
        if self.train_records is None or len(self.train_records) == 0:
            raise ValueError("Model not trained yet. Call train().")

        raw_hits = self._run_alignment_search(record.sequence, protein_id)
        if not raw_hits:
            return []
        return self._convert_hits(raw_hits)

    def max_similarity_to_train(
        self,
        test_data: ProteinDataset,
        metric: str = "pident",
        *,
        num_workers: int = 1,
        default: float = 0.0,
    ) -> Dict[str, float]:
        """
        Compute per-test protein maximum similarity to ANY training protein,
        according to a hit-level metric from AlignmentHit:
          - "pident" (percent identity)
          - "qcovs" (query coverage)
          - "bitscore"
          - or any other AlignmentHit field you store via raw hit conversion.

        Returns: {protein_id: max(metric over hits)}.
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed

        items = list(test_data.records.items())

        def _one(pid: str, rec: ProteinRecord) -> Tuple[str, float]:
            hits = self.align(pid, rec)
            if not hits:
                return pid, default
            best = default
            for h in hits:
                v = getattr(h, metric, None)
                if v is None:
                    continue
                if float(v) > best:
                    best = float(v)
            return pid, best

        if not num_workers or num_workers <= 1:
            out: Dict[str, float] = {}
            for pid, rec in tqdm(items, desc=f"Aligning ({metric})"):
                k, v = _one(pid, rec)
                out[k] = v
            return out

        out: Dict[str, float] = {}
        with ThreadPoolExecutor(max_workers=num_workers) as ex:
            futs = [ex.submit(_one, pid, rec) for pid, rec in items]
            for fut in tqdm(as_completed(futs), total=len(futs), desc=f"Aligning ({metric})"):
                pid, v = fut.result()
                out[pid] = v
        return out