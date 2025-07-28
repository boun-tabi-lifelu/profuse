from abc import ABC, abstractmethod
from collections import defaultdict
from typing import List, Dict, Optional, Any, Literal, Tuple
from profuse.data.dataset import ProteinDataset
from profuse.models.baselines.base import Baseline


class AlignmentBasedBaseline(Baseline):
    """
    Abstract base class for alignment-based baseline function predictors.

    This class provides common functionality for BLAST, DIAMOND, MMSeqs2, etc.
    Subclasses need to implement the specific alignment tool integration.
    """

    def __init__(
        self,
        max_predictions: int = 100,
        scoring_scheme: Literal["best_hit", "top_k", "frequency_weighted"] = "top_k",
        k: int = 5,
        coverage_threshold: float = 0.5,
        evalue_threshold: float = 1e-5,
    ):
        """
        Initialize alignment-based baseline.
        Args:
            max_predictions: Maximum number of predictions to return
            scoring_scheme: Method for scoring and combining hits
            k: Number of top hits to consider from alignment search
            coverage_threshold: Minimum query coverage for hits
            evalue_threshold: Maximum e-value for hits
        """
        self.max_predictions = max_predictions
        self.scoring_scheme = scoring_scheme
        self.k = k
        self.coverage_threshold = coverage_threshold
        self.evalue_threshold = evalue_threshold
        self.train_records = None
        """
        Initialize alignment-based baseline.

        Args:
            aspect: GO aspect to predict ("MFO", "BPO", or "CCO")
            max_predictions: Maximum number of predictions to return
            scoring_scheme: Method for scoring and combining hits
            k: Number of top hits to consider from alignment search
            coverage_threshold: Minimum query coverage for hits
            evalue_threshold: Maximum e-value for hits
        """
        self.max_predictions = max_predictions
        self.scoring_scheme = scoring_scheme
        self.k = k
        self.coverage_threshold = coverage_threshold
        self.evalue_threshold = evalue_threshold
        self.train_records = None

    @abstractmethod
    def _build_database(self, train_data: ProteinDataset) -> None:
        """
        Build alignment database from training data.
        Each tool (BLAST, DIAMOND, MMSeqs2) implements this differently.

        Args:
            train_data: ProteinDataset containing training proteins and their annotations
        """
        pass

    @abstractmethod
    def _run_alignment_search(self, query_seq: str, query_id: str) -> List[Dict[str, Any]]:
        """
        Run alignment search against the database.
        Each tool implements this differently.

        Args:
            query_seq: Query protein sequence
            query_id: Query protein ID (to exclude self-hits)

        Returns:
            List of (hit_id, score) tuples sorted by score (descending)
        """
        pass

    def train(self, train_data: ProteinDataset) -> None:
        """
        Prepare alignment-based baseline model from training data.

        Args:
            train_data: Dataset containing training proteins and their annotations
        """
        self.train_records = train_data.records
        self._build_database(train_data)

    def predict(self, protein_id: str) -> List[str]:
        """
        Predict GO terms using alignment for the single aspect this baseline was trained on.

        Args:
            protein_id: ID of the protein to predict for

        Returns:
            List of predicted GO terms for the single aspect this baseline was trained on
        """
        if self.train_records is None:
            raise ValueError("Model not trained yet. Call train() first.")

        if protein_id not in self.train_records:
            return []  # No prediction for unknown proteins

        query_seq = self.train_records[protein_id].sequence

        # Run alignment search
        hits = self._run_alignment_search(query_seq, protein_id)

        # Transfer GO terms based on scoring scheme
        return self.transfer_go_terms(hits)

    def _score_alignment_hits(self, hits: List[Dict[str, Any]]) -> List[str]:
        """
        Score alignment hits and return ranked GO terms for the single aspect.

        Args:
            hits: List of alignment hits

        Returns:
            List of GO terms ranked by score
        """
        term_scores = defaultdict(float)

        for hit in hits:
            target_id = hit["sseqid"]
            hit_score = self._calculate_hit_score(hit)

            if target_id in self.train_records:
                target_record = self.train_records[target_id]

                # Get GO terms - they're already filtered to the single aspect by ProteinDatasetManager
                go_terms = target_record.get_go_terms()

                for go_term in go_terms:
                    term_scores[go_term] += hit_score

        # Sort by score and return terms
        sorted_terms = sorted(term_scores.items(), key=lambda x: x[1], reverse=True)
        return [term for term, score in sorted_terms]

    def _calculate_hit_score(self, hit: Dict[str, Any]) -> float:
        """
        Calculate a score for an alignment hit based on scoring scheme.

        Args:
            hit: Alignment hit with keys like evalue, bitscore, qcovs

        Returns:
            Numerical score for the hit
        """
        if self.scoring_scheme == "best_hit":
            return 1.0  # All hits get equal weight, only top hit matters
        elif self.scoring_scheme == "top_k":
            return 1.0  # All hits get equal weight
        elif self.scoring_scheme == "frequency_weighted":
            # Use bitscore if available, otherwise inverse of evalue
            if "bitscore" in hit:
                return float(hit["bitscore"])
            elif "evalue" in hit:
                return 1.0 / (
                    float(hit["evalue"]) + 1e-10
                )  # Add small value to avoid division by zero
            else:
                return 1.0
        else:
            return 1.0

    def transfer_go_terms(self, hits: List[Dict[str, Any]]) -> List[str]:
        """
        Transfer GO terms from alignment hits using the scoring scheme.
        Works with the single aspect this baseline was trained on.

        Args:
            hits: List of alignment hits with keys: qseqid, sseqid, evalue, bitscore, qcovs

        Returns:
            List of predicted GO terms for the single aspect this baseline was trained on
        """
        if not hits:
            return []

        # For best_hit scoring, only consider the first hit
        if self.scoring_scheme == "best_hit":
            hits_to_process = hits[:1]
        else:
            hits_to_process = hits

        # Score alignment hits and get top predictions for the single aspect
        scored_terms = self._score_alignment_hits(hits_to_process)

        # Return top predictions based on max_predictions
        return scored_terms[: self.max_predictions]

    def evaluate(self, test_data: Dict[str, List[str]]) -> Dict[str, float]:
        """
        Evaluate predictions against test data for the single aspect this baseline was trained on.

        Args:
            test_data: Dictionary mapping protein IDs to their true GO terms for this aspect
                      Format: {"protein1": ["GO:term1", "GO:term2"], ...}

        Returns:
            Dictionary with evaluation metrics for this aspect
            Format: {"precision": 0.8, "recall": 0.7, "f1": 0.75}
        """
        if self.train_records is None:
            raise ValueError("Model not trained yet. Call train() first.")

        if not test_data:
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

        total_precision = 0.0
        total_recall = 0.0
        n_proteins = len(test_data)

        for protein_id, true_terms in test_data.items():
            predictions = self.predict(protein_id)

            correct_predictions = set(predictions) & set(true_terms)
            precision = len(correct_predictions) / len(predictions) if predictions else 0
            recall = len(correct_predictions) / len(true_terms) if true_terms else 0

            total_precision += precision
            total_recall += recall

        avg_precision = total_precision / n_proteins if n_proteins > 0 else 0
        avg_recall = total_recall / n_proteins if n_proteins > 0 else 0
        f1 = (
            2 * (avg_precision * avg_recall) / (avg_precision + avg_recall)
            if (avg_precision + avg_recall) > 0
            else 0
        )

        return {"precision": avg_precision, "recall": avg_recall, "f1": f1}
