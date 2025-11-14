from collections import Counter
from typing import Dict, List, Tuple
from profuse.data.dataset import ProteinDataset
from profuse.models.baselines.base import Baseline


class NaiveBaseline(Baseline):
    def __init__(self, top_n: int = 20):
        """
        Initialize naive baseline predictor for GO term prediction.
        Args:
            top_n: Number of most frequent GO terms to predict
        """
        self.top_n = top_n
        self.term_frequencies = Counter()

    def train(self, train_data: ProteinDataset) -> None:
        """
        Compute GO term frequencies from training data.
        Note: train_data is already filtered to a single aspect by ProteinDatasetManager.
        Args:
            train_data: ProteinDataset containing training proteins and their single-aspect annotations
        """
        for record in train_data.records.values():
            for annotation in record.go_annotations:
                self.term_frequencies[annotation.term_id] += 1

    def predict(self, protein_id: str) -> List[str]:
        """
        Predict GO terms for a protein using the most frequent terms.
        Args:
            protein_id: ID of the protein to predict for
        Returns:
            List of predicted GO terms for the single aspect this baseline was trained on
        """
        return [term for term, _ in self.term_frequencies.most_common(self.top_n)]

    def predict_with_scores(self, protein_id: str) -> List[Tuple[str, float]]:
        """
        Predict GO terms with their frequency scores for a protein.
        Args:
            protein_id: ID of the protein to predict for
        Returns:
            List of (GO_term, frequency_score) tuples ranked by frequency
        """
        # Get top terms with their frequencies
        top_terms = self.term_frequencies.most_common(self.top_n)
        # Convert frequencies to relative scores (normalize by max frequency)
        if top_terms:
            max_freq = top_terms[0][1]
            return [(term, freq / max_freq) for term, freq in top_terms]
        return []
