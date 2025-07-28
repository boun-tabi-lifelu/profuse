from collections import Counter
from typing import Dict, List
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

    def evaluate(self, test_data: Dict[str, List[str]]) -> Dict[str, float]:
        """
        Evaluate predictions against test data.
        Note: test_data is already filtered to the same single aspect as the training data.
        Args:
            test_data: Dictionary mapping protein IDs to their list of true GO terms for the single aspect
        Returns:
            Dictionary containing evaluation metrics (precision, recall, F1, etc.)
        """
        if not self.term_frequencies:
            raise ValueError("Model not trained yet. Call train() first.")

        if not test_data:
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

        total_precision = 0.0
        total_recall = 0.0
        n_proteins = len(test_data)

        # Get predictions once (same for all proteins in naive baseline)
        predictions = self.predict("dummy")  # protein_id doesn't matter for naive baseline

        for _, true_terms in test_data.items():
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
