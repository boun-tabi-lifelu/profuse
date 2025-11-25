from abc import ABC, abstractmethod
from typing import List, Dict, Optional
import csv
import os
from profuse.data.dataset import ProteinDataset, ProteinRecord


class Baseline(ABC):
    """Abstract base class for all baseline function predictors."""

    @abstractmethod
    def train(self, train_data: ProteinDataset) -> None:
        """
        Prepare baseline model from training data.
        Could involve building reference databases, computing frequencies, etc.

        Args:
            train_data: Dataset containing training proteins and their annotations
        """
        pass

    @abstractmethod
    def predict(self, protein_id: str) -> List[str]:
        """
        Predict GO terms for a given protein.


        Args:
            protein_id: ID of the protein to predict for

        Returns:
            List of predicted GO terms for the single aspect this baseline was trained on
        """
        pass

        def to_score_vector(
            self,
            protein_id: str,
            label_map: Dict[str, int],
            record: Optional[ProteinRecord] = None,
        ) -> torch.Tensor:
            """
            Convenience helper: map predictions onto a fixed label vector.
            Used by ensemble wrappers.

            Args:
                protein_id: ID of the protein
                label_map: mapping from GO term -> index
                record: Optional ProteinRecord for baselines that need it.

            Returns:
                torch.FloatTensor of shape [num_labels].
            """
            num_labels = len(label_map)
            scores = [0.0] * num_labels

            # Try predict_with_scores first, with or without record
            if hasattr(self, "predict_with_scores"):
                try:
                    preds = self.predict_with_scores(protein_id, record)  # type: ignore[arg-type]
                except TypeError:
                    preds = self.predict_with_scores(protein_id)  # type: ignore[call-arg]
            else:
                # Fallback: predict with rank-based scores
                try:
                    terms = self.predict(protein_id, record)  # type: ignore[arg-type]
                except TypeError:
                    terms = self.predict(protein_id)  # type: ignore[call-arg]
                preds = [(go, 1.0 / (i + 1)) for i, go in enumerate(terms)]

            for term, s in preds:
                idx = label_map.get(term)
                if idx is not None:
                    scores[idx] = float(s)

            return scores

    def save_predictions_csv(self, protein_ids: List[str], output_file: str) -> str:
        """
        Save predictions for multiple proteins in CSV format without headers.
        
        Args:
            protein_ids: List of protein IDs to predict for
            output_file: Path to save CSV file
        
        Returns:
            Path to saved file
        """
        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_file) if os.path.dirname(output_file) else ".", exist_ok=True)
        
        with open(output_file, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            
            for protein_id in protein_ids:
                try:
                    # Try to get predictions with scores if available
                    if hasattr(self, 'predict_with_scores'):
                        predictions_with_scores = self.predict_with_scores(protein_id)
                        
                        if predictions_with_scores:
                            # Use actual scores to calculate probabilities
                            scores = [score for _, score in predictions_with_scores]
                            
                            if len(scores) > 0:
                                # Normalize scores to probabilities using softmax-like approach
                                max_score = max(scores)
                                min_score = min(scores) if len(scores) > 1 else max_score - 1
                                
                                # Avoid division by zero
                                score_range = max_score - min_score
                                if score_range == 0:
                                    # All scores are equal, use uniform probabilities
                                    probabilities = [1.0 / len(scores)] * len(scores)
                                else:
                                    # Normalize to [0,1] range and apply softmax
                                    import math
                                    normalized_scores = [(score - min_score) / score_range for score in scores]
                                    exp_scores = [math.exp(score * 5) for score in normalized_scores]  # Scale factor 5 for better separation
                                    sum_exp = sum(exp_scores)
                                    probabilities = [exp_score / sum_exp for exp_score in exp_scores]
                                
                                # Write predictions with score-based probabilities
                                for (go_term, score), probability in zip(predictions_with_scores, probabilities):
                                    writer.writerow([protein_id, go_term, probability])
                                continue
                    
                    # Fallback to regular predictions with rank-based probabilities
                    predictions = self.predict(protein_id)
                    
                    if predictions:  # Only write if there are predictions
                        for i, go_term in enumerate(predictions):
                            # Use rank-based probability as fallback
                            annotation_probability = 1.0 / (i + 1)
                            writer.writerow([protein_id, go_term, annotation_probability])
                            
                except Exception as e:
                    # Skip proteins that can't be predicted for
                    continue
        
        return output_file
