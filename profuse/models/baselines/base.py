from abc import ABC, abstractmethod
from typing import List, Dict
from profuse.data.dataset import ProteinDataset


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

    @abstractmethod
    def evaluate(self, test_data: Dict[str, List[str]]) -> Dict[str, float]:
        """
        Evaluate the baseline model on test data.

        Note: The test data is already filtered to the same single aspect as the training data.

        Args:
            test_data: Dictionary mapping protein IDs to their list of true GO terms for the single aspect

        Returns:
            Dictionary containing evaluation metrics (precision, recall, F1, etc.)
        """
        pass
