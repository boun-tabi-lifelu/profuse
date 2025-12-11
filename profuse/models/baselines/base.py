from abc import ABC, abstractmethod
from typing import List, Tuple
import pandas as pd
from profuse.data.dataset import ProteinDataset, ProteinRecord
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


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

    def evaluate_dataset(
        self,
        dataset: ProteinDataset,
        with_scores: bool = True,
        num_workers: int = 0,
        batch_size: int = 1000,
        use_batch: bool = False,
        desc: str = "Evaluating baseline",
    ):
        """
        Evaluate the baseline on all records in a ProteinDataset.

        Args:
            dataset: Dataset to evaluate
            with_scores: Whether to return scores with predictions
            num_workers: Number of parallel workers (ignored if batch mode is used)
            batch_size: Number of proteins per batch for batch prediction
            use_batch: Whether to use batch prediction if available (default: True)
            desc: Description for progress bar

        Returns:
            If with_scores=True:
                List[(protein_uid, GO_term, score)]
            else:
                List[(protein_uid, GO_term)]
        """
        items = list(dataset.records.items())

        # Use batch prediction if available (much faster for alignment-based methods)
        if use_batch and with_scores and hasattr(self, 'predict_batch_with_scores'):
            return self._evaluate_batched(items, batch_size, desc)

        # Sequential
        if not num_workers or num_workers <= 1:
            if with_scores:
                results: List[Tuple[str, str, float]] = []
                for pid, rec in tqdm(items, desc=desc):
                    for term, score in self.predict_with_scores(pid, rec):
                        results.append((rec.uid, term, score))
                return results
            else:
                results: List[Tuple[str, str]] = []
                for pid, rec in tqdm(items, desc=desc):
                    for term in self.predict(pid, rec):
                        results.append((rec.uid, term))
                return results

        # Parallel (threads) - fallback for methods without batch support
        results = []
        with ThreadPoolExecutor(max_workers=num_workers) as ex:
            if with_scores:
                futures = {
                    ex.submit(self.predict_with_scores, pid, rec): rec
                    for pid, rec in items
                }
                for fut in tqdm(as_completed(futures), total=len(futures), desc=desc):
                    rec = futures[fut]
                    for term, score in fut.result():
                        results.append((rec.uid, term, score))
            else:
                futures = {
                    ex.submit(self.predict, pid, rec): rec
                    for pid, rec in items
                }
                for fut in tqdm(as_completed(futures), total=len(futures), desc=desc):
                    rec = futures[fut]
                    for term in fut.result():
                        results.append((rec.uid, term))

        return results

    def _evaluate_batched(
        self,
        items: List[Tuple[str, ProteinRecord]],
        batch_size: int,
        desc: str,
    ) -> List[Tuple[str, str, float]]:
        """
        Evaluate using batch prediction for better performance.
        
        Args:
            items: List of (protein_id, ProteinRecord) tuples
            batch_size: Number of proteins per batch
            desc: Description for progress bar
            
        Returns:
            List of (protein_uid, GO_term, score) tuples
        """
        results = []
        batches = [items[i:i + batch_size] for i in range(0, len(items), batch_size)]
        
        for batch in tqdm(batches, desc=f"{desc} (batch)"):
            batch_results = self.predict_batch_with_scores(batch)
            results.extend(batch_results)
        
        return results

    # ---------------------------------------------------------------------
    # Optional: CSV writer on top of evaluate_dataset
    # ---------------------------------------------------------------------
    def save_predictions_csv(
        self,
        dataset: ProteinDataset,
        output_file: str,
        with_scores: bool = True,
        num_workers: int = 0,
    ) -> str:
        """
        Convenience method: run predictions on a ProteinDataset and
        save them as CSV (protein_id, go_term, score).

        If with_scores=False, score column will be omitted.
        """
  
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        preds = self.evaluate_dataset(
            dataset,
            with_scores=with_scores,
            num_workers=num_workers,
            desc="Saving predictions",
        )

        if with_scores:
            df = pd.DataFrame(preds, columns=["protein_id", "go_term", "score"])
        else:
            df = pd.DataFrame(preds, columns=["protein_id", "go_term"])

        df.to_csv(output_path, index=False)
        return str(output_path)
