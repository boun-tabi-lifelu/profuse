from pathlib import Path
import pandas as pd
from typing import Dict

class BenchmarkDataset:
    """
    Handles loading and managing benchmark datasets and their ground truth.
    
    This class provides functionality to load and manage protein function prediction
    benchmark datasets, including their ground truth annotations and model predictions.
    
    Attributes
    ----------
    DATASETS : Dict[str, str]
        Dictionary mapping dataset names to their ground truth file paths
        :no-index:
    name : str
        Name of the benchmark dataset
    ground_truth : pd.DataFrame
        DataFrame containing ground truth annotations
    
    Examples
    --------
    >>> dataset = BenchmarkDataset('pdbch')
    >>> predictions = BenchmarkDataset.load_predictions('model_predictions.csv')
    """
    
    DATASETS = {
        'pdbch': 'data/benchmarks/pdbch/ground_truth.csv',
        'afch': 'data/benchmarks/afch/ground_truth.csv'
    }
    
    def __init__(self, dataset_name: str):
        """
        Initialize benchmark dataset.
        
        Parameters
        ----------
        dataset_name : str
            Name of the benchmark dataset (e.g., 'pdbch', 'afch')
        
        Raises
        ------
        ValueError
            If dataset_name is not in DATASETS
        """
        if dataset_name not in self.DATASETS:
            raise ValueError(f"Unknown dataset: {dataset_name}. Available: {list(self.DATASETS.keys())}")
        
        self.name = dataset_name
        self.ground_truth = self._load_ground_truth()
    
    def _load_ground_truth(self) -> pd.DataFrame:
        """
        Load ground truth data for the benchmark dataset.
        
        Returns
        -------
        pd.DataFrame
            DataFrame containing ground truth annotations with columns:
            - protein_id: Protein identifier
            - go_term_id: GO term identifier
        
        Raises
        ------
        FileNotFoundError
            If ground truth file does not exist
        """
        path = Path(self.DATASETS[self.name])
        if not path.exists():
            raise FileNotFoundError(f"Ground truth file not found: {path}")
        
        return pd.read_csv(path)
    
    @staticmethod
    def load_predictions(predictions_path: Path) -> pd.DataFrame:
        """
        Load model predictions from file.
        
        Parameters
        ----------
        predictions_path : Path
            Path to predictions CSV file
        
        Returns
        -------
        pd.DataFrame
            DataFrame containing model predictions with columns:
            - protein_id: Protein identifier
            - go_term_id: GO term identifier
            - probability: Predicted probability for the GO term
        
        Raises
        ------
        FileNotFoundError
            If predictions file does not exist
        ValueError
            If predictions file is missing required columns
        """
        if not predictions_path.exists():
            raise FileNotFoundError(f"Predictions file not found: {predictions_path}")
        
        df = pd.read_csv(predictions_path)
        required_cols = {'protein_id', 'go_term_id', 'probability'}
        if not required_cols.issubset(df.columns):
            raise ValueError(f"Predictions file must contain columns: {required_cols}")
        
        return df 