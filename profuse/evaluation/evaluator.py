from pathlib import Path
from typing import Optional, List, Dict
import tempfile
import pandas as pd
import json

from profuse.evaluation.configs import Defaults, Configs
from profuse.evaluation.metrics import evaluate_predictions
from profuse.evaluation.data import BenchmarkDataset
from cafaeval.evaluation import cafa_eval


# todo : add cafa_eval import from cafaeval package can not do it here due to git lsf issues


class Evaluator:
    def __init__(self,
                 dataset,
                 predictions_dir,
                 go_obo: Optional[Path] = Defaults.GO_OBO_PATH,
                 cafa_kwargs: Optional[Dict] = None):
        """
        Initialize the Evaluator with a dataset and predictions directory.
        """
        self.benchmark = BenchmarkDataset(dataset)
        self.predictions_dir = Path(predictions_dir)
        self.go_obo = Path(go_obo) if go_obo is not None else Defaults.GO_OBO_PATH
        self.cafa_kwargs = cafa_kwargs or {}  # Default to an empty dict if None is provided

    @staticmethod
    def _load_file_with_extension(file: Path) -> pd.DataFrame:
        """
        Load a CSV or TSV file into a pandas DataFrame.
        """
        suffix = file.suffix.lower()
        if suffix == ".csv":
            return pd.read_csv(file, sep=",")
        elif suffix == ".tsv":
            return pd.read_csv(file, sep="\t")
        else:
            raise ValueError(f"Unsupported file extension: {suffix}. Use .csv or .tsv")

    @staticmethod
    def _validate_columns(df: pd.DataFrame, required: list[str], context: str):
        """
        Check that all required columns are present in the DataFrame.
        Extra columns are allowed. Raise ValueError if any required column is missing.

        Parameters:
            df (pd.DataFrame): The DataFrame to check.
            required (list[str]): List of required column names.
            context (str): Description of the source (e.g., 'prediction file') for error messages.

        Returns:
            None
        """
        missing = [col for col in required if col not in df.columns]
        if missing:
            raise ValueError(
                f"Missing required column(s) in {context}: {missing}. "
                f"Available columns are: {list(df.columns)}"
            )

    @staticmethod
    def _write_pred_to_cafa(pred_df: pd.DataFrame, out_tsv: Path) -> None:
        """
        Writes prediction data to a CAFA-formatted TSV file.

        This method takes a DataFrame containing prediction data and writes it to a file in
        a specific format required for CAFA evaluation. The output file will include the
        columns: protein_id, go_term_id, and probability, separated by tabs, with no header
        or index in the file.

        Parameters:
            pred_df (pd.DataFrame): DataFrame containing prediction data. It must have
                columns 'protein_id', 'go_term_id', and 'probability'.
            out_tsv (Path): Path to the output TSV file.

        Returns:
            None
        """
        pred_df[['protein_id', 'go_term_id', 'probability']].to_csv(
            out_tsv, sep="\t", header=False, index=False
        )

    @staticmethod
    def _write_gt_to_cafa(gt_df: pd.DataFrame, out_tsv: Path) -> None:
        """
        Writes ground truth data to a specified CAFA-compatible TSV file.

        This method processes a DataFrame containing ground truth data and writes a
        CAFA-compatible output TSV file. The output TSV will include distinct pairs
        of protein IDs and GO term IDs.

        Parameters:
        gt_df: pd.DataFrame
            The DataFrame containing ground truth data. This DataFrame should include
            at least 'protein_id' and 'go_term_id' columns.

        out_tsv: Path
            The file path where the CAFA-compatible output TSV will be saved.

        Returns:
        None
        """
        gt_df[['protein_id', 'go_term_id']].drop_duplicates().to_csv(
            out_tsv, sep="\t", header=False, index=False
        )

    def _evaluate_with_cafa(self, pred_df: pd.DataFrame, gt_df: pd.DataFrame, metrics: list[str] = None) -> dict[
        str, float]:
        """
        Evaluate a single prediction file using CAFA metrics.
        Allows selection of which metrics to return (e.g., Fmax, Smin, wFmax, wSmin).

        Parameters:
            pred_df (pd.DataFrame): DataFrame containing prediction data. It must have
                columns 'protein_id', 'go_term_id', and 'probability'.
            gt_df (pd.DataFrame): DataFrame containing ground truth data. This DataFrame should include
                at least 'protein_id' and 'go_term_id' columns.
            metrics (list[str], optional): List of metrics to calculate. Defaults to ["Fmax", "Smin"].

        Returns:
            dict[str, float]: A dictionary containing the requested metrics.
        """
        if metrics is None:
            metrics = ["Fmax", "Smin"]

        for metric in metrics:
            if metric not in Configs.METRIC_CHOICES:
                raise ValueError(
                    f"Unsupported CAFA metric: {metric}. Choose from {list(Configs.METRIC_CHOICES.keys())}")

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            gt_tsv = tmp / "ground_truth.tsv"
            pred_dir = tmp / "preds"
            pred_dir.mkdir()

            Evaluator._write_gt_to_cafa(gt_df, gt_tsv)
            Evaluator._write_pred_to_cafa(pred_df, pred_dir / "model.tsv")

            _all_df, best = cafa_eval(
                obo_file=str(self.go_obo),
                pred_dir=str(pred_dir),
                gt_file=str(gt_tsv),
                **self.cafa_kwargs
            )

            result = {}
            for metric in metrics:
                key, col = Configs.METRIC_CHOICES[metric]
                result[metric] = float(best[key].iloc[0][col])
            return result

    def evaluate_all_models(self, metrics: Optional[List[str]] = None) -> Dict[str, Dict[str, float]]:
        """
        Evaluate all prediction files in the predictions directory using both Profuse and CAFA metrics.

        This method iterates over all prediction files in the predictions directory (supports both .csv and .tsv formats),
        validates that each file contains the required columns, and evaluates each model's predictions against the ground truth.
        For each model, both Profuse and CAFA metrics are computed and combined into a single result dictionary.
        Returns a dictionary mapping model names to their evaluation metrics.

        Args:
            metrics (Optional[List[str]]): List of CAFA metrics to return (e.g., ["Fmax", "Smin", "wFmax", "wSmin"]).

        Returns:
            Dict[str, Dict[str, float]]: A dictionary where each key is a model name and each value is a dictionary of evaluation metrics.
        Raises:
            ValueError: If any prediction file or the ground truth is missing required columns.
        """
        results = {}
        for pred_file in list(self.predictions_dir.glob("*.csv")) + list(self.predictions_dir.glob("*.tsv")):
            model = pred_file.stem
            pred_df = self._load_file_with_extension(pred_file)
            self._validate_columns(pred_df, ["protein_id", "go_term_id", "probability"],
                                   f"prediction file {pred_file.name}")
            gt_df = self.benchmark.ground_truth
            self._validate_columns(gt_df, ["protein_id", "go_term_id"], "ground truth")

            profuse_met = evaluate_predictions(pred_df, gt_df)
            cafa_met = self._evaluate_with_cafa(pred_df, gt_df, metrics=metrics)

            results[model] = {**profuse_met, **cafa_met}
        return results

    @staticmethod
    def print_results(results: dict[str, dict[str, float]]) -> None:
        """
        Print evaluation results in a readable format.
        """
        for model, metrics in results.items():
            print(f"\n{model}:")
            for k, v in metrics.items():
                print(f"  {k}: {v:.4f}")

    @staticmethod
    def save_results(results: dict[str, dict[str, float]], output_file: Path) -> None:
        """
        Save results to a json file.
        """
        out_path = Path(output_file)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w") as fh:
            json.dump(results, fh, indent=2)
        print(f"\nResults saved to {out_path}")
