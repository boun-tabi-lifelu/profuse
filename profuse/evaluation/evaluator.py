from pathlib import Path
from typing import Optional, List, Dict
import tempfile
import pandas as pd
import json
import numpy as np

from sklearn.metrics import auc
from profuse.evaluation.cafa_configs import CAFA_DEFAULTS, CafaConfigs
from profuse.evaluation.metrics import evaluate_predictions
from profuse.evaluation.data import BenchmarkDataset
from cafaeval.evaluation import cafa_eval


class Evaluator:

    def __init__(self,
                 predictions_dir: str,
                 ground_truth: pd.DataFrame,
                 go_obo: Optional[Path] = CAFA_DEFAULTS.GO_OBO_PATH,
                 cafa_kwargs: Optional[Dict] = None):
        """
        Initialize the Evaluator with predictions directory, ground truth file, dataset name, GO OBO file, and CAFA evaluator parameters.
        Args:
            predictions_dir: Path to the predictions directory.
            ground_truth_file: Path to the ground truth file. If not provided, the ground truth will be loaded from the dataset.
            ground_truth_dataset: Name of the dataset. If not provided, the ground truth will be loaded from the file.
            go_obo: Path to the GO OBO file. If not provided, the default GO OBO file, used in CAFA5, will be used .
            cafa_kwargs: Dictionary of CAFA evaluator parameters. If not provided, the default CAFA evaluator parameters will be used see CAFA_CONFIGS for more details.
        """
        self.predictions_dir = Path(predictions_dir)
        self.ground_truth = ground_truth
        self.go_obo = Path(go_obo) if go_obo is not None else CAFA_DEFAULTS.GO_OBO_PATH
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
        assert pred_df.shape[1] == 3, "Prediction DataFrame must have 3 columns: protein_id, go_term_id, probability"
        assert pred_df.shape[0] > 0, "Prediction DataFrame must have at least one row"
        assert pred_df.isna().any().any() == False, "Prediction DataFrame must not have any missing values"

        pred_df.to_csv(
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
        assert gt_df.shape[1] == 2, "Ground Truth DataFrame must have 2 columns: protein_id, go_term_id"
        assert gt_df.shape[0] > 0, "Ground Truth DataFrame must have at least one row"
        assert gt_df.isna().any().any() == False, "Ground Truth DataFrame must not have any missing values"

        gt_df.drop_duplicates().to_csv(
            out_tsv, sep="\t", header=False, index=False
        )

    @staticmethod
    def _return_cafa_metrics(all_df: pd.DataFrame, best: pd.DataFrame, metrics: list[str]
                             ) ->  dict[str, dict[tuple, float]]:
        """
        Extracts specified CAFA metrics from the evaluation results.

        This method processes the DataFrames containing all CAFA evaluation results and the best results,
        and returns a dictionary with the requested metrics. It handles three types of metrics:
        1. Ready metrics (Fmax, Smin, etc.) - directly extracted from CAFA results
        2. Calculated metrics (AUPR, AUPRmicro) - computed by calling _calculate_AUPR()
        3. Tau metrics - threshold values extracted from best results

        Args:
            all_df (pd.DataFrame): DataFrame containing all CAFA evaluation results.
            best (pd.DataFrame): DataFrame containing the best CAFA evaluation results.
            metrics (list[str]): The list of metrics to calculate (e.g., "Fmax", "Smin", "AUPR").

        Returns:
            dict[str, dict[tuple, float]]: A dictionary containing the requested metrics with
            (model_name, namespace) tuples as keys.
        """

        result = {}
        for metric in metrics:

            if metric in CafaConfigs.CAFA_READY_METRIC_CHOICES:
                key, col = CafaConfigs.CAFA_READY_METRIC_CHOICES[metric]
                result[metric] = {
                    (model_name, ns): value
                    for (model_name, ns, tau), value in best[key][col].to_dict().items()
                }

            elif metric in CafaConfigs.CAFA_METRIC_CHOICES_TO_CALCULATE:
                if metric == "AUPR":
                    result[metric] = Evaluator._calculate_AUPR(all_df, pr="pr", rc="rc")
                elif metric == "AUPRmicro":
                    result[metric] = Evaluator._calculate_AUPR(all_df, pr="pr_micro", rc="rc_micro")

            elif metric in CafaConfigs.CAFA_TAU_METRICS:
                key = CafaConfigs.CAFA_TAU_METRICS[metric]
                result[metric] = {}
                for idx in best[key].index:
                    model, ns, tau = idx
                    result[metric][(model, ns)] = tau

        return result

    @staticmethod
    def _calculate_AUPR(all_df: pd.DataFrame, pr: str, rc: str) -> dict[tuple, float]:
        """
        Calculate the Area Under the Precision-Recall Curve (AUPR) from the all_df DataFrame.
        This method is used internally to extract AUPR from the CAFA evaluation results.

        Args:
            all_df (pd.DataFrame): DataFrame containing all CAFA evaluation results.
            pr (str): The name of the column containing precision values (pr or pr_micro).
            rc (str): The name of the column containing recall values (rc or rc_micro).

        Returns:
            dict[str, float]: A dictionary containing the AUPR values for each (model, ns) pair.
        """

        result = {}
        # Assume all_df is multi-indexed by (model, ns, tau) and has a 'pr' column
        for (model, ns), group in all_df.groupby(level=['filename', 'ns']):
            # Check if both 'pr' and 'rc' columns exist
            if pr in group.columns and rc in group.columns:

                # Sort the entire group by the 'rc' column in ascending order.
                group_sorted = group.sort_values(by=rc, ascending=True)

                # Extract the sorted 'pr' and 'rc' values as NumPy arrays
                pr_values = group_sorted[pr].values
                rc_values = group_sorted[rc].values

                # Calculate the AUPR using the scikit-learn library
                aupr = auc(rc_values, pr_values)
                result[(model, ns)] = aupr
            else:
                # Assign NaN if 'pr' or 'rc' columns are missing
                result[(model, ns)] = np.nan

        return result

    def _evaluate_with_cafa(self, pred_df: pd.DataFrame, gt_df: pd.DataFrame, metrics: list[str] = None,
                            output_dir: str = None) -> dict[str, dict[tuple, float]]:
        """
        Evaluate a single prediction file using CAFA metrics.
        Allows selection of which metrics to return (e.g., Fmax, Smin, wFmax, wSmin).

        Args:
            pred_df (pd.DataFrame): DataFrame containing prediction data. It must have
                columns 'protein_id', 'go_term_id', and 'probability'.
            gt_df (pd.DataFrame): DataFrame containing ground truth data. This DataFrame should include
                at least 'protein_id' and 'go_term_id' columns.
            metrics (list[str], optional): List of metrics to calculate. Defaults to ["Fmax", "Smin"].

        Returns:
            dict[str, float]: A dictionary containing the requested metrics.
        """
        if metrics is None:
            metrics = ["Fmax", "Fmicro"]

        # Use a user-provided or temporary output directory
        if output_dir is not None:
            out_dir = Path(output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
        else:
            temp_dir = tempfile.TemporaryDirectory()
            out_dir = Path(temp_dir.name)

        gt_tsv = out_dir / "ground_truth.tsv"
        pred_dir = out_dir / "preds"
        pred_dir.mkdir(parents=True, exist_ok=True)

        self._write_gt_to_cafa(gt_df, gt_tsv)
        self._write_pred_to_cafa(pred_df, pred_dir / "model.tsv")

        # Compute CAFA metrics
        _all_df, best = cafa_eval(
            obo_file=str(self.go_obo),
            pred_dir=str(pred_dir),
            gt_file=str(gt_tsv),
            **self.cafa_kwargs
        )

        result = Evaluator._return_cafa_metrics(_all_df, best, metrics)

        if output_dir is None:
            temp_dir.cleanup()  # manually clean up if used
        return result

    def evaluate_all_models(self, metrics: Optional[List[str]] = None
                            ) -> Dict[str, Dict[str, float]]:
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

            profuse_met = evaluate_predictions(pred_df, self.ground_truth)
            cafa_met = self._evaluate_with_cafa(pred_df, self.ground_truth, metrics=metrics)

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
