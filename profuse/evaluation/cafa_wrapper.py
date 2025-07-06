from pathlib import Path
import tempfile
import pandas as pd
from cafaeval.evaluation import cafa_eval

def _write_pred_to_cafa(pred_df: pd.DataFrame, out_tsv: Path) -> None:
    """
    Convert your CSV (protein_id, go_term_id, probability) into
    CAFA-compatible 3-column TSV.
    """
    pred_df[['protein_id', 'go_term_id', 'probability']].to_csv(
        out_tsv, sep="\t", header=False, index=False
    )

def _write_gt_to_cafa(gt_df: pd.DataFrame, out_tsv: Path) -> None:
    """Ground-truth TSV: protein<TAB>GO   (no probabilities)."""
    gt_df[['protein_id', 'go_term_id']].drop_duplicates().to_csv(
        out_tsv, sep="\t", header=False, index=False
    )

def evaluate_with_cafa(
    gt_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    go_obo: Path,
    th_step: float = 0.01,
) -> dict[str, float]:
    """Return best Fmax and Smin for **one** prediction file."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        gt_tsv   = tmp / "ground_truth.tsv"
        pred_dir = tmp / "preds"
        pred_dir.mkdir()

        _write_gt_to_cafa(gt_df, gt_tsv)
        _write_pred_to_cafa(pred_df, pred_dir / "model.tsv")

        _all_df, best = cafa_eval(
            obo_file=str(go_obo),
            pred_dir=str(pred_dir),
            gt_file=str(gt_tsv),
            th_step=th_step,
            n_cpu=1,
        )

        fmax = best["f"].iloc[0]["f"]
        smin = best["s"].iloc[0]["s"]
        return {"Fmax": float(fmax), "Smin": float(smin)}

