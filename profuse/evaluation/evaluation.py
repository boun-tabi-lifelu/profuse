import numpy as np
from typing import List, Tuple, Dict
import pandas as pd
from collections import defaultdict


def roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """
    Compute ROC AUC score from scratch for binary classification.

    Args:
        y_true: True binary labels (0 or 1)
        y_score: Target scores (probability estimates)

    Returns:
        Area Under ROC Curve (AUC)
    """
    # Sort by descending prediction scores
    indices = np.argsort(y_score)[::-1]
    y_true = y_true[indices]
    y_score = y_score[indices]

    # Calculate cumulative sums of positive samples
    tps = np.cumsum(y_true)
    fps = np.cumsum(1 - y_true)

    # Calculate recall and precision
    tpr = tps / tps[-1] if tps[-1] > 0 else np.zeros_like(tps)
    fpr = fps / fps[-1] if fps[-1] > 0 else np.zeros_like(fps)

    # Compute AUC using trapezoidal rule
    auc = np.trapz(tpr, fpr)
    return auc


def average_precision_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """
    Compute average precision score from scratch for binary classification.

    Args:
        y_true: True binary labels (0 or 1)
        y_score: Target scores (probability estimates)

    Returns:
        Average precision score
    """
    # Sort by descending prediction scores
    indices = np.argsort(y_score)[::-1]
    y_true = y_true[indices]

    # Compute precision and recall values
    tp_cumsum = np.cumsum(y_true)
    precision = tp_cumsum / (np.arange(len(y_true)) + 1)
    recall = tp_cumsum / np.sum(y_true) if np.sum(y_true) > 0 else np.zeros_like(tp_cumsum)

    # Compute average precision
    ap = np.sum(precision * y_true) / np.sum(y_true) if np.sum(y_true) > 0 else 0
    return ap


def load_and_align_data(pred_file: str, truth_file: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Load and align prediction scores with ground truth labels.

    Args:
        pred_file: Path to predictions TSV file
        truth_file: Path to ground truth TSV file

    Returns:
        y_true: Binary matrix of true labels
        y_score: Matrix of prediction scores
        go_terms: List of GO term IDs
    """
    # Load data
    pred_df = pd.read_csv(pred_file, sep='\t', header=None, names=['protein', 'go_term', 'score'])
    truth_df = pd.read_csv(truth_file, sep='\t', header=None, names=['protein', 'go_term'])

    # Get all unique proteins and GO terms
    proteins = sorted(pred_df['protein'].unique())
    go_terms = sorted(pred_df['go_term'].unique())

    # Create mapping dictionaries
    protein_to_idx = {p: i for i, p in enumerate(proteins)}
    go_to_idx = {g: i for i, g in enumerate(go_terms)}

    # Initialize matrices
    y_true = np.zeros((len(proteins), len(go_terms)))
    y_score = np.zeros_like(y_true, dtype=np.float32)

    # Fill prediction scores
    for _, row in pred_df.iterrows():
        i = protein_to_idx[row['protein']]
        j = go_to_idx[row['go_term']]
        y_score[i, j] = row['score']

    # Fill ground truth labels
    for _, row in truth_df.iterrows():
        if row['go_term'] in go_to_idx and row['protein'] in protein_to_idx:
            i = protein_to_idx[row['protein']]
            j = go_to_idx[row['go_term']]
            y_true[i, j] = 1

    return y_true, y_score, go_terms


def evaluate(y_true: np.ndarray, y_score: np.ndarray) -> Dict[str, float]:
    """
    Compute evaluation metrics for all GO terms.

    Args:
        y_true: Binary matrix of true labels
        y_score: Matrix of prediction scores

    Returns:
        Dictionary containing:
        - macro_auc: Macro-averaged ROC-AUC
        - macro_ap: Macro-averaged Average Precision
        - per_term_metrics: Dictionary of per-term metrics
    """
    results = {
        'macro_auc': 0.0,
        'macro_ap': 0.0,
        'per_term_metrics': {}
    }

    n_terms = y_true.shape[1]
    valid_terms = 0

    for j in range(n_terms):
        term_true = y_true[:, j]
        term_scores = y_score[:, j]

        # Skip terms with no positive samples
        if np.sum(term_true) == 0:
            continue

        # Compute metrics
        auc = roc_auc_score(term_true, term_scores)
        ap = average_precision_score(term_true, term_scores)

        results['macro_auc'] += auc
        results['macro_ap'] += ap
        valid_terms += 1

        results['per_term_metrics'][j] = {
            'auc': auc,
            'ap': ap,
            'n_positives': int(np.sum(term_true))
        }

    # Compute macro averages
    if valid_terms > 0:
        results['macro_auc'] /= valid_terms
        results['macro_ap'] /= valid_terms

    return results


if __name__ == "__main__":
    # Load and align data
    y_true, y_score, go_terms = load_and_align_data(
        pred_file='/Users/nazlicanaka/Desktop/esm-predictions/esm-mf/95/cafaeval/predictions.tsv',
        truth_file='/Users/nazlicanaka/Desktop/eval-esm/mf/ground_truth_propagated_95.tsv'
    )

    # Evaluate performance
    results = evaluate(y_true, y_score)

    # Print results
    print(f"Macro-averaged ROC-AUC: {results['macro_auc']:.4f}")
    print(f"Macro-averaged Average Precision: {results['macro_ap']:.4f}")
    print(f"Evaluated {len(results['per_term_metrics'])} GO terms with positive samples")

    # Print top 5 performing terms
    print("\nTop 5 performing GO terms:")
    sorted_terms = sorted(
        results['per_term_metrics'].items(),
        key=lambda x: x[1]['ap'],
        reverse=True
    )[:5]

    for term_idx, metrics in sorted_terms:
        print(
            f"{go_terms[term_idx]:<12} AP: {metrics['ap']:.4f}  AUC: {metrics['auc']:.4f}  Positives: {metrics['n_positives']}")