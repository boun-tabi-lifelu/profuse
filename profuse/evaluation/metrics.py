import numpy as np
from typing import Dict, List, Tuple
from pathlib import Path
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

def calculate_fmax(predictions: pd.DataFrame, ground_truth: pd.DataFrame) -> Tuple[float, float]:
    """
    Calculate maximum F1 score over different thresholds.
    
    This function computes the maximum F1 score by testing different probability
    thresholds. For each threshold, it converts probabilities to binary predictions
    and calculates precision and recall.
    
    Parameters
    ----------
    predictions : pd.DataFrame
        DataFrame containing model predictions with columns:
        - protein_id: Protein identifier
        - go_term_id: GO term identifier
        - probability: Predicted probability for the GO term
    ground_truth : pd.DataFrame
        DataFrame containing ground truth annotations with columns:
        - protein_id: Protein identifier
        - go_term_id: GO term identifier
    
    Returns
    -------
    Tuple[float, float]
        A tuple containing:
        - fmax: Maximum F1 score achieved
        - threshold: Probability threshold that achieved the maximum F1 score
    
    Examples
    --------
    >>> preds = pd.DataFrame({
    ...     'protein_id': ['P1', 'P1'],
    ...     'go_term_id': ['GO:1', 'GO:2'],
    ...     'probability': [0.9, 0.1]
    ... })
    >>> truth = pd.DataFrame({
    ...     'protein_id': ['P1'],
    ...     'go_term_id': ['GO:1']
    ... })
    >>> fmax, threshold = calculate_fmax(preds, truth)
    """
    thresholds = np.arange(0.0, 1.01, 0.01)
    f1_scores = []
    
    for threshold in thresholds:
        pred_positive = predictions[predictions['probability'] >= threshold]
        pred_pairs = set(zip(pred_positive['protein_id'], pred_positive['go_term_id']))
        true_pairs = set(zip(ground_truth['protein_id'], ground_truth['go_term_id']))
        
        tp = len(pred_pairs & true_pairs)
        fp = len(pred_pairs - true_pairs)
        fn = len(true_pairs - pred_pairs)
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        f1_scores.append(f1)
    
    fmax_idx = np.argmax(f1_scores)
    return f1_scores[fmax_idx], thresholds[fmax_idx]

def calculate_aupr(predictions: pd.DataFrame, ground_truth: pd.DataFrame) -> float:
    """
    Calculate Area Under Precision-Recall Curve.
    
    Parameters
    ----------
    predictions : pd.DataFrame
        DataFrame containing model predictions
    ground_truth : pd.DataFrame
        DataFrame containing ground truth annotations
    
    Returns
    -------
    float
        Area Under the Precision-Recall Curve score
    """
    merged = predictions.merge(ground_truth, on=['protein_id', 'go_term_id'], how='left')
    y_true = (merged['go_term_id'].notna()).astype(int)
    return average_precision_score(y_true, predictions['probability'])

def calculate_auc(predictions: pd.DataFrame, ground_truth: pd.DataFrame) -> float:
    """
    Calculate Area Under ROC Curve.
    
    Parameters
    ----------
    predictions : pd.DataFrame
        DataFrame containing model predictions
    ground_truth : pd.DataFrame
        DataFrame containing ground truth annotations
    
    Returns
    -------
    float
        Area Under the ROC Curve score
    """
    merged = predictions.merge(ground_truth, on=['protein_id', 'go_term_id'], how='left')
    y_true = (merged['go_term_id'].notna()).astype(int)
    return roc_auc_score(y_true, predictions['probability'])

def evaluate_predictions(predictions: pd.DataFrame, ground_truth: pd.DataFrame) -> Dict[str, float]:
    """
    Evaluate predictions using multiple metrics.
    
    This function computes multiple evaluation metrics for protein function predictions:
    - Fmax: Maximum F1 score across different probability thresholds
    - AUPR: Area Under the Precision-Recall Curve
    - AUC: Area Under the ROC Curve
    
    Parameters
    ----------
    predictions : pd.DataFrame
        DataFrame containing model predictions with columns:
        - protein_id: Protein identifier
        - go_term_id: GO term identifier
        - probability: Predicted probability for the GO term
    ground_truth : pd.DataFrame
        DataFrame containing ground truth annotations with columns:
        - protein_id: Protein identifier
        - go_term_id: GO term identifier
    
    Returns
    -------
    Dict[str, float]
        Dictionary containing metric names and their values:
        - fmax: Maximum F1 score
        - fmax_threshold: Threshold that achieved the maximum F1 score
        - aupr: Area Under Precision-Recall Curve
        - auc: Area Under ROC Curve
    """
    fmax, threshold = calculate_fmax(predictions, ground_truth)
    aupr = calculate_aupr(predictions, ground_truth)
    auc = calculate_auc(predictions, ground_truth)
    
    return {
        'fmax': fmax,
        'fmax_threshold': threshold,
        'aupr': aupr,
        'auc': auc
    } 