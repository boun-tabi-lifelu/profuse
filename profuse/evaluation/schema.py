from dataclasses import dataclass, field
from typing import Dict, Optional, List
import numpy as np

@dataclass
class Prediction:
    ids: Dict[str, int]              # protein_id -> row index
    matrix: np.ndarray               # [num_proteins, num_terms] (float)
    propagated_matrix: Optional[np.ndarray] = None    # [num_proteins, num_terms] (float)
    namespace: Optional[str] = None  # "MFO"/"BPO"/"CCO"
    idx_topo: Dict[str, int] = field(default_factory=dict) # term_id -> index in topo order


@dataclass
class GroundTruth:
    ids: Dict[str, int]              # protein_id -> row index
    matrix: np.ndarray               # [num_proteins, num_terms] (bool)
    propagated_matrix: Optional[np.ndarray] = None    # [num_proteins, num_terms] (bool)
    namespace: Optional[str] = None  # "MFO"/"BPO"/"CCO"
    idx_topo: Dict[str, int] = field(default_factory=dict) # term_id -> index in topo order



@dataclass
class ThresholdMetrics:
    tau: float
    pr: Optional[float] = None # Precision
    rc: Optional[float] = None # Recall
    f: Optional[float] = None # F-score
    s: Optional[float] = None # Semantic Distance
    ru: Optional[float] = None # Remaining Uncertainty
    mi: Optional[float] = None # Misinformation
    pr_micro: Optional[float] = None # Micro Precision
    rc_micro: Optional[float] = None # Micro Recall
    f_micro: Optional[float] = None # Micro F-score
    cov: Optional[float] = None # Coverage
    pr_w: Optional[float] = None # Weighted Precision
    rc_w: Optional[float] = None # Weighted Recall
    f_w: Optional[float] = None # Weighted F-score
    s_w: Optional[float] = None # Weighted Semantic Distance
    ru_w: Optional[float] = None # Weighted Remaining Uncertainty
    mi_w: Optional[float] = None # Weighted Misinformation
    pr_micro_w: Optional[float] = None # Weighted Micro Precision
    rc_micro_w: Optional[float] = None # Weighted Micro Recall
    f_micro_w: Optional[float] = None # Weighted Micro F-score
    cov_w: Optional[float] = None # Weighted Coverage


@dataclass
class NamespaceEvaluation:
    filename: str 
    ns: str # Namespace
    curves: List[ThresholdMetrics] = field(default_factory=list) # Curves for each threshold
    best_scores: Dict[str, float] = field(default_factory=dict) # Best scores for each metric
    best_taus: Dict[str, float] = field(default_factory=dict) # Best thresholds for each metric
    cov_max: Dict[str, float] = field(default_factory=dict) # Maximum coverage for each metric
    aupr: Optional[float] = None # Area Under Precision-Recall Curve
    aupr_term_macro: Optional[float] = None # GO-term macro AUPR: mean exact per-term average precision
    auc_roc: Optional[float] = None # Area Under ROC Curve
    aupr_w: Optional[float] = None # Weighted Area Under Precision-Recall Curve
    auc_roc_w: Optional[float] = None # Weighted Area Under ROC Curve
    brier: Optional[float] = None # Brier Score (lower is better)
    brier_w: Optional[float] = None # Weighted Brier Score
    ece: Optional[float] = None # Expected Calibration Error (lower is better)
    ece_w: Optional[float] = None # Weighted Expected Calibration Error
    go_coherence: Optional[float] = None # GO Coherence (higher is better)
    hierarchy_violation: Optional[float] = None # Hierarchy Violation Rate (lower is better)


@dataclass
class EvaluationResults:
    items: List[NamespaceEvaluation] = field(default_factory=list) # List of NamespaceEvaluations
