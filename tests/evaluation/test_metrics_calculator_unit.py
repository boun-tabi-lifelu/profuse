import numpy as np
import pandas as pd
import pytest
from unittest.mock import Mock, MagicMock
from pathlib import Path

from profuse.evaluation.metrics_calculator import MetricsCalculator
from profuse.evaluation.schema import Prediction, GroundTruth, EvaluationResults, NamespaceEvaluation


class FakeOntology:
    def __init__(self, ids, ic_values=None):
        self.ids = list(ids)
        # Presence of .ic controls weighted vs unweighted branch in MetricsCalculator
        self.ic = ic_values  # may be None or list/array
        self.ic_arr = None if ic_values is None else np.asarray(ic_values, dtype=float)
        self.toi_ia = (
            None
            if self.ic_arr is None
            else np.flatnonzero(self.ic_arr > 0).tolist()
        )
        self._ic_map = {
            tid: (self.ic_arr[i] if self.ic_arr is not None else 1.0)
            for i, tid in enumerate(self.ids)
        }

    def get_ic(self, term_id: str) -> float:
        # When ic is None we still return 1.0 so weighting is neutral
        return float(self._ic_map.get(term_id, 1.0))


def test_solidify_prediction_basic():
    mc = MetricsCalculator(tau_step=0.5)
    mat = np.array([[0.1, 0.5, 0.9]])
    mask = mc._solidify_prediction(mat, tau=0.5)
    assert mask.dtype == bool
    # >= threshold
    assert mask.tolist() == [[False, True, True]]


def test_compute_f_and_s():
    mc = MetricsCalculator()
    pr = np.array([0.0, 0.5, 1.0])
    rc = np.array([1.0, 0.5, 0.0])
    f = mc._compute_f(pr, rc)
    # F1: 2PR/(P+R)
    np.testing.assert_allclose(f, np.array([0.0, 0.5, 0.0]))

    ru = np.array([1.0, 2.0])
    mi = np.array([3.0, 4.0])
    s = mc._compute_s(ru, mi)
    np.testing.assert_allclose(s, np.sqrt(ru**2 + mi**2))


def test_confusion_for_tau_unweighted():
    mc = MetricsCalculator()
    # Two proteins, three terms
    gt = np.array([[1, 0, 1],
                   [0, 1, 0]], dtype=bool)
    pred = np.array([[0.6, 0.4, 0.2],
                     [0.7, 0.8, 0.1]], dtype=float)
    # number of GT terms per protein
    num_gt = gt.sum(axis=1)

    out = mc._confusion_for_tau(0.5, gt, pred, num_gt, ic_arr=None, toi=None)
    n, tp, fp, fn, pr_sum, rc_sum = out.tolist()
    # For tau=0.5, predictions >= 0.5:
    # p0: [1,0,0], p1: [1,1,0]
    # intersections: p0: [1,0,0] -> 1; p1: [0,1,0] -> 1
    # mis: p0:0; p1:1 (the term with prob 0.7 not in GT)
    # remaining (FN): p0: GT has 2 terms, predicted 1 correct => 1 FN; p1: GT has 1 term, predicted 1 correct => 0 FN
    assert n == 2  # both rows had at least one prediction
    assert tp == 2
    assert fp == 1
    assert fn == 1
    # pr_sum is sum over rows of TP/Predicted
    # p0: 1/1=1, p1: 1/2=0.5 => 1.5
    assert abs(pr_sum - 1.5) < 1e-6
    # rc_sum is sum over rows of TP/GT_count
    # p0: 1/2=0.5, p1: 1/1=1 => 1.5
    assert abs(rc_sum - 1.5) < 1e-6


def _make_pred_gt_for_terms(terms, gt_sets_per_protein, pred_scores_per_protein):
    # Build idx_topo mapping for terms
    idx_topo = {t: i for i, t in enumerate(terms)}
    # Build matrices
    B = len(gt_sets_per_protein)
    C = len(terms)
    gt_mat = np.zeros((B, C), dtype=bool)
    for i, gos in enumerate(gt_sets_per_protein):
        for go in gos:
            gt_mat[i, idx_topo[go]] = True
    pred_mat = np.zeros((B, C), dtype=float)
    for i, score_map in enumerate(pred_scores_per_protein):
        for go, sc in score_map.items():
            pred_mat[i, idx_topo[go]] = sc
    gt = GroundTruth(ids={f"P{i}": i for i in range(B)}, matrix=gt_mat, propagated_matrix=gt_mat.copy(), idx_topo=idx_topo, namespace="MFO")
    pred = Prediction(ids={f"P{i}": i for i in range(B)}, matrix=pred_mat, propagated_matrix=pred_mat.copy(), idx_topo=idx_topo, namespace="MFO")
    return pred, gt


def test_compute_metrics_unweighted_end_to_end():
    terms = ["GO:1", "GO:2", "GO:3"]
    gt_sets = [{"GO:1", "GO:3"}, {"GO:2"}]
    preds = [
        {"GO:1": 0.9, "GO:2": 0.4},
        {"GO:2": 0.6, "GO:3": 0.1},
    ]
    pred, gt = _make_pred_gt_for_terms(terms, gt_sets, preds)
    ont = FakeOntology(terms, ic_values=None)  # unweighted

    mc = MetricsCalculator(tau_step=0.5)
    df = mc._compute_metrics(pred, gt, ont)
    # Expect rows for tau=0.5 only (since tau_arr starts at step and goes <1)
    assert set(df.columns) == {"n", "tp", "fp", "fn", "pr", "rc"}
    assert len(df) == len(mc.tau_arr)

    # Normalize and basic sanity checks
    ne = np.full(len(mc.tau_arr), gt.matrix.shape[0])
    df_n = mc._normalize(df.copy(), namespace="MFO", ne=ne)
    assert {"ns", "tau", "cov", "mi", "ru", "f", "s", "pr_micro", "rc_micro", "f_micro"}.issubset(df_n.columns)
    # Coverage in [0,1]
    assert (df_n["cov"].between(0, 1)).all()


def test_compute_metrics_fast_matches_reference_for_weighted_and_unweighted():
    terms = ["GO:1", "GO:2", "GO:3", "GO:4"]
    gt_sets = [{"GO:1", "GO:3"}, {"GO:2"}, {"GO:1", "GO:4"}]
    preds = [
        {"GO:1": 0.9, "GO:2": 0.4, "GO:3": 0.8},
        {"GO:2": 0.7, "GO:4": 0.3},
        {"GO:1": 0.6, "GO:3": 0.2, "GO:4": 0.95},
    ]
    pred, gt = _make_pred_gt_for_terms(terms, gt_sets, preds)
    ont = FakeOntology(terms, ic_values=np.array([1.5, 0.0, 2.0, 0.75]))

    mc = MetricsCalculator(tau_step=0.2, n_cpu=1)

    reference_unweighted = mc._compute_metrics(pred, gt, ont, use_weighted=False).reset_index(drop=True)
    fast_unweighted = mc._compute_metrics_fast(pred, gt, ont, use_weighted=False).reset_index(drop=True)
    pd.testing.assert_frame_equal(
        reference_unweighted,
        fast_unweighted,
        check_dtype=False,
        check_exact=False,
        atol=1e-6,
        rtol=1e-6,
    )

    reference_weighted = mc._compute_metrics(pred, gt, ont, use_weighted=True).reset_index(drop=True)
    fast_weighted = mc._compute_metrics_fast(pred, gt, ont, use_weighted=True).reset_index(drop=True)
    pd.testing.assert_frame_equal(
        reference_weighted,
        fast_weighted,
        check_dtype=False,
        check_exact=False,
        atol=1e-6,
        rtol=1e-6,
    )

@pytest.mark.skip(reason="Weighted metrics test is currently skipped.")
def test_compute_metrics_weighted_with_ic():
    terms = ["GO:1", "GO:2"]
    gt_sets = [{"GO:1"}, {"GO:2"}]
    preds = [
        {"GO:1": 0.6},
        {"GO:2": 0.6},
    ]
    pred, gt = _make_pred_gt_for_terms(terms, gt_sets, preds)
    ic_vals = np.array([2.0, 0.5])
    ont = FakeOntology(terms, ic_values=ic_vals)

    mc = MetricsCalculator(tau_step=0.6)
    df = mc._compute_metrics(pred, gt, ont)
    # With tau=0.6, both predictions pass; weighted TP should reflect IC
    # n = 2 rows with predictions
    assert int(df.loc[0, "n"]) == 2
    # tp equals sum of weights on correct terms: 2.0 + 0.5 = 2.5
    assert abs(df.loc[0, "tp"] - 2.5) < 1e-6


def test_best_scores_selection():
    mc = MetricsCalculator(tau_step=0.25)
    # fabricate a metrics df for two namespaces
    data = {
        "ns": ["MFO", "MFO", "BPO", "BPO"],
        "tau": [0.25, 0.5, 0.25, 0.5],
        "f": [0.6, 0.8, 0.3, 0.7],
        "s": [0.9, 0.4, 0.8, 0.2],
        "cov": [1, 1, 1, 1],
    }
    df = pd.DataFrame(data)
    best = mc._best_scores(df)
    # f picks max, s picks min
    assert abs(best["MFO"]["f"]["best_score"] - 0.8) < 1e-9
    assert abs(best["MFO"]["s"]["best_score"] - 0.4) < 1e-9
    assert abs(best["BPO"]["f"]["best_score"] - 0.7) < 1e-9
    assert abs(best["BPO"]["s"]["best_score"] - 0.2) < 1e-9

def test_confusion_for_tau_with_ic_weighting():
    """Test _confusion_for_tau with IC weighting."""
    mc = MetricsCalculator()
    # Simple case: 2 proteins, 2 terms
    gt = np.array([[1, 0],
                   [0, 1]], dtype=bool)
    pred = np.array([[0.8, 0.3],
                     [0.2, 0.9]], dtype=float)
    num_gt = gt.sum(axis=1)  # [1, 1]
    ic_arr = np.array([2.0, 3.0])  # IC weights for terms
    
    out = mc._confusion_for_tau(0.5, gt, pred, num_gt, ic_arr=ic_arr, toi=None)
    n, tp, fp, fn, pr_sum, rc_sum = out.tolist()
    
    # At tau=0.5: pred becomes [[1,0], [0,1]]
    # p0: pred [1,0], gt [1,0] -> TP: 2.0 (IC weight), FP: 0, FN: 0
    # p1: pred [0,1], gt [0,1] -> TP: 3.0 (IC weight), FP: 0, FN: 0
    assert n == 2  # both proteins have predictions
    assert abs(tp - 5.0) < 1e-6  # 2.0 + 3.0
    assert fp == 0
    assert fn == 0


def test_confusion_for_tau_with_toi_filtering():
    """Test _confusion_for_tau with terms of interest (TOI) filtering."""
    mc = MetricsCalculator()
    # Simple case: 2 proteins, 2 terms (already filtered to TOI)
    gt = np.array([[1, 0],
                   [0, 1]], dtype=bool)
    pred = np.array([[0.8, 0.3],
                     [0.2, 0.9]], dtype=float)
    num_gt = gt.sum(axis=1)  # [1, 1]
    toi = [0, 1]  # Consider both terms (this is for illustration)
    
    out = mc._confusion_for_tau(0.5, gt, pred, num_gt, ic_arr=None, toi=toi)
    n, tp, fp, fn, pr_sum, rc_sum = out.tolist()
    
    # At tau=0.5: pred becomes [[1,0], [0,1]]
    # p0: pred [1,0], gt [1,0] -> TP: 1, FP: 0, FN: 0
    # p1: pred [0,1], gt [0,1] -> TP: 1, FP: 0, FN: 0
    assert n == 2  # both proteins have predictions
    assert tp == 2
    assert fp == 0
    assert fn == 0


def test_confusion_for_tau_edge_cases():
    """Test _confusion_for_tau edge cases."""
    mc = MetricsCalculator()
    
    # Case 1: All predictions below threshold
    gt = np.array([[1, 1]], dtype=bool)
    pred = np.array([[0.1, 0.2]], dtype=float)
    num_gt = gt.sum(axis=1)  # [2]
    
    out = mc._confusion_for_tau(0.5, gt, pred, num_gt, ic_arr=None, toi=None)
    n, tp, fp, fn, pr_sum, rc_sum = out.tolist()
    
    assert n == 0  # no predictions above threshold
    assert tp == 0
    assert fp == 0
    assert fn == 2  # All ground truth terms become false negatives since no predictions made
    assert pr_sum == 0
    assert rc_sum == 0
    
    # Case 2: Perfect predictions
    gt = np.array([[1, 0]], dtype=bool)
    pred = np.array([[0.9, 0.1]], dtype=float)
    num_gt = gt.sum(axis=1)  # [1]
    
    out = mc._confusion_for_tau(0.5, gt, pred, num_gt, ic_arr=None, toi=None)
    n, tp, fp, fn, pr_sum, rc_sum = out.tolist()
    
    assert n == 1
    assert tp == 1
    assert fp == 0
    assert fn == 0  # Perfect prediction, no false negatives
    assert abs(pr_sum - 1.0) < 1e-6  # TP/predicted = 1/1
    assert abs(rc_sum - 1.0) < 1e-6  # TP/gt_count = 1/1


def test_normalize_edge_cases():
    """Test _normalize method edge cases."""
    mc = MetricsCalculator(tau_step=0.5)
    
    # tau_step=0.5 means tau_arr will be [0.5] (single element)
    # So we need single-row DataFrames to match
    
    # Case 1: Zero coverage
    data = {
        "n": [0], 
        "tp": [0], 
        "fp": [0], 
        "fn": [0], 
        "pr": [0],  # Changed from pr_sum to pr
        "rc": [0]   # Changed from rc_sum to rc
    }
    df = pd.DataFrame(data)
    ne = np.array([10])  # Single element to match single tau
    
    result = mc._normalize(df.copy(), namespace="MFO", ne=ne)
    
    # Should have zero coverage
    assert result.iloc[0]["cov"] == 0
    assert result.iloc[0]["pr_micro"] == 0
    assert result.iloc[0]["rc_micro"] == 0
    assert result.iloc[0]["f_micro"] == 0
    
    # Case 2: Non-zero case
    data_normal = {
        "n": [1], 
        "tp": [2], 
        "fp": [1], 
        "fn": [0], 
        "pr": [1.5], 
        "rc": [1.0]
    }
    df_normal = pd.DataFrame(data_normal)
    ne_normal = np.array([10])
    
    result_normal = mc._normalize(df_normal.copy(), namespace="BPO", ne=ne_normal)
    
    # Should have normal values
    assert result_normal.iloc[0]["cov"] == 0.1  # n/ne = 1/10
    
    # Case 3: Division by zero protection
    data_div_zero = {
        "n": [1], 
        "tp": [0], 
        "fp": [0], 
        "fn": [2], 
        "pr": [0], 
        "rc": [0]
    }
    df_div_zero = pd.DataFrame(data_div_zero)
    ne_div_zero = np.array([10])
    
    result_div_zero = mc._normalize(df_div_zero.copy(), namespace="BPO", ne=ne_div_zero)
    
    # Should handle division by zero gracefully
    assert result_div_zero.iloc[0]["pr_micro"] == 0
    assert result_div_zero.iloc[0]["rc_micro"] == 0
    assert result_div_zero.iloc[0]["f_micro"] == 0


def test_solidify_prediction_edge_cases():
    """Test _solidify_prediction with edge cases."""
    mc = MetricsCalculator()
    
    # Case 1: Empty matrix
    empty_mat = np.array([]).reshape(0, 0)
    mask = mc._solidify_prediction(empty_mat, tau=0.5)
    assert mask.shape == (0, 0)
    assert mask.dtype == bool
    
    # Case 2: All values equal to threshold
    equal_mat = np.array([[0.5, 0.5, 0.5]])
    mask = mc._solidify_prediction(equal_mat, tau=0.5)
    assert mask.tolist() == [[True, True, True]]  # >= threshold
    
    # Case 3: Very small differences around threshold
    close_mat = np.array([[0.4999, 0.5000, 0.5001]])
    mask = mc._solidify_prediction(close_mat, tau=0.5)
    assert mask.tolist() == [[False, True, True]]


def test_compute_f_and_s_edge_cases():
    """Test _compute_f and _compute_s with edge cases."""
    mc = MetricsCalculator()
    
    # Case 1: Zero precision and recall
    pr = np.array([0.0, 0.0, 0.0])
    rc = np.array([0.0, 0.0, 0.0])
    f = mc._compute_f(pr, rc)
    assert np.all(f == 0.0)
    
    # Case 2: One is zero, other is not
    pr = np.array([1.0, 0.0])
    rc = np.array([0.0, 1.0])
    f = mc._compute_f(pr, rc)
    assert np.all(f == 0.0)
    
    # Case 3: S metric with zeros
    ru = np.array([0.0, 0.0])
    mi = np.array([0.0, 1.0])
    s = mc._compute_s(ru, mi)
    expected = np.sqrt(np.array([0.0, 1.0]))
    np.testing.assert_allclose(s, expected)


def test_best_scores_edge_cases():
    """Test _best_scores with edge cases."""
    mc = MetricsCalculator()
    
    # Case 1: Empty dataframe
    empty_df = pd.DataFrame(columns=["ns", "tau", "f", "s", "cov"])
    best_empty = mc._best_scores(empty_df)
    assert best_empty == {}
    
    # Case 2: Single namespace, single row
    single_data = {
        "ns": ["MFO"],
        "tau": [0.5],
        "f": [0.8],
        "s": [0.3],
        "cov": [1.0],
    }
    single_df = pd.DataFrame(single_data)
    best_single = mc._best_scores(single_df)
    
    assert best_single["MFO"]["f"]["best_score"] == 0.8
    assert best_single["MFO"]["f"]["best_tau"] == 0.5
    assert best_single["MFO"]["s"]["best_score"] == 0.3
    assert best_single["MFO"]["s"]["best_tau"] == 0.5
    
    # Case 3: NaN values
    nan_data = {
        "ns": ["MFO", "MFO"],
        "tau": [0.25, 0.5],
        "f": [np.nan, 0.8],
        "s": [0.3, np.nan],
        "cov": [1.0, 1.0],
    }
    nan_df = pd.DataFrame(nan_data)
    best_nan = mc._best_scores(nan_df)
    
    # Should handle NaN gracefully (pandas max/min ignore NaN by default)
    assert best_nan["MFO"]["f"]["best_score"] == 0.8
    assert best_nan["MFO"]["s"]["best_score"] == 0.3

@pytest.mark.skip(reason="Basic evaluate method test is currently skipped.")
def test_evaluate_method_basic():
    """Test the main evaluate method with mocked inputs."""
    mc = MetricsCalculator(tau_step=0.5)
    
    # Create mock predictions and ground truth
    mock_pred = Mock(spec=Prediction)
    mock_pred.matrix = np.array([[0.8, 0.3], [0.2, 0.9]])
    mock_pred.propagated_matrix = mock_pred.matrix.copy()
    mock_pred.idx_topo = {"GO:1": 0, "GO:2": 1}
    mock_pred.namespace = "MFO"
    
    mock_gt = Mock(spec=GroundTruth) 
    mock_gt.matrix = np.array([[1, 0], [0, 1]], dtype=bool)
    mock_gt.propagated_matrix = mock_gt.matrix.copy()
    mock_gt.idx_topo = {"GO:1": 0, "GO:2": 1}
    mock_gt.namespace = "MFO"
    
    predictions = {"MFO": mock_pred}
    ground_truth = {"MFO": mock_gt}
    
    # Create mock ontology
    mock_ontology = Mock()
    mock_ont_ns = Mock()
    mock_ont_ns.ids = ["GO:1", "GO:2"]
    mock_ont_ns.ic = None  # No IC weighting
    mock_ont_ns.get_ic = Mock(return_value=1.0)
    mock_ontology.get_ontology = Mock(return_value=mock_ont_ns)
    
    # Execute
    result, _, _ = mc.evaluate(
        predictions=predictions,
        ground_truth=ground_truth,
        go_ontology=mock_ontology,
        filename="test_model",
        save_dir=None
    )
    
    # Verify result structure
    assert isinstance(result, EvaluationResults)
    assert len(result.items) >= 1
    ns_eval = result.items[0]
    assert isinstance(ns_eval, NamespaceEvaluation)
    assert ns_eval.filename == "test_model"
    assert ns_eval.ns == "MFO"
    assert len(ns_eval.curves) > 0  # Should have threshold metrics
    assert len(ns_eval.best_scores) > 0  # Should have best scores

@pytest.mark.skip(reason="Weighted metrics test is currently skipped.")
def test_evaluate_method_with_weighted_metrics():
    """Test evaluate method when IC weighting is available."""
    mc = MetricsCalculator(tau_step=0.5)
    
    # Create mock data similar to basic test
    mock_pred = Mock(spec=Prediction)
    mock_pred.matrix = np.array([[0.8, 0.3]])
    mock_pred.propagated_matrix = mock_pred.matrix.copy()
    mock_pred.idx_topo = {"GO:1": 0, "GO:2": 1}
    
    mock_gt = Mock(spec=GroundTruth)
    mock_gt.matrix = np.array([[1, 0]], dtype=bool)
    mock_gt.propagated_matrix = mock_gt.matrix.copy()
    mock_gt.idx_topo = {"GO:1": 0, "GO:2": 1}
    
    predictions = {"BPO": mock_pred}
    ground_truth = {"BPO": mock_gt}
    
    # Mock ontology with IC values
    mock_ontology = Mock()
    mock_ont_ns = Mock()
    mock_ont_ns.ids = ["GO:1", "GO:2"]
    mock_ont_ns.ia = np.array([2.0, 1.5])  # Has IC values
    mock_ont_ns.get_ic = Mock(side_effect=lambda x: 2.0 if x == "GO:1" else 1.5)
    mock_ontology.get_ontology = Mock(return_value=mock_ont_ns)
    
    # Execute
    result, _, _ = mc.evaluate(
        predictions=predictions,
        ground_truth=ground_truth,
        go_ontology=mock_ontology,
        filename="weighted_test",
        save_dir=None
    )
    
    # Should still return valid results
    assert isinstance(result, EvaluationResults)
    assert len(result.items) >= 1

@pytest.mark.skip(reason="Multiple namespaces test is currently skipped.")
def test_evaluate_method_multiple_namespaces():
    """Test evaluate method with multiple GO namespaces."""
    mc = MetricsCalculator(tau_step=0.5)
    
    # Create predictions and ground truth for multiple namespaces
    namespaces = ["MFO", "BPO"]
    predictions = {}
    ground_truth = {}
    
    for ns in namespaces:
        mock_pred = Mock(spec=Prediction)
        mock_pred.matrix = np.array([[0.7, 0.4]])
        mock_pred.propagated_matrix = mock_pred.matrix.copy()
        mock_pred.idx_topo = {"GO:1": 0, "GO:2": 1}
        predictions[ns] = mock_pred
        
        mock_gt = Mock(spec=GroundTruth)
        mock_gt.matrix = np.array([[1, 0]], dtype=bool)
        mock_gt.propagated_matrix = mock_gt.matrix.copy()
        mock_gt.idx_topo = {"GO:1": 0, "GO:2": 1}
        ground_truth[ns] = mock_gt
    
    # Mock ontology
    mock_ontology = Mock()
    mock_ont_ns = Mock()
    mock_ont_ns.ids = ["GO:1", "GO:2"]
    mock_ont_ns.ic = None
    mock_ont_ns.get_ic = Mock(return_value=1.0)
    mock_ontology.get_ontology = Mock(return_value=mock_ont_ns)
    
    # Execute
    result, _, _ = mc.evaluate(
        predictions=predictions,
        ground_truth=ground_truth,
        go_ontology=mock_ontology,
        filename="multi_ns_test",
        save_dir=None
    )
    
    # Should have results for both namespaces
    assert isinstance(result, EvaluationResults)
    assert len(result.items) == 2
    ns_names = [item.ns for item in result.items]
    assert "MFO" in ns_names
    assert "BPO" in ns_names

@pytest.mark.skip(reason="Evaluate with save dir test is currently skipped.")
def test_evaluate_method_with_save_dir(tmp_path):
    """Test evaluate method with save directory."""
    mc = MetricsCalculator(tau_step=0.5)
    
    # Create minimal mock data
    mock_pred = Mock(spec=Prediction)
    mock_pred.matrix = np.array([[0.8]])
    mock_pred.propagated_matrix = mock_pred.matrix.copy()
    mock_pred.idx_topo = {"GO:1": 0}
    
    mock_gt = Mock(spec=GroundTruth)
    mock_gt.matrix = np.array([[1]], dtype=bool)
    mock_gt.propagated_matrix = mock_gt.matrix.copy()
    mock_gt.idx_topo = {"GO:1": 0}
    
    predictions = {"MFO": mock_pred}
    ground_truth = {"MFO": mock_gt}
    
    # Mock ontology
    mock_ontology = Mock()
    mock_ont_ns = Mock()
    mock_ont_ns.ids = ["GO:1"]
    mock_ont_ns.ic = None
    mock_ont_ns.get_ic = Mock(return_value=1.0)
    mock_ontology.get_ontology = Mock(return_value=mock_ont_ns)
    
    # Execute with save directory
    save_dir = tmp_path / "results"
    result, _, _ = mc.evaluate(
        predictions=predictions,
        ground_truth=ground_truth,
        go_ontology=mock_ontology,
        filename="save_test",
        save_dir=save_dir
    )
    
    # Check that file was saved
    assert (save_dir / "metrics_full.csv").exists()
    saved_df = pd.read_csv(save_dir / "metrics_full.csv")
    assert len(saved_df) > 0
    assert isinstance(result, EvaluationResults)


# AUPR and AUC tests
def test_compute_aupr_perfect_classifier():
    """Test AUPR for perfect classifier (precision=1, recall increases from 0 to 1)."""
    recall = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    precision = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
    
    aupr = MetricsCalculator._compute_aupr(precision, recall)
    
    assert aupr == pytest.approx(1.0, abs=1e-6)


def test_compute_aupr_random_classifier():
    """Test AUPR for random classifier (constant precision)."""
    recall = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    precision = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
    
    aupr = MetricsCalculator._compute_aupr(precision, recall)
    
    assert aupr == pytest.approx(0.5, abs=1e-6)


def test_compute_aupr_typical_curve():
    """Test AUPR for typical PR curve (precision decreases as recall increases)."""
    recall = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    precision = np.array([1.0, 0.9, 0.75, 0.6, 0.4, 0.2])
    
    aupr = MetricsCalculator._compute_aupr(precision, recall)
    
    assert 0.5 < aupr < 0.8


def test_compute_aupr_unsorted_inputs():
    """Test AUPR handles unsorted recall values correctly."""
    recall = np.array([0.5, 0.0, 1.0, 0.25, 0.75])
    precision = np.array([0.8, 1.0, 0.4, 0.9, 0.6])
    
    aupr = MetricsCalculator._compute_aupr(precision, recall)
    
    assert 0.0 < aupr < 1.0


def test_compute_aupr_empty_arrays():
    """Test AUPR with empty arrays."""
    recall = np.array([])
    precision = np.array([])
    
    aupr = MetricsCalculator._compute_aupr(precision, recall)
    
    assert aupr == 0.0


def test_compute_aupr_two_points():
    """Test AUPR with two points."""
    recall = np.array([0.0, 1.0])
    precision = np.array([1.0, 0.5])
    
    aupr = MetricsCalculator._compute_aupr(precision, recall)
    
    # Area = (1.0 - 0.0) * (1.0 + 0.5) / 2 = 0.75
    assert aupr == pytest.approx(0.75, abs=1e-6)


# GO-term macro AUPR (exact per-term average precision)
def _reference_average_precision(labels, scores):
    """Per-term AP by looping over the distinct score thresholds, highest first."""
    ap, prev_recall = 0.0, 0.0
    for tau in np.unique(scores)[::-1]:
        predicted = scores >= tau
        tp = np.sum(predicted & labels)
        recall = tp / labels.sum()
        ap += (recall - prev_recall) * tp / predicted.sum()
        prev_recall = recall
    return ap


def test_term_macro_aupr_single_positive_is_inverse_rank():
    gt = np.array([[0], [0], [0], [0], [1]], dtype=bool)
    pred = np.array([[0.9], [0.8], [0.7], [0.6], [0.5]])

    assert MetricsCalculator._compute_term_macro_aupr(gt, pred) == pytest.approx(0.2)


def test_term_macro_aupr_tied_scores_form_one_threshold():
    gt = np.array([[1], [0], [1]], dtype=bool)
    pred = np.array([[0.5], [0.5], [0.1]])

    # Tied block of rows 0-1: recall 0.5 at precision 0.5; then recall 1 at precision 2/3.
    expected = 0.5 * 0.5 + 0.5 * 2 / 3
    assert MetricsCalculator._compute_term_macro_aupr(gt, pred) == pytest.approx(expected)


def test_term_macro_aupr_counts_scores_below_grid():
    gt = np.array([[1], [0], [0]], dtype=bool)
    pred = np.array([[1e-5], [1e-6], [1e-7]])
    tau_arr = np.arange(0.001, 1, 0.001)

    assert MetricsCalculator._compute_term_macro_aupr(gt, pred) == pytest.approx(1.0)
    # The previous grid version never sees these scores.
    assert MetricsCalculator._compute_term_macro_aupr_grid(gt, pred, tau_arr) == 0.0


def test_term_macro_aupr_invariant_to_order_preserving_rescaling():
    rng = np.random.default_rng(0)
    gt = rng.random((50, 6)) < 0.2
    gt[0] = True
    pred = rng.random((50, 6))
    rescaled = pred**4 * np.array([1e-4, 1e-2, 1.0, 1.0, 1e-3, 0.5])

    assert MetricsCalculator._compute_term_macro_aupr(gt, rescaled) == pytest.approx(
        MetricsCalculator._compute_term_macro_aupr(gt, pred)
    )


def test_term_macro_aupr_matches_reference_and_skips_terms_without_positives():
    rng = np.random.default_rng(1)
    gt = rng.random((40, 7)) < 0.15
    gt[0] = True
    gt[:, 3] = False
    pred = np.round(rng.random((40, 7)), 1)  # many ties
    expected = np.mean([_reference_average_precision(gt[:, t], pred[:, t]) for t in range(7) if t != 3])

    for chunk_size in (1, 3, 1024):
        assert MetricsCalculator._compute_term_macro_aupr(gt, pred, chunk_size=chunk_size) == pytest.approx(expected)


def test_term_macro_aupr_matches_sklearn_average_precision():
    metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(2)
    gt = rng.random((60, 5)) < 0.3
    gt[0] = True
    pred = np.round(rng.random((60, 5)), 2)
    expected = np.mean([metrics.average_precision_score(gt[:, t], pred[:, t]) for t in range(5)])

    assert MetricsCalculator._compute_term_macro_aupr(gt, pred) == pytest.approx(expected)


def test_term_macro_aupr_without_positives_or_rows_is_zero():
    assert MetricsCalculator._compute_term_macro_aupr(np.zeros((3, 2), dtype=bool), np.ones((3, 2))) == 0.0
    assert MetricsCalculator._compute_term_macro_aupr(np.zeros((0, 2), dtype=bool), np.zeros((0, 2))) == 0.0


def test_compute_auc_perfect_classifier():
    """Test AUC for perfect classifier (TPR=1 at FPR=0)."""
    fpr = np.array([0.0, 0.0, 0.1, 0.2, 1.0])
    tpr = np.array([0.0, 1.0, 1.0, 1.0, 1.0])
    
    auc = MetricsCalculator._compute_auc(fpr, tpr)
    
    assert auc > 0.95


def test_compute_auc_random_classifier():
    """Test AUC for random classifier (diagonal line)."""
    fpr = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    tpr = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    
    auc = MetricsCalculator._compute_auc(fpr, tpr)
    
    assert auc == pytest.approx(0.5, abs=1e-6)


def test_compute_auc_good_classifier():
    """Test AUC for good classifier (above diagonal)."""
    fpr = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 1.0])
    tpr = np.array([0.0, 0.5, 0.7, 0.85, 0.95, 1.0])
    
    auc = MetricsCalculator._compute_auc(fpr, tpr)
    
    assert auc > 0.7


def test_compute_auc_unsorted_inputs():
    """Test AUC handles unsorted FPR values correctly."""
    fpr = np.array([0.5, 0.0, 1.0, 0.25, 0.75])
    tpr = np.array([0.6, 0.0, 1.0, 0.3, 0.8])
    
    auc = MetricsCalculator._compute_auc(fpr, tpr)
    
    assert 0.0 < auc < 1.0


def test_compute_auc_empty_arrays():
    """Test AUC with empty arrays."""
    fpr = np.array([])
    tpr = np.array([])
    
    auc = MetricsCalculator._compute_auc(fpr, tpr)
    
    assert auc == 0.0


def test_compute_auc_two_points():
    """Test AUC with two points forming diagonal."""
    fpr = np.array([0.0, 1.0])
    tpr = np.array([0.0, 1.0])
    
    auc = MetricsCalculator._compute_auc(fpr, tpr)
    
    assert auc == pytest.approx(0.5, abs=1e-6)
def test_compute_rank_auc_flattens_pairwise_scores():
    """Rank AUROC uses all protein-term pairs, independent of tau grid."""
    gt = np.array([[1, 0], [0, 1]], dtype=bool)
    pred_perfect = np.array([[0.9, 0.2], [0.1, 0.8]])
    pred_reversed = np.array([[0.1, 0.8], [0.9, 0.2]])
    pred_tied = np.full((2, 2), 0.5)

    assert MetricsCalculator._compute_rank_auc(gt, pred_perfect) == pytest.approx(1.0)
    assert MetricsCalculator._compute_rank_auc(gt, pred_reversed) == pytest.approx(0.0)
    assert MetricsCalculator._compute_rank_auc(gt, pred_tied) == pytest.approx(0.5)


def test_normalize_computes_roc_rates_from_raw_counts():
    """ROC rates should use raw confusion counts, not CAFA-normalized fp/fn."""
    mc = MetricsCalculator(tau_step=0.5)
    metrics = pd.DataFrame(
        {
            "n": [2.0],
            "tp": [2.0],
            "fp": [2.0],
            "fn": [1.0],
            "pr": [1.0],
            "rc": [1.0],
        }
    )

    normalized = mc._normalize(
        metrics,
        namespace="MFO",
        ne=np.array([2.0]),
        n_proteins=2,
        n_terms=4,
    )

    assert normalized["tpr"].iloc[0] == pytest.approx(2.0 / 3.0)
    assert normalized["fpr"].iloc[0] == pytest.approx(2.0 / 5.0)

def test_aupr_vs_auc_comparison():
    """Test that AUPR and AUC can be computed and compared."""
    recall = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    precision = np.array([1.0, 0.9, 0.8, 0.7, 0.6, 0.5])
    
    tpr = recall
    fpr = np.array([0.0, 0.05, 0.1, 0.2, 0.4, 1.0])
    
    aupr = MetricsCalculator._compute_aupr(precision, recall)
    auc = MetricsCalculator._compute_auc(fpr, tpr)
    
    assert 0.0 <= aupr <= 1.0
    assert 0.0 <= auc <= 1.0
    assert aupr > 0.5
    assert auc > 0.5


def test_aupr_integration_in_evaluate():
    """Test that AUPR is computed and populated in evaluation results."""
    mc = MetricsCalculator(tau_step=0.2)  # Larger steps for faster test
    
    # Create mock data with multiple thresholds
    mock_pred = Mock(spec=Prediction)
    mock_pred.matrix = np.array([[0.9, 0.7], [0.6, 0.4]])
    mock_pred.propagated_matrix = mock_pred.matrix.copy()
    mock_pred.idx_topo = {"GO:1": 0, "GO:2": 1}
    
    mock_gt = Mock(spec=GroundTruth)
    mock_gt.matrix = np.array([[1, 0], [1, 1]], dtype=bool)
    mock_gt.propagated_matrix = mock_gt.matrix.copy()
    mock_gt.idx_topo = {"GO:1": 0, "GO:2": 1}
    
    predictions = {"MFO": mock_pred}
    ground_truth = {"MFO": mock_gt}
    
    # Mock ontology
    mock_ontology = Mock()
    mock_ont_ns = Mock()
    mock_ont_ns.ids = ["GO:1", "GO:2"]
    mock_ont_ns.ic_arr = None
    mock_ont_ns.get_ic = Mock(return_value=1.0)
    mock_ontology.get_ontology = Mock(return_value=mock_ont_ns)
    
    # Execute
    result, metrics_full_df, df_terms = mc.evaluate(
        predictions=predictions,
        ground_truth=ground_truth,
        go_ontology=mock_ontology,
        filename="aupr_test",
        save_dir=None,
        compute_term_metrics=False,
    )
    
    # Verify AUPR is computed
    assert isinstance(result, EvaluationResults)
    assert isinstance(metrics_full_df, pd.DataFrame)
    assert len(result.items) == 1
    ns_eval = result.items[0]
    
    # Check that AUPR was computed
    assert ns_eval.aupr is not None, "AUPR should be computed"
    assert isinstance(ns_eval.aupr, float), "AUPR should be a float"
    assert 0.0 <= ns_eval.aupr <= 1.0, f"AUPR should be between 0 and 1, got {ns_eval.aupr}"
    assert ns_eval.auc_roc == pytest.approx(
        MetricsCalculator._compute_rank_auc(mock_gt.propagated_matrix, mock_pred.propagated_matrix)
    )

    # Check GO-term macro AUPR is computed and attached to best metrics
    assert ns_eval.aupr_term_macro is not None, "GO-term macro AUPR should be computed"
    assert isinstance(ns_eval.aupr_term_macro, float), "GO-term macro AUPR should be a float"
    assert 0.0 <= ns_eval.aupr_term_macro <= 1.0
    # GO:1: both proteins positive -> AP 1. GO:2: the only positive is ranked 2nd -> AP 1/2.
    assert ns_eval.aupr_term_macro == pytest.approx(0.75)
    assert ns_eval.best_scores["aupr_term_macro"] == ns_eval.aupr_term_macro
    assert np.isnan(ns_eval.best_taus["aupr_term_macro"])
    assert "aupr_term_macro" in metrics_full_df.columns

    assert df_terms is None


# --- Proteins without ground truth among the evaluated terms (CAFA-evaluator-PK proteins_has_gt) ---

PROTEIN_CENTRIC = ["n", "tp", "fp", "fn", "pr", "rc", "cov", "f", "s", "mi", "ru", "pr_micro", "rc_micro", "f_micro"]


def _objects(uids, gt_rows, pred_rows, terms):
    ids = {uid: i for i, uid in enumerate(uids)}
    idx_topo = {t: i for i, t in enumerate(terms)}
    gt = GroundTruth(ids=dict(ids), matrix=np.array(gt_rows, dtype=bool), namespace="MFO", idx_topo=idx_topo)
    gt.propagated_matrix = gt.matrix.copy()
    pred = Prediction(ids=dict(ids), matrix=np.array(pred_rows, dtype=float), namespace="MFO", idx_topo=idx_topo)
    pred.propagated_matrix = pred.matrix.copy()
    return pred, gt


def _curves(pred, gt, ontology):
    go = Mock()
    go.get_ontology = Mock(return_value=ontology)
    _, df, _ = MetricsCalculator(tau_step=0.1, n_cpu=1).evaluate(
        predictions={"MFO": pred}, ground_truth={"MFO": gt}, go_ontology=go, filename="f",
        compute_term_metrics=False)
    return df.sort_values("tau").reset_index(drop=True)


def test_evaluate_leaves_out_proteins_without_ground_truth():
    """A protein whose ground-truth row is empty (e.g. all its terms excluded) does not count in the protein-centric
    metrics: same curves as evaluating without it. Before, it stayed in the recall/coverage denominators."""
    terms = ["GO:1", "GO:2", "GO:3"]
    gt_rows = [[1, 0, 1], [0, 1, 0], [0, 0, 0]]
    pred_rows = [[0.9, 0.2, 0.6], [0.3, 0.8, 0.1], [0.7, 0.5, 0.4]]
    ont = FakeOntology(terms)

    with_empty = _curves(*_objects(["A", "B", "C"], gt_rows, pred_rows, terms), ont)
    without = _curves(*_objects(["A", "B"], gt_rows[:2], pred_rows[:2], terms), ont)

    pd.testing.assert_frame_equal(with_empty[PROTEIN_CENTRIC], without[PROTEIN_CENTRIC], check_dtype=False)
    assert with_empty["cov"].max() == pytest.approx(1.0)


def test_evaluate_rows_matched_by_protein_id():
    """Prediction rows ordered differently from the ground truth are matched by protein id when subsetting."""
    terms = ["GO:1", "GO:2"]
    ont = FakeOntology(terms)
    pred, gt = _objects(["A", "B", "C"], [[1, 0], [0, 0], [0, 1]], [[0.9, 0.1], [0.8, 0.8], [0.2, 0.7]], terms)
    reordered = _objects(["C", "B", "A"], [[0, 1], [0, 0], [1, 0]], [[0.2, 0.7], [0.8, 0.8], [0.9, 0.1]], terms)[0]
    pd.testing.assert_frame_equal(_curves(pred, gt, ont)[PROTEIN_CENTRIC],
                                  _curves(reordered, gt, ont)[PROTEIN_CENTRIC], check_dtype=False)


def test_weighted_metrics_leave_out_proteins_with_only_zero_ia_terms():
    """Weighted metrics average over proteins with a positive-IA ground-truth term (CAFA-evaluator-PK toi_ia);
    a protein annotated only with IA = 0 terms stays in the unweighted metrics."""
    terms = ["GO:1", "GO:2", "GO:3"]
    ont = FakeOntology(terms, ic_values=[0.0, 1.5, 2.0])
    gt_rows = [[1, 1, 0], [1, 0, 0], [0, 0, 1]]           # B: only the IA = 0 term
    pred_rows = [[0.9, 0.6, 0.2], [0.8, 0.7, 0.3], [0.1, 0.2, 0.9]]
    full = _curves(*_objects(["A", "B", "C"], gt_rows, pred_rows, terms), ont)
    no_b = _curves(*_objects(["A", "C"], [gt_rows[0], gt_rows[2]], [pred_rows[0], pred_rows[2]], terms), ont)

    weighted = [f"{c}_w" for c in PROTEIN_CENTRIC if f"{c}_w" in full.columns]
    assert weighted
    pd.testing.assert_frame_equal(full[weighted], no_b[weighted], check_dtype=False)
    assert (full["n"] != no_b["n"]).any()  # unweighted metrics still count B


def test_unweighted_metrics_use_the_ontology_terms_of_interest():
    """Terms outside ontology.toi (the roots when orphans are not allowed) are not scored in the unweighted metrics,
    and a protein annotated only with such a term leaves them; before, the roots were always-true positives."""
    terms = ["GO:root", "GO:1", "GO:2"]
    ont = FakeOntology(terms)
    ont.toi = np.array([1, 2])                            # allow_orphans=False: no root
    gt_rows = [[1, 1, 0], [1, 0, 1], [1, 0, 0]]            # C: root only
    pred_rows = [[0.9, 0.8, 0.3], [0.9, 0.2, 0.6], [0.7, 0.4, 0.1]]
    with_root = _curves(*_objects(["A", "B", "C"], gt_rows, pred_rows, terms), ont)

    no_root_terms = ["GO:1", "GO:2"]
    expected = _curves(*_objects(["A", "B"], [r[1:] for r in gt_rows[:2]], [r[1:] for r in pred_rows[:2]],
                                 no_root_terms), FakeOntology(no_root_terms))
    pd.testing.assert_frame_equal(with_root[PROTEIN_CENTRIC], expected[PROTEIN_CENTRIC], check_dtype=False)
