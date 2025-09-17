import numpy as np
import pandas as pd

from profuse.evaluation.metrics_calculator import MetricsCalculator
from profuse.evaluation.schema import Prediction, GroundTruth


class FakeOntology:
    def __init__(self, ids, ic_values=None):
        self.ids = list(ids)
        # Presence of .ic controls weighted vs unweighted branch in MetricsCalculator
        self.ic = ic_values  # may be None or list/array
        self._ic_map = {tid: (ic_values[i] if ic_values is not None else 1.0) for i, tid in enumerate(self.ids)}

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


