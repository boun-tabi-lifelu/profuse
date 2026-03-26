import pandas as pd
from pathlib import Path
import os
import pytest

from profuse.evaluation.evaluator import Evaluator
from profuse.evaluation.metrics_calculator import MetricsCalculator
import os
import pandas as pd

from cafaeval.evaluation import cafa_eval

import logging
logging.getLogger(__name__).addHandler(logging.NullHandler())

import random 

# --- Shared GO term lists (small, stable, present in go-basic.obo) ---

BP_TERMS = ["GO:0009987", "GO:0006810", "GO:0006355", "GO:0006950"]
MF_TERMS = ["GO:0005515", "GO:0003824", "GO:0016787", "GO:0000166"]
CC_TERMS = ["GO:0005737", "GO:0005634", "GO:0005886", "GO:0005783"]


# --- Minimal GO files (obo + IA) built in a temp dir ---


@pytest.fixture(scope="session")
def go_files(tmp_path_factory):
    """
    Create minimal GO files in a session-scoped temporary directory:

      - go-basic.obo with:
          * one "root" term per aspect (BP/MF/CC)
          * each test GO term as a direct child of its aspect root
      - go.ia with a dummy information content value per term

    Returns a dict with keys: 'obo', 'ia'.
    """
    base = tmp_path_factory.mktemp("go_test")
    obo_path = base / "go-basic.obo"
    ia_path = base / "go.ia"

    # Minimal OBO content
    lines = ["format-version: 1.2", ""]

    # Aspect roots (fake IDs but consistent)
    roots = {
        "BPO": "GO:0008150",
        "MFO": "GO:0003674",
        "CCO": "GO:0005575",
    }
    namespaces = {
        "BPO": "biological_process",
        "MFO": "molecular_function",
        "CCO": "cellular_component",
    }

    # Root terms
    for aspect, go_id in roots.items():
        lines.extend(
            [
                "[Term]",
                f"id: {go_id}",
                f"name: root_{aspect}",
                f"namespace: {namespaces[aspect]}",
                "",
            ]
        )

    # Child terms for each aspect
    for go_id in BP_TERMS:
        lines.extend(
            [
                "[Term]",
                f"id: {go_id}",
                "name: test_bp_term",
                f"namespace: {namespaces['BPO']}",
                f"is_a: {roots['BPO']} ! biological_process",
                "",
            ]
        )

    for go_id in MF_TERMS:
        lines.extend(
            [
                "[Term]",
                f"id: {go_id}",
                "name: test_mf_term",
                f"namespace: {namespaces['MFO']}",
                f"is_a: {roots['MFO']} ! molecular_function",
                "",
            ]
        )

    for go_id in CC_TERMS:
        lines.extend(
            [
                "[Term]",
                f"id: {go_id}",
                "name: test_cc_term",
                f"namespace: {namespaces['CCO']}",
                f"is_a: {roots['CCO']} ! cellular_component",
                "",
            ]
        )

    obo_path.write_text("\n".join(lines), encoding="utf-8")

    # Minimal IA file: tab-separated "GO_ID\tIC"
    with ia_path.open("w", encoding="utf-8") as f:
        for go_id in BP_TERMS + MF_TERMS + CC_TERMS + list(roots.values()):
            f.write(f"{go_id}\t1.0\n")

    return {"obo": obo_path, "ia": ia_path}


@pytest.fixture(scope="session")
def go_obo_path(go_files) -> Path:
    """Path to the minimal go-basic.obo used in tests."""
    return go_files["obo"]


@pytest.fixture(scope="session")
def go_ia_path(go_files) -> Path:
    """Path to the minimal GO IA file used in tests."""
    return go_files["ia"]


# --- Minimal CAFA5-like data under tmp_path ---


@pytest.fixture
def sample_cafa5(tmp_path):
    """
    Create CAFA5-like samples in a temp folder:

      ground_truth.tsv:   id \t go_id \t aspect
      preds/*.tsv:        id \t go_id \t prob

    No hardcoded repo layout; everything lives under tmp_path.
    """
    base = tmp_path / "cafa5"
    pred_dir = base / "preds"
    pred_dir.mkdir(parents=True, exist_ok=True)

    proteins = [f"P{i:05d}" for i in range(1, 4)]

    # Ground truth (3 cols)
    gt_path = base / "ground_truth.tsv"
    rng = random.Random(42)

    with gt_path.open("w", encoding="utf-8") as f:
        for pid in proteins:
            for aspect, terms in (("BPO", BP_TERMS), ("MFO", MF_TERMS), ("CCO", CC_TERMS)):
                k = rng.choice([1, 2])
                for go_id in rng.sample(terms, k):
                    f.write(f"{pid}\t{go_id}\t{aspect}\n")

    # Predictions (one model file; can bump range for more)
    rng = random.Random(123)
    pred_files = []

    for m in range(1, 2):
        pf = pred_dir / f"model_{m}.tsv"
        pred_files.append(pf)
        with pf.open("w", encoding="utf-8") as f:
            for pid in proteins:
                for aspect_terms in (BP_TERMS, MF_TERMS, CC_TERMS):
                    for go_id in rng.sample(aspect_terms, rng.randint(2, 4)):
                        prob = rng.uniform(0.2, 0.99)
                        f.write(f"{pid}\t{go_id}\t{prob:.4f}\n")

    return {
        "base": base,
        "gt_file": gt_path,
        "pred_dir": pred_dir,
        "pred_glob": str(pred_dir / "*.tsv"),
        "pred_files": pred_files,
    }


def _round_df(df: pd.DataFrame, decimals: int = 6) -> pd.DataFrame:
    """Round floats for safe comparison."""
    return df.round(decimals).sort_values(["ns", "tau"]).reset_index(drop=True)

@pytest.mark.parametrize("th_step", [0.001])
def test_metrics_match_cafaeval(sample_cafa5: Path, th_step, go_obo_path):
    # Prepare test files (obo, ia, gt, preds) from small fixture data
    obo_file = go_obo_path
    gt_file = sample_cafa5["gt_file"]
    pred_file = sample_cafa5["pred_files"][0]
    # --- Run via Evaluator + MetricsCalculator ---
    evalr = Evaluator(
        ground_truth=gt_file,
        predictions=pred_file,
        obo_file=go_obo_path,
        th_step=th_step,
        propagate_mode="fill",
        norm="cafa",
        n_cpu=1,
        exclude_generic=False,
    )
   
    results_mc, _, _ = MetricsCalculator(tau_step=th_step, n_cpu=10).evaluate(
        evalr.predictions[sample_cafa5["pred_files"][0]],
        evalr.ground_truth,
        evalr.go,
        filename=sample_cafa5["pred_files"][0].name,
    )
    
    # Flatten curves into a DataFrame for comparison
    rows = []
    for ns_eval in results_mc.items:
        for curve in ns_eval.curves:
            d = vars(curve)
            d["ns"] = ns_eval.ns
            rows.append(d)
    df_mc = pd.DataFrame(rows)
    # df_mc.to_csv("tests/evaluation/mc.csv", index=False)


    # The Evaluator already calls MetricsCalculator internally,
    # but we can re-run directly
    results_evalr, _, _ = evalr.metrics_calculator.evaluate(
        evalr.predictions[sample_cafa5["pred_files"][0]],
        evalr.ground_truth,
        evalr.go,
        filename=sample_cafa5["pred_files"][0].name
    )
    rows = []
    for ns_eval in results_evalr.items:
        for curve in ns_eval.curves:
            d = vars(curve)
            d["ns"] = ns_eval.ns
            rows.append(d)
    df_evalr = pd.DataFrame(rows)
    # df_evalr.to_csv("tests/evaluation/evalr.csv", index=False)
    
    # --- Run via cafaeval ---
    df_cafa, _best = cafa_eval(
        obo_file=obo_file,
        pred_dir=pred_file.parent,
        gt_file=gt_file,
        norm="cafa",
        prop="fill",
        th_step=th_step,
        n_cpu=1,
    )

    # cafaeval df has filename, ns, tau index — reset to columns
    df_cafa = df_cafa.reset_index().rename(columns={"filename": "file"})
    # df_cafa.to_csv("tests/evaluation/cafaeval.csv", index=False)
  
    # Comparison: We only check overlapping metric columns

    common_cols = sorted(set(df_mc.columns) & set(df_cafa.columns))

    mc_common = _round_df(df_mc[common_cols].sort_values(["ns", "tau"]))
    cafa_common = _round_df(df_cafa[common_cols].sort_values(["ns", "tau"]))
    evalr_common = _round_df(df_evalr[common_cols].sort_values(["ns", "tau"])) 

    common_cols.remove('ns')
    pd.testing.assert_frame_equal(mc_common[common_cols], cafa_common[common_cols], check_dtype=False)
    pd.testing.assert_frame_equal(mc_common[common_cols], evalr_common[common_cols], check_dtype=False)


@pytest.mark.parametrize("th_step", [0.001])
def test_metrics_match_cafaeval_weighted(sample_cafa5: Path, th_step, go_obo_path, go_ia_path):
    obo_file = go_obo_path
    ia_file = go_ia_path
    gt_file = sample_cafa5["gt_file"]
    pred_file = sample_cafa5["pred_files"][0]
    # --- Run via Evaluator + MetricsCalculator ---
    evalr = Evaluator(
        ground_truth=gt_file,
        predictions=pred_file,
        obo_file=go_obo_path,
        ia_file=go_ia_path,
        th_step=th_step,
        propagate_mode="fill",
        norm="cafa",
        n_cpu=1,
        exclude_generic=False,
    )
   
    results_mc, _, _ = MetricsCalculator(tau_step=th_step).evaluate(
        evalr.predictions[sample_cafa5["pred_files"][0]],
        evalr.ground_truth,
        evalr.go,
        filename=sample_cafa5["pred_files"][0].name,
    )
 
    # Flatten curves into a DataFrame for comparison
    rows = []
    for ns_eval in results_mc.items:
        for curve in ns_eval.curves:
            d = vars(curve)
            d["ns"] = ns_eval.ns
            rows.append(d)
    df_mc = pd.DataFrame(rows)
    # df_mc.to_csv("tests/evaluation/mc_weighted.csv", index=False)


    # The Evaluator already calls MetricsCalculator internally,
    # but we can re-run directly:
    results_evalr, _, _ = evalr.metrics_calculator.evaluate(
        evalr.predictions[sample_cafa5["pred_files"][0]],
        evalr.ground_truth,
        evalr.go,
        filename=sample_cafa5["pred_files"][0].name
    )
    rows = []
    for ns_eval in results_evalr.items:
        for curve in ns_eval.curves:
            d = vars(curve)
            d["ns"] = ns_eval.ns
            rows.append(d)
    df_evalr = pd.DataFrame(rows)
    # df_evalr.to_csv("tests/evaluation/evalr_weighted.csv", index=False)
    
    # --- Run via cafaeval ---
    df_cafa, _best = cafa_eval(
        obo_file=obo_file,
        pred_dir=pred_file.parent,
        gt_file=gt_file,
        ia=ia_file,
        norm="cafa",
        prop="fill",
        th_step=th_step,
        n_cpu=1,
    )

    # cafaeval df has filename, ns, tau index — reset to columns
    df_cafa = df_cafa.reset_index().rename(columns={"filename": "file"})
    # df_cafa.to_csv("tests/evaluation/cafaeval_weighted.csv", index=False)
  
    # Comparison: We only check overlapping metric columns

    common_cols = sorted(set(df_mc.columns) & set(df_cafa.columns))

    mc_common = _round_df(df_mc[common_cols].sort_values(["ns", "tau"]))
    cafa_common = _round_df(df_cafa[common_cols].sort_values(["ns", "tau"]))
    evalr_common = _round_df(df_evalr[common_cols].sort_values(["ns", "tau"])) 

    common_cols.remove('ns')
    pd.testing.assert_frame_equal(mc_common[common_cols], cafa_common[common_cols], check_dtype=False)   
    pd.testing.assert_frame_equal(mc_common[common_cols], evalr_common[common_cols], check_dtype=False)
