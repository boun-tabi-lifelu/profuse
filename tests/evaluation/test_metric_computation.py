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
@pytest.fixture(scope="session")
def go_obo_path():
    p = "data/benchmarks/cafa5/Train/go-basic.obo"
    return Path(p)

@pytest.fixture(scope="session")
def go_ia_path():
    p = os.environ.get("GO_IA")
    return Path(p) if p and Path(p).exists() else None


@pytest.fixture
def sample_cafa5(tmp_path):
    """
    Create CAFA5-like samples in a temp folder:
      ground_truth.tsv: id \t go_id \t aspect
      preds/*.tsv:      id \t go_id \t prob
    """
    base = tmp_path / "data" / "benchmarks" / "cafa5" / "Train"
    pred_dir = base / "preds"
    pred_dir.mkdir(parents=True, exist_ok=True)

    # Small, stable GO sets; present in standard go-basic.obo
    BP =  ["GO:0009987", "GO:0006810", "GO:0006355", "GO:0006950"]
    MF =  ["GO:0005515", "GO:0003824", "GO:0016787", "GO:0000166"]
    CC =  ["GO:0005737", "GO:0005634", "GO:0005886", "GO:0005783"]

    proteins = [f"P{i:05d}" for i in range(1, 4)]

    # Ground truth (3 cols)
    gt_path = base / "ground_truth.tsv"
    rng = random.Random(42)
    with gt_path.open("w", encoding="utf-8") as f:
        for pid in proteins:
            for aspect, terms in (("BPO", BP), ("MFO", MF), ("CCO", CC)):
                #aspect = "BPO"
                #terms = BP
                k = rng.choice([1, 2])
                for go_id in rng.sample(terms, k):
                    f.write(f"{pid}\t{go_id}\t{aspect}\n")
                    # print(f"{pid}\t{go_id}\t{aspect}")
    # Predictions (3 files, 3 cols)
    rng = random.Random(123)
    pred_files = []
    for m in range(1, 2): # 4 
        pf = pred_dir / f"model_{m}.tsv"
        pred_files.append(pf)
        with pf.open("w", encoding="utf-8") as f:
            for pid in proteins:
                for aspect_terms in (BP, MF, CC):
                    # aspect_terms = BP
                    for go_id in rng.sample(aspect_terms, rng.randint(2, 4)):
                        prob = rng.uniform(0.2, 0.99)
                        f.write(f"{pid}\t{go_id}\t{prob:.4f}\n")
                        # print(f"{pid}\t{go_id}\t{prob:.4f}")

    return {
        "base": base,
        "gt_file": gt_path,
        "pred_dir": pred_dir,
        "pred_glob": str(pred_dir / "*.tsv"),
        "pred_files": pred_files,
    }
def _round_df(df, decimals=6):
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
   
    results_mc = MetricsCalculator(tau_step=th_step, n_cpu=10).evaluate(evalr.predictions[sample_cafa5["pred_files"][0]], evalr.ground_truth, evalr.go, filename=sample_cafa5["pred_files"][0].name)
    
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
    results_evalr = evalr.metrics_calculator.evaluate(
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
   
    results_mc = MetricsCalculator(tau_step=th_step).evaluate(evalr.predictions[sample_cafa5["pred_files"][0]], evalr.ground_truth, evalr.go, filename=sample_cafa5["pred_files"][0].name)
 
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
    results_evalr = evalr.metrics_calculator.evaluate(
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
