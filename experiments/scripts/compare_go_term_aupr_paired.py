"""Paired per-term comparison of GO representations and objectives (AUPR per term, same terms).

Recomputes each term's AUPR exactly as MetricsCalculator._compute_term_macro_aupr does (propagated
matrices, the evaluator's threshold grid, trapezoid rule), checks that the means match the
evaluator's aupr_term_macro, and then compares models on the same terms within each bin of
training frequency, IA and depth. Intervals are 95% bootstrap intervals over terms. With one run
per model they cover term sampling only; with several runs (``--run``) the per-term differences
are averaged over runs first, and each comparison also reports how many runs agree in sign.

Examples:
    python experiments/scripts/compare_go_term_aupr_paired.py \
        --results-root results_go_trainfreq --out-dir results_go_trainfreq/tables

    python experiments/scripts/compare_go_term_aupr_paired.py --workers 6 \
        --run results_go_trainfreq,predictions_go, \
        --run results_go_seeds,predictions_go_seeds,_seed1 \
        --run results_go_seeds,predictions_go_seeds,_seed2 \
        --run results_go_seeds,predictions_go_seeds,_seed3 \
        --out-dir results_go_seeds/tables
"""
from __future__ import annotations

import argparse
import logging
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from profuse.evaluation.evaluator import Evaluator
from profuse.evaluation.metrics_calculator import MetricsCalculator

REPRESENTATIONS = {"anc2vec": "anc2vec", "precomputed": "Index", "sbert": "SBERT"}
OBJECTIVES = {"bce": "BCE", "bceclass": "BCEClass"}
ASPECTS = ["BPO", "CCO", "MFO"]
BINS = {
    "train_frequency": [(10, 20, "10–20"), (20, 50, "20–50"), (50, 100, "50–100"), (100, math.inf, "100+")],
    "ia": [(0, 1, "0–1"), (1, 2, "1–2"), (2, 4, "2–4"), (4, math.inf, "4+")],
    "depth": [(0, 4, "0–4"), (4, 7, "4–7"), (7, 10, "7–10")],
}
BENCHMARK = "data/benchmarks/profuse-cafa5-l-min10"
OBO = "data/benchmarks/cafa5/go-basic.obo"
IA = "data/benchmarks/cafa5/IA.txt"


def per_term_aupr(pred_csv: Path, aspect: str) -> pd.Series:
    # exclude_generic=True matches `profuse benchmark run`, which drops the root terms by default.
    ev = Evaluator(obo_file=OBO, ia_file=IA, predictions=pred_csv, ground_truth=BENCHMARK, split="test",
                   exclude_generic=True)
    preds, gts = ev._masked_views(ev.predictions[ev.pred_files[0]], ev.ground_truth)
    ont = ev.go.get_ontology(aspect)
    gt_ns, pred_ns = gts[aspect], preds[aspect]
    term_ids = list(ont.ids)
    gt = gt_ns.propagated_matrix[:, [gt_ns.idx_topo[t] for t in term_ids]] > 0
    pred = pred_ns.propagated_matrix[:, [pred_ns.idx_topo[t] for t in term_ids]]
    support = gt.sum(axis=0)
    keep = support > 0
    gt, pred, support = gt[:, keep], pred[:, keep].astype(float), support[keep].astype(float)
    tau_arr = ev.metrics_calculator.tau_arr
    precision = np.zeros((len(tau_arr), gt.shape[1]))
    recall = np.zeros_like(precision)
    for i, tau in enumerate(tau_arr):
        p = pred >= tau
        tp = np.logical_and(p, gt).sum(axis=0)
        fp = np.logical_and(p, ~gt).sum(axis=0)
        denom = tp + fp
        precision[i] = np.divide(tp, denom, out=np.zeros(len(tp)), where=denom > 0)
        recall[i] = tp / support
    values = [MetricsCalculator._compute_aupr(precision[:, t], recall[:, t]) for t in range(gt.shape[1])]
    return pd.Series(values, index=np.array(term_ids)[keep], name="aupr")


def in_bin(values: pd.Series, lo: float, hi: float) -> pd.Series:
    return values >= lo if math.isinf(hi) else (values >= lo) & (values < hi)


def paired(a: pd.Series, b: pd.Series, rng: np.random.Generator, n_boot: int = 2000) -> dict:
    d = (a - b).to_numpy()
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boot = d[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(n=len(d), mean_diff=d.mean(), ci_lo=lo, ci_hi=hi, share_better=(d > 0).mean(), share_worse=(d < 0).mean())


def score_run(task: tuple) -> tuple:
    """Per-term AUPR of one model run, checked against the evaluator's reported aupr_term_macro."""
    aspect, rep, obj, results_root, predictions_root, suffix = task
    a = aspect.lower()
    run = f"go_protein_go_fusion_{rep}_{obj}_{a}{suffix}"
    s = per_term_aupr(Path(predictions_root) / run / "test" / f"predictions_{aspect}_{run}.csv", aspect)
    best = pd.read_csv(Path(results_root) / run / "test" / a / "All" / "metrics_best.csv")
    reported = float(best.loc[best.best_metric == "aupr_term_macro", "aupr_term_macro"].iloc[0])
    if abs(s.mean() - reported) > 5e-4:
        raise SystemExit(f"{run}: per-term mean {s.mean():.4f} != reported aupr_term_macro {reported:.4f}")
    return aspect, REPRESENTATIONS[rep], OBJECTIVES[obj], f"{Path(results_root).name}{suffix}", s, reported


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-root", type=Path, default=None, help="Single run (unsuffixed run names).")
    ap.add_argument("--predictions-root", type=Path, default=Path("predictions_go"))
    ap.add_argument("--run", action="append", default=[], metavar="RESULTS_ROOT,PREDICTIONS_ROOT,SUFFIX",
                    help="Pool several training runs of every model, e.g. "
                         "'results_go_trainfreq,predictions_go,' and 'results_go_seeds,predictions_go_seeds,_seed1'.")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=1, help="Processes used to score runs.")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    logging.getLogger("profuse").setLevel(logging.WARNING)
    runs = [tuple(spec.split(",", 2)) for spec in args.run] or [(str(args.results_root), str(args.predictions_root), "")]
    if runs[0][0] in (None, "None"):
        ap.error("pass --results-root or at least one --run")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    tasks = [(aspect, rep, obj, *run) for aspect in ASPECTS for rep in REPRESENTATIONS for obj in OBJECTIVES for run in runs]
    scores: dict = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for aspect, rep, obj, run_label, s, reported in pool.map(score_run, tasks):
            scores[(aspect, rep, obj, run_label)] = s
            print(f"{aspect} {rep}|{obj} [{run_label}]: {len(s)} terms, mean AUPR {s.mean():.4f} (reported {reported:.4f})")
    run_labels = [f"{Path(root).name}{suffix}" for root, _, suffix in runs]

    comparisons = []
    for aspect in ASPECTS:
        a = aspect.lower()
        first_root, _, first_suffix = runs[0]
        props = pd.read_csv(Path(first_root) / f"go_protein_go_fusion_anc2vec_bce_{a}{first_suffix}/test/{a}/All/metrics_terms_best.csv")
        props = props.drop_duplicates("term_id").set_index("term_id")[["train_frequency", "ia", "depth", "support"]]
        columns = {(f"{r}|{o}" if len(runs) == 1 else f"{r}|{o}|{run}"): scores[(aspect, r, o, run)]
                   for r in REPRESENTATIONS.values() for o in OBJECTIVES.values() for run in run_labels}
        table = pd.DataFrame(columns).join(props, how="left")
        table.to_csv(args.out_dir / f"per_term_aupr_{a}.csv", float_format="%.4f")

        pairs = [((r, "BCEClass"), (r, "BCE"), "objective", r) for r in REPRESENTATIONS.values()]
        for o in OBJECTIVES.values():
            pairs += [(("SBERT", o), ("Index", o), "representation", o),
                      (("anc2vec", o), ("Index", o), "representation", o),
                      (("SBERT", o), ("anc2vec", o), "representation", o)]
        groups = [("all", "All", table.index == table.index)]
        for prop, bins in BINS.items():
            groups += [(prop, label, in_bin(table[prop].astype(float), lo, hi)) for lo, hi, label in bins]
        for prop, label, mask in groups:
            sub = table[mask]
            for left, right, kind, held in pairs:
                def col(model, run):
                    return f"{model[0]}|{model[1]}" if len(runs) == 1 else f"{model[0]}|{model[1]}|{run}"
                per_run = pd.DataFrame({run: sub[col(left, run)] - sub[col(right, run)] for run in run_labels})
                stats = paired(per_run.mean(axis=1), pd.Series(0.0, index=per_run.index), rng)
                run_means = per_run.mean(axis=0)
                sign = np.sign(stats["mean_diff"])
                comparisons.append(dict(
                    aspect=aspect, property=prop, bin=label, kind=kind, held_fixed=held,
                    comparison=f"{left[0 if kind == 'representation' else 1]} - {right[0 if kind == 'representation' else 1]}",
                    **stats, n_runs=len(runs), runs_same_sign=int((np.sign(run_means) == sign).sum()),
                    run_diffs=";".join(f"{v:+.4f}" for v in run_means)))

    out = pd.DataFrame(comparisons)
    out.to_csv(args.out_dir / "paired_term_aupr_comparisons.csv", index=False, float_format="%.4f")
    out["sig"] = np.where((out.ci_lo > 0) | (out.ci_hi < 0), "*", "")
    agree = "" if len(runs) == 1 else out.runs_same_sign.astype(str) + f"/{len(runs)}"
    view = out.assign(diff=out.mean_diff.map("{:+.3f}".format) + out.sig + (" " + agree if len(runs) > 1 else ""))
    legend = "* = 95% bootstrap CI over terms excludes 0" + ("; k/n = runs with the same sign" if len(runs) > 1 else "")
    for kind in ("objective", "representation"):
        wide = view[view.kind == kind].pivot_table(index=["aspect", "held_fixed", "comparison"], columns=["property", "bin"],
                                                   values="diff", aggfunc="first", sort=False)
        print(f"\n== {kind} (mean paired AUPR difference; {legend}) ==\n{wide.to_string()}")


if __name__ == "__main__":
    main()
