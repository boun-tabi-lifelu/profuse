"""Paired per-term comparison of GO representations and objectives (AUPR per term, same terms).

Recomputes each term's AUPR exactly as MetricsCalculator._compute_term_macro_aupr does (propagated
matrices, the evaluator's threshold grid, trapezoid rule), checks that the means match the
evaluator's aupr_term_macro, and then compares models on the same terms within each bin of
training frequency, IA and depth. Intervals are 95% bootstrap intervals over terms, so they cover
term sampling only, not training-seed variance.

Example:
    python experiments/scripts/compare_go_term_aupr_paired.py \
        --results-root results_go_trainfreq --out-dir results_go_trainfreq/tables
"""
from __future__ import annotations

import argparse
import logging
import math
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-root", type=Path, required=True)
    ap.add_argument("--predictions-root", type=Path, default=Path("predictions_go"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    logging.getLogger("profuse").setLevel(logging.WARNING)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    comparisons = []
    for aspect in ASPECTS:
        a = aspect.lower()
        props = pd.read_csv(args.results_root / f"go_protein_go_fusion_anc2vec_bce_{a}/test/{a}/All/metrics_terms_best.csv")
        props = props.drop_duplicates("term_id").set_index("term_id")[["train_frequency", "ia", "depth", "support"]]
        scores = {}
        for rep in REPRESENTATIONS:
            for obj in OBJECTIVES:
                run = f"go_protein_go_fusion_{rep}_{obj}_{a}"
                s = per_term_aupr(args.predictions_root / run / "test" / f"predictions_{aspect}_{run}.csv", aspect)
                best = pd.read_csv(args.results_root / run / "test" / a / "All" / "metrics_best.csv")
                reported = float(best.loc[best.best_metric == "aupr_term_macro", "aupr_term_macro"].iloc[0])
                if abs(s.mean() - reported) > 5e-4:
                    raise SystemExit(f"{run}: per-term mean {s.mean():.4f} != reported aupr_term_macro {reported:.4f}")
                scores[(REPRESENTATIONS[rep], OBJECTIVES[obj])] = s
                print(f"{run}: {len(s)} terms, mean AUPR {s.mean():.4f} (reported {reported:.4f})")
        table = pd.DataFrame({f"{r}|{o}": s for (r, o), s in scores.items()}).join(props, how="left")
        table.to_csv(args.out_dir / f"per_term_aupr_{a}.csv", float_format="%.4f")

        pairs = [(f"{r}|BCEClass", f"{r}|BCE", "objective", r) for r in REPRESENTATIONS.values()]
        for o in OBJECTIVES.values():
            pairs += [(f"SBERT|{o}", f"Index|{o}", "representation", o),
                      (f"anc2vec|{o}", f"Index|{o}", "representation", o),
                      (f"SBERT|{o}", f"anc2vec|{o}", "representation", o)]
        groups = [("all", "All", table.index == table.index)]
        for prop, bins in BINS.items():
            groups += [(prop, label, in_bin(table[prop].astype(float), lo, hi)) for lo, hi, label in bins]
        for prop, label, mask in groups:
            sub = table[mask]
            for left, right, kind, held in pairs:
                comparisons.append(dict(aspect=aspect, property=prop, bin=label, kind=kind, held_fixed=held,
                                        comparison=f"{left.split('|')[0 if kind == 'representation' else 1]} - "
                                                   f"{right.split('|')[0 if kind == 'representation' else 1]}",
                                        **paired(sub[left], sub[right], rng)))

    out = pd.DataFrame(comparisons)
    out.to_csv(args.out_dir / "paired_term_aupr_comparisons.csv", index=False, float_format="%.4f")
    out["sig"] = np.where((out.ci_lo > 0) | (out.ci_hi < 0), "*", "")
    view = out.assign(diff=out.mean_diff.map("{:+.3f}".format) + out.sig)
    for kind in ("objective", "representation"):
        wide = view[view.kind == kind].pivot_table(index=["aspect", "held_fixed", "comparison"], columns=["property", "bin"],
                                                   values="diff", aggfunc="first", sort=False)
        print(f"\n== {kind} (mean paired AUPR difference; * = 95% bootstrap CI excludes 0) ==\n{wide.to_string()}")


if __name__ == "__main__":
    main()
