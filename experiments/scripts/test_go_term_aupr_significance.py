"""Significance tests for the GO representation / objective comparisons (per-term AUPR, several runs).

Reads the per-term AUPR tables written by compare_go_term_aupr_paired.py with several ``--run``s
(columns ``<representation>|<objective>|<run>``) and, for every comparison and term bin, reports:

- ``p_boot``: two-level bootstrap. Each replicate resamples terms (shared by both models, so the
  comparison stays paired) and, independently for each model, its training runs; the statistic is
  the mean over terms of (run-averaged AUPR of model A - model B). Two-sided percentile p-value.
  This covers both term sampling and seed-to-seed variance.
- ``p_wilcoxon``: Wilcoxon signed-rank test on the per-term differences of run-averaged AUPR
  (term sampling only).
- ``q_boot`` / ``q_wilcoxon``: Benjamini-Hochberg FDR-adjusted p-values over all comparisons.

With few runs per model the bootstrap slightly underestimates seed variance (the bootstrap SD of a
mean of n runs is sqrt((n-1)/n) of the usual estimate), so treat borderline q-values with care.

Example:
    python experiments/scripts/test_go_term_aupr_significance.py \
        --tables results_go_seeds/tables --n-boot 10000
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ASPECTS = ["BPO", "CCO", "MFO"]
REPRESENTATIONS = ["anc2vec", "Index", "SBERT"]
OBJECTIVES = ["BCE", "BCEClass"]
BINS = {
    "train_frequency": [(10, 20, "10–20"), (20, 50, "20–50"), (50, 100, "50–100"), (100, math.inf, "100+")],
    "ia": [(0, 1, "0–1"), (1, 2, "1–2"), (2, 4, "2–4"), (4, math.inf, "4+")],
    "depth": [(0, 4, "0–4"), (4, 7, "4–7"), (7, 10, "7–10")],
}
PAIRS = [((r, "BCEClass"), (r, "BCE"), "objective", r) for r in REPRESENTATIONS]
for _o in OBJECTIVES:
    PAIRS += [(("SBERT", _o), ("Index", _o), "representation", _o),
              (("anc2vec", _o), ("Index", _o), "representation", _o),
              (("SBERT", _o), ("anc2vec", _o), "representation", _o)]


def in_bin(values: pd.Series, lo: float, hi: float) -> pd.Series:
    return values >= lo if math.isinf(hi) else (values >= lo) & (values < hi)


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values."""
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1.0)
    out = np.empty_like(q)
    out[order] = q
    return out


def model_matrix(table: pd.DataFrame, model: tuple[str, str]) -> np.ndarray:
    cols = [c for c in table.columns if c.startswith(f"{model[0]}|{model[1]}|")]
    if not cols:
        raise SystemExit(f"no run columns for {model} in the per-term table")
    return table[cols].to_numpy()  # (terms, runs)


def boot_p(a: np.ndarray, b: np.ndarray, term_w: np.ndarray, rng: np.random.Generator) -> float:
    """Two-level bootstrap p-value for mean_t(mean_runs(a) - mean_runs(b)) = 0."""
    n_boot, n_terms = term_w.shape
    ua = rng.multinomial(a.shape[1], [1 / a.shape[1]] * a.shape[1], size=n_boot)  # run weights (B, Ra)
    ub = rng.multinomial(b.shape[1], [1 / b.shape[1]] * b.shape[1], size=n_boot)
    stat_a = ((term_w @ a) * ua).sum(axis=1) / (n_terms * a.shape[1])
    stat_b = ((term_w @ b) * ub).sum(axis=1) / (n_terms * b.shape[1])
    stat = stat_a - stat_b
    tail = min((stat <= 0).sum(), (stat >= 0).sum())
    return float(min(1.0, 2 * (tail + 1) / (n_boot + 1)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", type=Path, required=True, help="Directory with per_term_aupr_<aspect>.csv")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    rows = []
    for aspect in ASPECTS:
        table = pd.read_csv(args.tables / f"per_term_aupr_{aspect.lower()}.csv", index_col=0)
        groups = [("all", "All", pd.Series(True, index=table.index))]
        for prop, bins in BINS.items():
            groups += [(prop, label, in_bin(table[prop].astype(float), lo, hi)) for lo, hi, label in bins]
        for prop, label, mask in groups:
            sub = table[mask]
            n_terms = len(sub)
            # One set of term resamples per bin, shared by all comparisons in it.
            term_w = rng.multinomial(n_terms, [1 / n_terms] * n_terms, size=args.n_boot).astype(float)
            for left, right, kind, held in PAIRS:
                a, b = model_matrix(sub, left), model_matrix(sub, right)
                d = a.mean(axis=1) - b.mean(axis=1)
                p_w = wilcoxon(d, zero_method="zsplit").pvalue if np.any(d != 0) else 1.0
                rows.append(dict(
                    aspect=aspect, property=prop, bin=label, kind=kind, held_fixed=held,
                    comparison=f"{left[0 if kind == 'representation' else 1]} - {right[0 if kind == 'representation' else 1]}",
                    n_terms=n_terms, n_runs_left=a.shape[1], n_runs_right=b.shape[1], mean_diff=d.mean(),
                    p_boot=boot_p(a, b, term_w, rng), p_wilcoxon=float(p_w)))

    out = pd.DataFrame(rows)
    out["q_boot"] = bh(out.p_boot.to_numpy())
    out["q_wilcoxon"] = bh(out.p_wilcoxon.to_numpy())
    out.to_csv(args.tables / "significance_term_aupr.csv", index=False, float_format="%.5g")

    out["mark"] = np.where(out.q_boot < args.alpha, "‡", np.where(out.q_wilcoxon < args.alpha, "w", ""))
    view = out.assign(cell=out.mean_diff.map("{:+.3f}".format) + out.mark)
    print(f"{len(out)} comparisons; ‡ = q_boot < {args.alpha} (terms + runs, BH-FDR); "
          f"w = only q_wilcoxon < {args.alpha} (terms only)")
    print(f"significant: q_boot {int((out.q_boot < args.alpha).sum())}, q_wilcoxon {int((out.q_wilcoxon < args.alpha).sum())}")
    for kind in ("objective", "representation"):
        wide = view[view.kind == kind].pivot_table(index=["aspect", "held_fixed", "comparison"],
                                                   columns=["property", "bin"], values="cell",
                                                   aggfunc="first", sort=False)
        print(f"\n== {kind} ==\n{wide.to_string()}")


if __name__ == "__main__":
    main()
