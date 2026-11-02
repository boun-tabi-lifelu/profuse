"""AUPR_t by training-frequency, depth and IA bin for PFresGO-ESM1b GO representations over 5 seeds,
next to the LatentFusion clean-store rerun (BCE, 5 seeds), plus paired per-term comparisons between
the PFresGO representations.

Protocol of experiments/profuse_cafa5_go_component_ablation.md: profuse-cafa5-l-min10 GT,
`profuse benchmark run --term-filters`, AUPR_t = aupr_term_macro over the terms of a bin with >= 1
test positive. Slices: seed 1 in ../go_reps/slices, seeds 2-5 and the 5-seed ensembles in slices/
(slices/score_slices.sh). Paired comparisons average each term's AUPR over the 5 seeds of a
representation, then bootstrap the per-term differences over terms; "k/5" counts the seed pairs
(seed i vs seed i) whose mean difference in the bin has the same sign as the 5-seed mean.
Run from the repo root: python outputs/pfresgo_esm1b/go_reps_5seed/slice_tables_5seed.py
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/cta/users/guludogan/profuse-pfresgo/experiments/scripts")
from compare_go_term_aupr_paired import in_bin, paired, per_term_aupr  # noqa: E402
from render_go_term_slice_tables import TABLES, read_auprt, slice_dir  # noqa: E402

ROOT = Path("/cta/users/guludogan/profuse")
G = ROOT / "outputs/pfresgo_esm1b/go_reps_5seed"
SEED1 = ROOT / "outputs/pfresgo_esm1b/go_reps/slices"
LF = ROOT / "outputs/latentfusion_clean/results_slices"
PAPER = ROOT / "results_go_trainfreq"
ASPECTS = ["BPO", "CCO", "MFO"]
SEEDS = [1, 2, 3, 4, 5]
REPS = [("anc2vec", "anc2vec"), ("sbert", "SBERT"), ("index", "Index")]
LF_REPS = {"anc2vec": "anc2vec", "sbert": "sbert", "index": "precomputed"}
PROPS = [("frequency", "train_frequency", "training frequency"), ("depth", "depth", "depth"), ("ia", "ia", "IA")]


def run_name(rep, aspect, seed):
    tag = f"seed{seed}" if seed != "mean" else "mean"
    return f"pfresgo_esm1b_{aspect.lower()}_{tag}" if rep == "anc2vec" else f"pfresgo_esm1b_{rep}_{aspect.lower()}_{tag}"


def run_dir(model, rep, aspect, seed):
    a = aspect.lower()
    if model == "LatentFusion":
        return LF / f"go_protein_go_fusion_{LF_REPS[rep]}_bce_{a}_seed{seed}" / "test" / a
    return (SEED1 if seed == 1 else G / "slices") / run_name(rep, aspect, seed) / "test" / a


def pred_csv(rep, aspect, seed):
    r = run_name(rep, aspect, seed)
    return ROOT / f"predictions/pfresgo_esm1b/{r}/test/predictions_{aspect}_{r}.csv"


# ----------------------------------------------------------------------------- AUPR_t per bin
rows = []
for model, seeds in (("PFresGO", SEEDS + ["mean"]), ("LatentFusion", SEEDS)):
    for rep, label in REPS:
        for aspect in ASPECTS:
            for seed in seeds:
                d = run_dir(model, rep, aspect, seed)
                base = dict(model=model, rep=label, aspect=aspect, seed=seed)
                rows.append(dict(base, prop="all", bin="all", aupr_t=read_auprt(d / "All" / "metrics_best.csv")))
                for prop, _, _ in PROPS:
                    for lo, hi, b in TABLES[prop][1]:
                        rows.append(dict(base, prop=prop, bin=b, aupr_t=read_auprt(slice_dir(d, prop, lo, hi) / "metrics_best.csv")))
long = pd.DataFrame(rows)
long.to_csv(G / "slices_auprt_5seed.csv", index=False)

per_seed = long[long.seed != "mean"]
stats = per_seed.groupby(["model", "rep", "aspect", "prop", "bin"]).aupr_t.agg(["mean", "std", "count"])
ens = long[long.seed == "mean"].set_index(["rep", "aspect", "prop", "bin"]).aupr_t
assert (stats["count"] == 5).all(), stats[stats["count"] != 5]

f3 = lambda v: f"{v:.3f}".lstrip("0") if v == v else "–"
terms = {p: pd.read_csv(PAPER / "tables" / f"go_{p}_terms.csv") for p, _, _ in PROPS}
md = ["# PFresGO-ESM1b GO representations by term bin (AUPR_t, 5 seeds)", "",
      "AUPR_t = term-macro AUPR over the terms of a bin with ≥ 1 test positive, profuse-cafa5-l-min10 test GT "
      "(the paper's GO-ablation protocol). Per-seed rows: mean ± sd over 5 seeds; best mean per column in bold. "
      "PFresGO ensemble: one score of the 5-seed mean prediction (the main table's setting), not bolded. "
      "LatentFusion: clean-store rerun (outputs/latentfusion_clean), BCE, 5 seeds.", ""]
for prop, _, title in PROPS:
    bins = [b for *_, b in TABLES[prop][1]]
    cols = [(a, b) for a in ASPECTS for b in (["all"] + bins if prop == "frequency" else bins)]
    key = lambda m, r, c: (m, r, c[0], "all" if c[1] == "all" else prop, c[1])
    best = {c: max(stats.loc[key(m, r, c), "mean"] for m in ("PFresGO", "LatentFusion") for _, r in REPS) for c in cols}
    md += [f"## {title.capitalize()}", "", "| Model | GO | " + " | ".join(f"{a} {b}" for a, b in cols) + " |",
           "|---|---" + "|---" * len(cols) + "|"]
    for model in ("PFresGO", "LatentFusion"):
        for _, r in REPS:
            cells = []
            for c in cols:
                m, s = stats.loc[key(model, r, c), ["mean", "std"]]
                txt = f"{f3(m)} ± {f3(s)}"
                cells.append(f"**{txt}**" if np.isclose(m, best[c]) else txt)
            md.append(f"| {model} | {r} | " + " | ".join(cells) + " |")
        if model == "PFresGO":
            for _, r in REPS:
                md.append(f"| PFresGO ensemble | {r} | " + " | ".join(
                    f3(ens[(r, c[0], "all" if c[1] == "all" else prop, c[1])]) for c in cols) + " |")
    t = terms[prop].set_index(["aspect", "bin"]).terms
    md += ["", "Evaluable terms per bin: " + "; ".join(
        f"{a} " + ", ".join(f"{b}: {int(t[(a, b)])}" for b in bins) for a in ASPECTS), ""]


# ----------------------------------------------------------------------------- paired per-term comparisons
def score(task):
    rep, aspect, seed = task
    s = per_term_aupr(pred_csv(rep, aspect, seed), aspect)
    reported = read_auprt(run_dir("PFresGO", rep, aspect, seed) / "All" / "metrics_best.csv")
    if abs(s.mean() - reported) > 5e-4:
        raise SystemExit(f"{run_name(rep, aspect, seed)}: per-term mean {s.mean():.4f} != aupr_term_macro {reported:.4f}")
    return rep, aspect, seed, s


tasks = [(rep, aspect, seed) for rep, _ in REPS for aspect in ASPECTS for seed in SEEDS]
with ProcessPoolExecutor(max_workers=9) as pool:
    per_term = {(rep, aspect, seed): s for rep, aspect, seed, s in pool.map(score, tasks)}

rng = np.random.default_rng(0)
pairs = [("sbert", "anc2vec"), ("anc2vec", "index"), ("sbert", "index")]
label = dict(REPS)
out = []
for aspect in ASPECTS:
    props = pd.read_csv(run_dir("PFresGO", "anc2vec", aspect, 1) / "All" / "metrics_terms_best.csv")
    props = props[props.best_metric == "f"].drop_duplicates("term_id").set_index("term_id")
    for prop_key, col, title in [("all", None, "all")] + PROPS:
        bins = [(-np.inf, np.inf, "all")] if prop_key == "all" else TABLES[prop_key][1]
        for lo, hi, b in bins:
            for x, y in pairs:
                xs = [per_term[(x, aspect, s)] for s in SEEDS]
                ys = [per_term[(y, aspect, s)] for s in SEEDS]
                common = xs[0].index
                for s in xs[1:] + ys:
                    common = common.intersection(s.index)
                if col is not None:
                    common = common[in_bin(props.loc[common, col], lo, hi).to_numpy()]
                if len(common) == 0:
                    continue
                xm = pd.concat([s[common] for s in xs], axis=1).mean(axis=1)
                ym = pd.concat([s[common] for s in ys], axis=1).mean(axis=1)
                r = paired(xm, ym, rng)
                seed_diffs = np.array([(xs[i][common] - ys[i][common]).mean() for i in range(len(SEEDS))])
                agree = int((np.sign(seed_diffs) == np.sign(r["mean_diff"])).sum())
                out.append(dict(aspect=aspect, prop=title, bin=b, comparison=f"{label[x]} − {label[y]}",
                                seeds_agree=agree, **r))
pt = pd.DataFrame(out)
pt.to_csv(G / "slices_paired_5seed.csv", index=False)

md += ["## Paired per-term differences (PFresGO, 5 seeds)", "",
       "Per-term AUPR averaged over 5 seeds per representation; mean difference over the same terms with a 95% "
       "bootstrap CI over terms (2,000 resamples); `*` = CI excludes 0. k/5 = seed pairs whose mean difference "
       "in the bin has the same sign.", ""]
for title in ["all"] + [t for *_, t in PROPS]:
    sub = pt[pt.prop == title]
    bins = list(dict.fromkeys(sub.bin))
    md += [f"### {title.capitalize() if title != 'all' else 'All terms'}", "",
           "| Aspect | Comparison | " + " | ".join(bins) + " |", "|---|---" + "|---" * len(bins) + "|"]
    for aspect in ASPECTS:
        for comp in dict.fromkeys(sub.comparison):
            cells = []
            for b in bins:
                r = sub[(sub.aspect == aspect) & (sub.comparison == comp) & (sub.bin == b)]
                if r.empty:
                    cells.append("–")
                    continue
                r = r.iloc[0]
                star = "*" if r.ci_lo > 0 or r.ci_hi < 0 else ""
                cells.append(f"{r.mean_diff:+.3f}{star} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] {r.seeds_agree}/5")
            md.append(f"| {aspect} | {comp} | " + " | ".join(cells) + " |")
    md.append("")
(G / "slices_go_reps_5seed.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
