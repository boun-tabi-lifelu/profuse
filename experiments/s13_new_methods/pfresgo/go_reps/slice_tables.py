"""AUPR_t by training-frequency, depth and IA bin for PFresGO-ESM1b GO representations (seed 1),
next to the paper's LatentFusion GO ablation (results_go_trainfreq, BCE), plus paired per-term
comparisons between the PFresGO representations.

Same protocol as experiments/profuse_cafa5_go_component_ablation.md: profuse-cafa5-l-min10 GT,
`profuse benchmark run --term-filters`, AUPR_t = aupr_term_macro over the terms of a bin with >= 1
test positive. Bins, slice-directory names and the per-term AUPR come from the scripts behind the
paper tables (render_go_term_slice_tables.py, compare_go_term_aupr_paired.py).
Run from the repo root: python outputs/pfresgo_esm1b/go_reps/slice_tables.py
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
G = ROOT / "outputs/pfresgo_esm1b/go_reps"
SLICES = G / "slices"
PAPER = ROOT / "results_go_trainfreq"
ASPECTS = ["BPO", "CCO", "MFO"]
REPS = [("anc2vec", "anc2vec"), ("sbert", "SBERT"), ("index", "Index")]
PAPER_REPS = {"anc2vec": "anc2vec", "sbert": "sbert", "index": "precomputed"}
PROPS = [("frequency", "train_frequency", "training frequency"), ("depth", "depth", "depth"), ("ia", "ia", "IA")]


def pfresgo_run(rep, aspect):
    a = aspect.lower()
    return f"pfresgo_esm1b_{a}_seed1" if rep == "anc2vec" else f"pfresgo_esm1b_{rep}_{a}_seed1"


def run_dir(model, rep, aspect):
    a = aspect.lower()
    if model == "PFresGO":
        return SLICES / pfresgo_run(rep, aspect) / "test" / a
    return PAPER / f"go_protein_go_fusion_{PAPER_REPS[rep]}_bce_{a}" / "test" / a


# ----------------------------------------------------------------------------- AUPR_t tables
rows = []
for model in ("PFresGO", "LatentFusion"):
    for rep, label in REPS:
        for aspect in ASPECTS:
            d = run_dir(model, rep, aspect)
            rows.append(dict(model=model, rep=label, aspect=aspect, prop="all", bin="all",
                             aupr_t=read_auprt(d / "All" / "metrics_best.csv")))
            for prop, _, _ in PROPS:
                for lo, hi, b in TABLES[prop][1]:
                    rows.append(dict(model=model, rep=label, aspect=aspect, prop=prop, bin=b,
                                     aupr_t=read_auprt(slice_dir(d, prop, lo, hi) / "metrics_best.csv")))
long = pd.DataFrame(rows)
long.to_csv(G / "slices_auprt.csv", index=False)

terms = {p: pd.read_csv(PAPER / "tables" / f"go_{p}_terms.csv") for p, _, _ in PROPS}
md = [f"# PFresGO-ESM1b GO representations by term bin (AUPR_t, seed 1)", "",
      "PFresGO rows: this work. LatentFusion rows: the paper's GO ablation (results_go_trainfreq, BCE, one run). "
      "Same GT (profuse-cafa5-l-min10 test), evaluator and bins; best per column in bold.", ""]
for prop, _, title in PROPS:
    bins = [b for *_, b in TABLES[prop][1]]
    cols = [(a, b) for a in ASPECTS for b in ["all"] + bins] if prop == "frequency" else [(a, b) for a in ASPECTS for b in bins]
    md += [f"## {title.capitalize()}", "",
           "| Model | GO | " + " | ".join(f"{a} {b}" for a, b in cols) + " |", "|---|---" + "|---" * len(cols) + "|"]
    sub = long[long.prop.isin([prop, "all"])].set_index(["model", "rep", "aspect", "bin"]).aupr_t
    best = {c: max(sub[(m, r, c[0], c[1])] for m in ("PFresGO", "LatentFusion") for _, r in REPS) for c in cols}
    for model in ("PFresGO", "LatentFusion"):
        for _, r in REPS:
            cells = []
            for c in cols:
                v = sub[(model, r, c[0], c[1])]
                s = f"{v:.3f}".lstrip("0")
                cells.append(f"**{s}**" if np.isclose(v, best[c]) else s)
            md.append(f"| {model} | {r} | " + " | ".join(cells) + " |")
    t = terms[prop].set_index(["aspect", "bin"]).terms
    md += ["", "Evaluable terms per bin: " + "; ".join(
        f"{a} " + ", ".join(f"{b}: {int(t[(a, b)])}" for b in bins) for a in ASPECTS), ""]

# ----------------------------------------------------------------------------- paired comparisons


def score(task):
    rep, aspect = task
    run = pfresgo_run(rep, aspect)
    s = per_term_aupr(ROOT / f"predictions/pfresgo_esm1b/{run}/test/predictions_{aspect}_{run}.csv", aspect)
    best = pd.read_csv(run_dir("PFresGO", rep, aspect) / "All" / "metrics_best.csv")
    reported = float(best.loc[best.best_metric == "aupr_term_macro", "aupr_term_macro"].iloc[0])
    if abs(s.mean() - reported) > 5e-4:
        raise SystemExit(f"{run}: per-term mean {s.mean():.4f} != reported aupr_term_macro {reported:.4f}")
    return rep, aspect, s


tasks = [(rep, aspect) for rep, _ in REPS for aspect in ASPECTS]
with ProcessPoolExecutor(max_workers=len(tasks)) as pool:
    per_term = {(rep, aspect): s for rep, aspect, s in pool.map(score, tasks)}

rng = np.random.default_rng(0)
pairs = [("sbert", "anc2vec"), ("anc2vec", "index"), ("sbert", "index")]
label = dict(REPS)
out = []
for aspect in ASPECTS:
    props = pd.read_csv(run_dir("PFresGO", "anc2vec", aspect) / "All" / "metrics_terms_best.csv")
    props = props[props.best_metric == "f"].drop_duplicates("term_id").set_index("term_id")
    for prop_key, col, title in [("all", None, "all")] + PROPS:
        bins = [(-np.inf, np.inf, "all")] if prop_key == "all" else TABLES[prop_key][1]
        for lo, hi, b in bins:
            for x, y in pairs:
                a_s, b_s = per_term[(x, aspect)], per_term[(y, aspect)]
                common = a_s.index.intersection(b_s.index)
                if col is not None:
                    common = common[in_bin(props.loc[common, col], lo, hi).to_numpy()]
                if len(common) == 0:
                    continue
                r = paired(a_s[common], b_s[common], rng)
                out.append(dict(aspect=aspect, prop=title, bin=b, comparison=f"{label[x]} − {label[y]}", **r))
pt = pd.DataFrame(out)
pt.to_csv(G / "slices_paired.csv", index=False)

md += ["## Paired per-term differences (PFresGO, seed 1)", "",
       "Mean per-term AUPR difference over the same terms, 95% bootstrap CI over terms (2,000 resamples). "
       "`*` = CI excludes 0. One training run per model, so seed-to-seed variance is not included.", ""]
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
                cells.append(f"{r.mean_diff:+.3f}{star} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]")
            md.append(f"| {aspect} | {comp} | " + " | ".join(cells) + " |")
    md.append("")
(G / "slices_go_reps_seed1.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
