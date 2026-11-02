"""Tables for the LatentFusion clean-store rerun (seed 1).

1. ab_s13.md: same-seed A/B per cell (contaminated vs clean protein store), Table S13 protocol.
2. table_general_cafa5_min10_clean.md: the general comparison with clean LatentFusion rows.
3. slices_ab.md: AUPR_t by training-frequency and depth bin, LatentFusion contaminated vs clean
   (seed 1) next to PFresGO seed 1 (paper slice protocol: profuse-cafa5-l-min10 GT).
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, "/cta/users/guludogan/profuse-pfresgo/experiments/scripts")
from render_go_term_slice_tables import TABLES, read_auprt, slice_dir  # noqa: E402

MAIN = Path("/cta/users/guludogan/profuse")
OUT = MAIN / "outputs/latentfusion_clean"
P = MAIN / "outputs/pfresgo_esm1b"
ASPECTS = ("BPO", "CCO", "MFO")
VIEWS = (("All", "All"), ("Low-hom", "subset_seq_30"))
REPS = (("anc2vec", "anc2vec"), ("sbert", "SBERT"), ("precomputed", "Index"))
OBJS = (("bce", "BCE"), ("bceclass", "BCEClass"))
METRICS = ("f_w", "s_w", "aupr_w")
LAB = dict(f_w="Fmax,w", s_w="Smin,w", aupr_w="AUPR,w")
fmt = lambda m, v: "–" if pd.isna(v) else (f"{v:.3f}" if m == "s_w" else f"{v:.3f}".lstrip("0"))


def s13(d: Path) -> dict:
    out = {}
    for view, sub in VIEWS:
        m = pd.read_csv(d / sub / "metrics_best.csv").set_index("best_metric")
        out.update({(view, k): m.loc[k, k] for k in METRICS})
    return out


# ------------------------------------------------------------------ 1. same-seed A/B (S13)
ab = []
for aspect in ASPECTS:
    for rep, rl in REPS:
        for obj, ol in OBJS:
            run = f"go_protein_go_fusion_{rep}_{obj}_{aspect.lower()}_seed1"
            for store, d in (("contaminated", OUT / "eval_s13_contaminated" / run), ("clean", OUT / "eval_s13" / run)):
                ab.append(dict(aspect=aspect, rep=rl, obj=ol, store=store, **{f"{v}|{m}": x for (v, m), x in s13(d).items()}))
ab = pd.DataFrame(ab)
cols = [f"{v}|{m}" for v, _ in VIEWS for m in METRICS]
md = ["# LatentFusion: contaminated vs clean protein store (seed 1, Table S13 protocol)", "",
      "Same published config, seed 1 and gradient clipping; only the protein-level ESM-1b store differs "
      "(contaminated: profuse-cafa5-esm1b-all, padded-batch means; clean: profuse-cafa5-esm1b-all-residuemean). "
      "Δ = clean − contaminated (Smin: lower is better).", ""]
for aspect in ASPECTS:
    md += [f"## {aspect}", "", "| GO | Objective | Store | " + " | ".join(f"{c.split('|')[0]} {LAB[c.split('|')[1]]}" for c in cols) + " |",
           "|---|---|---" + "|---" * len(cols) + "|"]
    sub = ab[ab.aspect == aspect]
    for _, rl in REPS:
        for _, ol in OBJS:
            r = sub[(sub.rep == rl) & (sub.obj == ol)].set_index("store")
            for store in ("contaminated", "clean"):
                md.append(f"| {rl} | {ol} | {store} | " + " | ".join(fmt(c.split("|")[1], r.loc[store, c]) for c in cols) + " |")
            md.append(f"| {rl} | {ol} | Δ | " + " | ".join(
                (f"{r.loc['clean', c] - r.loc['contaminated', c]:+.3f}") for c in cols) + " |")
    md.append("")
d = ab.pivot_table(index=["aspect", "rep", "obj"], columns="store", values=cols)
delta = pd.DataFrame({c: d[(c, "clean")] - d[(c, "contaminated")] for c in cols})
md += ["## Mean Δ over the 6 cells per aspect", "", "| Aspect | " + " | ".join(f"{c.split('|')[0]} {LAB[c.split('|')[1]]}" for c in cols) + " |",
       "|---" + "|---" * len(cols) + "|"]
for aspect in ASPECTS:
    md.append(f"| {aspect} | " + " | ".join(f"{delta.loc[aspect, c].mean():+.3f}" for c in cols) + " |")
md += ["", f"Cells where clean is better (of 18): " + ", ".join(
    f"{c.split('|')[0]} {LAB[c.split('|')[1]]} {int(((delta[c] < 0) if c.endswith('s_w') else (delta[c] > 0)).sum())}" for c in cols), ""]
(OUT / "ab_s13.md").write_text("\n".join(md) + "\n")
print("\n".join(md))

# ------------------------------------------------------------------ 2. general table with clean LatentFusion rows
pc = pd.read_csv(MAIN / "outputs/baselines_lowhom/per_cell.csv")
pc = pc[(pc["gt"] == "unres") & (pc["bench"] == "profuse-cafa5-min10")]
rows = [dict(method=r.method, aspect=r.aspect, view=r.view, metric=m, value=getattr(r, m))
        for r in pc.itertuples() for m in METRICS]
SPROF = MAIN / "outputs/sprof_go_esm1b/v2_random/eval/s13"


def pf_seed1(rep, a):
    if rep == "anc2vec":
        return P / f"their_code/eval/s13/profuse/{a}" if a != "BPO" else P / "go_reps/eval/s13/pfresgo_esm1b_bpo_seed1"
    return P / f"go_reps/eval/s13/pfresgo_esm1b_{rep}_{a.lower()}_seed1"


models = {"SPROF-GO-ESM1b (5-seed mean)": lambda a: SPROF / f"mean/{a}",
          "SPROF-GO-ESM1b (5-seed mean + diffusion)": lambda a: SPROF / f"mean_diffusion/{a}",
          "PFresGO-ESM1b, anc2vec (5-seed mean)": lambda a: P / f"eval/s13/mean/{a}",
          "PFresGO-ESM1b, anc2vec (seed 1)": lambda a: pf_seed1("anc2vec", a),
          "PFresGO-ESM1b, SBERT (seed 1)": lambda a: pf_seed1("sbert", a),
          "PFresGO-ESM1b, Index (seed 1)": lambda a: pf_seed1("index", a)}
for obj, ol in OBJS:
    for rep, rl in REPS:
        models[f"LatentFusion, {rl}, {ol} (seed 1, clean store)"] = (
            lambda a, rep=rep, obj=obj: OUT / "eval_s13" / f"go_protein_go_fusion_{rep}_{obj}_{a.lower()}_seed1")
for name, where in models.items():
    for a in ASPECTS:
        for (view, m), v in s13(where(a)).items():
            rows.append(dict(method=name, aspect=a, view=view, metric=m, value=v))
g = pd.DataFrame(rows).pivot_table(index="method", columns=["aspect", "view", "metric"], values="value")
order = ["BLASTp", "DIAMOND", "MMseqs2", "ProteinCNN (One-Hot)", "ProteinCNN (ESM)", *models]
g = g.reindex(order)
md = ["# profuse-cafa5-min10: general comparison, LatentFusion on the clean protein store", "",
      "Table S13 protocol. LatentFusion rows: the paper's GO-ablation configs retrained with seed 1 on "
      "profuse-cafa5-esm1b-all-residuemean. Best per column in bold (Smin: lowest).", ""]
for view, _ in VIEWS:
    full = [(a, view, m) for a in ASPECTS for m in METRICS]
    best = {c: (g[c].min() if c[2] == "s_w" else g[c].max()) for c in full}
    md += [f"## {view}", "", "| Method | " + " | ".join(f"{a} {LAB[m]}" for a, _, m in full) + " |", "|---" * (len(full) + 1) + "|"]
    for n in g.index:
        md.append(f"| {n} | " + " | ".join((f"**{fmt(c[2], g.loc[n, c])}**" if g.loc[n, c] == best[c] else fmt(c[2], g.loc[n, c]))
                                         for c in full) + " |")
    md.append("")
(OUT / "table_general_cafa5_min10_clean.md").write_text("\n".join(md) + "\n")
print("\n".join(md))

# ------------------------------------------------------------------ 3. frequency / depth bins
srcs = {}
for rep, rl in REPS:
    for obj, ol in OBJS:
        srcs[f"LatentFusion {rl} {ol}, contaminated"] = lambda a, rep=rep, obj=obj: MAIN / "results_go_seeds" / f"go_protein_go_fusion_{rep}_{obj}_{a.lower()}_seed1" / "test" / a.lower()
        srcs[f"LatentFusion {rl} {ol}, clean"] = lambda a, rep=rep, obj=obj: OUT / "results_slices" / f"go_protein_go_fusion_{rep}_{obj}_{a.lower()}_seed1" / "test" / a.lower()
for key, rl in (("anc2vec", "anc2vec"), ("sbert", "SBERT"), ("index", "Index")):
    run = (lambda a, key=key: f"pfresgo_esm1b_{a.lower()}_seed1" if key == "anc2vec" else f"pfresgo_esm1b_{key}_{a.lower()}_seed1")
    srcs[f"PFresGO {rl}"] = lambda a, run=run: P / "go_reps/slices" / run(a) / "test" / a.lower()
md = ["# AUPR_t by term bin: LatentFusion contaminated vs clean store (seed 1), PFresGO seed 1", "",
      "Paper slice protocol (profuse-cafa5-l-min10 GT). Best per column in bold.", ""]
for prop, title in (("frequency", "Training frequency"), ("depth", "Depth")):
    bins = TABLES[prop][1]
    cols = [(a, lo, hi, b) for a in ASPECTS for lo, hi, b in bins]
    vals = {n: [read_auprt(slice_dir(f(a), prop, lo, hi) / "metrics_best.csv") for a, lo, hi, b in cols] for n, f in srcs.items()}
    best = [max(v[i] for v in vals.values()) for i in range(len(cols))]
    md += [f"## {title}", "", "| Model | " + " | ".join(f"{a} {b}" for a, _, _, b in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for n, v in vals.items():
        md.append(f"| {n} | " + " | ".join((f"**{x:.3f}**" if x == best[i] else f"{x:.3f}").replace("0.", ".", 1) for i, x in enumerate(v)) + " |")
    md.append("")
(OUT / "slices_ab.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
