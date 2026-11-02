"""Ranking of GO representations for LatentFusion over seeds, clean vs contaminated protein store.

Clean: seeds 1-5 (outputs/latentfusion_clean). Contaminated: seeds 1-3 (models_go_seeds; the same
published configs, seeds and clipping, on profuse-cafa5-esm1b-all). Metrics per run:
- Table S13 protocol: All / Low-hom Fmax,w, Smin,w, AUPR,w (eval_s13*/<run>_seed<N>)
- paper protocol: AUPR_t (aupr_term_macro) on the profuse-cafa5-l-min10 GT (slice runs, All)
Writes ranking_seeds.md and ranking_seeds_runs.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

MAIN = Path("/cta/users/guludogan/profuse")
OUT = MAIN / "outputs/latentfusion_clean"
ASPECTS = ("BPO", "CCO", "MFO")
REPS = (("anc2vec", "anc2vec"), ("sbert", "SBERT"), ("precomputed", "Index"))
OBJS = (("bce", "BCE"), ("bceclass", "BCEClass"))
STORES = {"clean": (range(1, 6), lambda run: OUT / "eval_s13" / run, lambda run, a: OUT / "results_slices" / run / "test" / a),
          "contaminated": (range(1, 4), lambda run: OUT / "eval_s13_contaminated" / run,
                           lambda run, a: MAIN / "results_go_seeds" / run / "test" / a)}
LAB = {"All f_w": "All Fmax,w", "All s_w": "All Smin,w", "All aupr_w": "All AUPR,w",
       "Low-hom f_w": "Low-hom Fmax,w", "Low-hom s_w": "Low-hom Smin,w", "Low-hom aupr_w": "Low-hom AUPR,w",
       "aupr_t": "AUPR_t (paper)"}
LOWER_BETTER = {"All s_w", "Low-hom s_w"}

rows = []
for store, (seeds, s13_dir, slice_dir) in STORES.items():
    for aspect in ASPECTS:
        for rep, rl in REPS:
            for obj, ol in OBJS:
                for seed in seeds:
                    run = f"go_protein_go_fusion_{rep}_{obj}_{aspect.lower()}_seed{seed}"
                    r = dict(store=store, aspect=aspect, rep=rl, obj=ol, seed=seed)
                    for view, sub in (("All", "All"), ("Low-hom", "subset_seq_30")):
                        p = s13_dir(run) / sub / "metrics_best.csv"
                        if p.exists():
                            m = pd.read_csv(p).set_index("best_metric")
                            r.update({f"{view} {k}": m.loc[k, k] for k in ("f_w", "s_w", "aupr_w")})
                    p = slice_dir(run, aspect.lower()) / "All" / "metrics_best.csv"
                    if p.exists():
                        m = pd.read_csv(p).set_index("best_metric")
                        r["aupr_t"] = m.loc["aupr_term_macro", "aupr_term_macro"]
                    rows.append(r)
runs = pd.DataFrame(rows)
runs.to_csv(OUT / "ranking_seeds_runs.csv", index=False)
metrics = [m for m in LAB if m in runs]
missing = runs[metrics].isna().any(axis=1).sum()

md = ["# LatentFusion: ranking of GO representations over seeds", "",
      "Clean store: seeds 1–5 (profuse-cafa5-esm1b-all-residuemean). Contaminated store: seeds 1–3 "
      "(profuse-cafa5-esm1b-all). Same published configs, seeds and gradient clipping. Cells are mean ± sd "
      "over seeds; best mean per aspect × objective × store in bold (Smin: lowest). AUPR_t is the paper's "
      "GO-ablation metric (term-macro AUPR, profuse-cafa5-l-min10 GT); the rest use the Table S13 protocol.",
      "" if not missing else f"**{missing} run(s) have missing metrics.**", ""]
for store in STORES:
    md += [f"## {store.capitalize()} store", "",
           "| Aspect | Objective | GO | n | " + " | ".join(LAB[m] for m in metrics) + " |", "|---" * (len(metrics) + 4) + "|"]
    for aspect in ASPECTS:
        for _, ol in OBJS:
            sub = runs[(runs.store == store) & (runs.aspect == aspect) & (runs.obj == ol)]
            g = sub.groupby("rep")[metrics]
            mean, sd, n = g.mean(), g.std(ddof=1), g.size()
            best = {m: (mean[m].idxmin() if m in LOWER_BETTER else mean[m].idxmax()) for m in metrics}
            for _, rl in REPS:
                cells = []
                for m in metrics:
                    dec = 3
                    s = f"{mean.loc[rl, m]:.{dec}f} ± {sd.loc[rl, m]:.{dec}f}"
                    if m not in LOWER_BETTER:
                        s = s.replace("0.", ".")
                    cells.append(f"**{s}**" if best[m] == rl else s)
                md.append(f"| {aspect} | {ol} | {rl} | {n[rl]} | " + " | ".join(cells) + " |")
    md.append("")

# rank stability: how often each representation is first, per seed, by All Fmax,w and AUPR_t
md += ["## How often each representation ranks first (per seed)", "",
       "Within each seed, the three representations are compared on the same aspect and objective.", ""]
for key in ("All f_w", "aupr_t"):
    md += [f"### {LAB[key]}", "", "| Store | Aspect | Objective | anc2vec | SBERT | Index | seeds |", "|---|---|---|---|---|---|---|"]
    for store in STORES:
        for aspect in ASPECTS:
            for _, ol in OBJS:
                sub = runs[(runs.store == store) & (runs.aspect == aspect) & (runs.obj == ol)].pivot(index="seed", columns="rep", values=key)
                sub = sub.dropna()  # seeds with all three representations scored
                firsts = sub.idxmax(axis=1).value_counts()
                md.append(f"| {store} | {aspect} | {ol} | " + " | ".join(str(int(firsts.get(rl, 0))) for _, rl in REPS) + f" | {len(sub)} |")
    md.append("")

# pairwise differences over seeds (same seed number = same data order)
md += ["## Pairwise differences over seeds (All Fmax,w and AUPR_t)", "",
       "Mean ± sd of the per-seed difference; k/n = seeds where the first representation is ahead.", ""]
pairs = (("SBERT", "anc2vec"), ("anc2vec", "Index"), ("SBERT", "Index"))
for key in ("All f_w", "aupr_t"):
    md += [f"### {LAB[key]}", "", "| Store | Aspect | Objective | " + " | ".join(f"{a} − {b}" for a, b in pairs) + " |", "|---" * (3 + len(pairs)) + "|"]
    for store in STORES:
        for aspect in ASPECTS:
            for _, ol in OBJS:
                sub = runs[(runs.store == store) & (runs.aspect == aspect) & (runs.obj == ol)].pivot(index="seed", columns="rep", values=key)
                cells = []
                for a, b in pairs:
                    d = (sub[a] - sub[b]).dropna()
                    cells.append(f"{d.mean():+.3f} ± {d.std(ddof=1):.3f} ({int((d > 0).sum())}/{len(d)})")
                md.append(f"| {store} | {aspect} | {ol} | " + " | ".join(cells) + " |")
    md.append("")
(OUT / "ranking_seeds.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
