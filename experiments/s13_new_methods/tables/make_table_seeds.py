"""Mean ± sd over 5 seeds version of table_s13_cafa5_new_methods (make_table.py scores the 5-seed mean
prediction instead). Each seed is scored separately with the S13-as-printed protocol (unrestricted GT from
the profuse-cafa5 directory, IA-weighted, Low-hom. = seq_30, --th-step 0.001); "+ diffusion" diffuses each
seed's predictions (per_seed/run_per_seed.sh). Baseline rows are as in Table S13 (per_cell.csv, gt=unres).
Writes table_s13_cafa5_new_methods_seeds.{md,tex} and _rows.tex next to this script.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/cta/users/guludogan/profuse")
OUT = Path(__file__).resolve().parent
O = ROOT / "outputs"
SP, PF, LF = O / "sprof_go_esm1b", O / "pfresgo_esm1b", O / "latentfusion_clean/eval_s13"
SEEDS = (1, 2, 3, 4, 5)
BENCHES = ("profuse-cafa5-min10", "profuse-cafa5-min50")
BASELINES = ("BLASTp", "DIAMOND", "MMseqs2", "ProteinCNN (One-Hot)", "ProteinCNN (ESM)")


def sprof(bench, diffusion):
    def d(a, s):
        if bench == "profuse-cafa5-min50":
            return SP / f"min50/eval/s13/seed{s}{'_diffusion' if diffusion else ''}/{a}"
        if s == 1:  # scored by their_code/compare.sh
            return SP / f"their_code/eval/ours{'_diffusion' if diffusion else ''}/{a}"
        return SP / f"v2_random/eval/s13/seed{s}{'_diffusion' if diffusion else ''}/{a}"
    return d


def pfresgo(rep):
    def d(a, s):
        r = f"pfresgo_esm1b_{a.lower()}_seed{s}" if rep == "anc2vec" else f"pfresgo_esm1b_{rep}_{a.lower()}_seed{s}"
        if s == 1:
            if rep == "anc2vec" and a != "BPO":  # scored by pfresgo_esm1b/their_code/compare.sh
                return PF / f"their_code/eval/s13/profuse/{a}"
            return PF / f"go_reps/eval/s13/{r}"
        return PF / ("eval/s13/seeds" if rep == "anc2vec" else "go_reps_5seed/eval/s13/seeds") / r
    return d


def pfresgo_min50(a, s):
    return PF / f"min50/eval/s13/pfresgo_esm1b_{a.lower()}_min50_seed{s}"


def latentfusion(rep):
    return lambda a, s: LF / f"go_protein_go_fusion_{rep}_bce_{a.lower()}_seed{s}"


NEW = {  # method -> {benchmark: (aspect, seed) -> eval dir with {All,subset_seq_30}/metrics_best.csv}
    "SPROF-GO (ESM)": {b: sprof(b, False) for b in BENCHES},
    "SPROF-GO (ESM) + diffusion": {b: sprof(b, True) for b in BENCHES},
    "PFresGO (ESM, anc2vec)": {"profuse-cafa5-min10": pfresgo("anc2vec"), "profuse-cafa5-min50": pfresgo_min50},
    "PFresGO (ESM, SBERT)": {"profuse-cafa5-min10": pfresgo("sbert")},
    "PFresGO (ESM, learnt index)": {"profuse-cafa5-min10": pfresgo("index")},
    "LatentFusion (ESM, anc2vec)": {"profuse-cafa5-min10": latentfusion("anc2vec")},
    "LatentFusion (ESM, SBERT)": {"profuse-cafa5-min10": latentfusion("sbert")},
    "LatentFusion (ESM, learnt index)": {"profuse-cafa5-min10": latentfusion("precomputed")},
}
ASPECTS, VIEWS, METRICS = ("BPO", "CCO", "MFO"), ("All", "Low-hom"), ("f_w", "s_w", "aupr_w")
COLS = [(a, v, m) for a in ASPECTS for v in VIEWS for m in METRICS]

pc = pd.read_csv(O / "baselines_lowhom/per_cell.csv")
pc = pc[pc["gt"] == "unres"].set_index(["bench", "method", "aspect", "view"])


def values(bench, method, aspect, view, metric):
    """(mean, sd); sd is None for the single-run baselines."""
    if method in BASELINES:
        return float(pc.loc[(bench, method, aspect, view), metric]), None
    xs = []
    for s in SEEDS:
        p = NEW[method][bench](aspect, s) / ("All" if view == "All" else "subset_seq_30") / "metrics_best.csv"
        if not p.exists():
            raise SystemExit(f"missing seed score: {p}")
        xs.append(float(pd.read_csv(p).set_index("best_metric").loc[metric, metric]))
    return float(np.mean(xs)), float(np.std(xs, ddof=1))


def num(v, metric):
    return f"{v:.3f}" if metric == "s_w" else f"{v:.3f}".lstrip("0")


blocks = {}
for bench in BENCHES:
    methods = list(BASELINES) + [m for m in NEW if bench in NEW[m]]
    vals = {m: [values(bench, m, *c) for c in COLS] for m in methods}
    best = []
    for j, (_, _, metric) in enumerate(COLS):
        col = [round(vals[m][j][0], 3) for m in methods]
        best.append(min(col) if metric == "s_w" else max(col))
    blocks[bench] = (methods, vals, best)

# markdown
head = "| Benchmark | Method | " + " | ".join(f"{a} {v} {dict(f_w='Fmax,w', s_w='Smin,w', aupr_w='AUPR,w')[m]}" for a, v, m in COLS) + " |"
md = [head, "|---" * (len(COLS) + 2) + "|"]
for bench, (methods, vals, best) in blocks.items():
    for i, m in enumerate(methods):
        cells = []
        for j, ((_, _, metric), (mu, sd)) in enumerate(zip(COLS, vals[m])):
            s = f"**{num(mu, metric)}**" if round(mu, 3) == best[j] else num(mu, metric)
            cells.append(s if sd is None else f"{s} ± {num(sd, metric)}")
        md.append(f"| {bench if i == 0 else ''} | {m} | " + " | ".join(cells) + " |")
(OUT / "table_s13_cafa5_new_methods_seeds.md").write_text("\n".join(md) + "\n")

# LaTeX rows: mean with the sd as a subscript, best mean per column and benchmark in bold
rows = []
for k, (bench, (methods, vals, best)) in enumerate(blocks.items()):
    if k:
        rows.append(r"\midrule")
    for i, m in enumerate(methods):
        cells = []
        for j, ((_, _, metric), (mu, sd)) in enumerate(zip(COLS, vals[m])):
            s = rf"\textbf{{{num(mu, metric)}}}" if round(mu, 3) == best[j] else num(mu, metric)
            cells.append(s if sd is None else rf"{s}$_{{\pm {num(sd, metric)}}}$")
        lead = rf"\multirow{{{len(methods)}}}{{*}}{{{bench}}}" if i == 0 else ""
        rows.append(f"{lead} & {m} & " + " & ".join(cells) + r" \\")
(OUT / "table_s13_cafa5_new_methods_seeds_rows.tex").write_text("\n".join(rows) + "\n")

header = r"""% OUP version of experiments/sequence/weighted.tex (profuse-cafa5 blocks) with SPROF-GO, PFresGO and LatentFusion
% added as mean +- sd over five seeds; generated by outputs/s13_new_methods/make_table_seeds.py

\begin{table*}[p]
\centering
\scriptsize
\setlength{\tabcolsep}{3pt}
\renewcommand{\arraystretch}{1.08}\caption{Weighted performance on profuse-cafa5 of the sequence baselines of Table~\ref{tab:seq_full_weighted_results}, SPROF-GO, PFresGO, and LatentFusion, across ontology aspects and low-homology subsets. We report $F_{\max,w}$, $S_{\min,w}$, and AUPR$_w$. Higher is better for $F_{\max,w}$ and AUPR$_w$; lower is better for $S_{\min,w}$. Scores are computed against the full (unrestricted) test annotations of each benchmark, including terms outside the training label space. SPROF-GO, PFresGO, and LatentFusion are trained with five seeds; we report the mean over seeds with the standard deviation as a subscript, each seed scored separately. Baseline rows are as in Table~\ref{tab:seq_full_weighted_results}. SPROF-GO and PFresGO use ESM-1b residue embeddings. ``+ diffusion'' applies SPROF-GO's homology-based label diffusion (training and validation proteins as reference) to each seed's predictions. PFresGO uses anc2vec, SBERT, or learnt-index GO term embeddings as decoder queries. LatentFusion projects mean-pooled ESM-1b protein embeddings and the GO term embeddings into a shared space and scores them by cosine similarity; it is trained with binary cross-entropy. LatentFusion and PFresGO with SBERT or learnt-index embeddings were trained on profuse-cafa5-min10 only. The best mean per column and benchmark is in bold.}
\label{tab:seq_cafa5_new_methods_weighted_seeds}
\resizebox{\linewidth}{!}{
\begin{tabular}{llcccccccccccccccccc}
\toprule
\multirow{3}{*}{Benchmark} & \multirow{3}{*}{Method}
& \multicolumn{6}{c}{BPO}
& \multicolumn{6}{c}{CCO}
& \multicolumn{6}{c}{MFO} \\
\cmidrule(lr){3-8}\cmidrule(lr){9-14}\cmidrule(lr){15-20}
&
& \multicolumn{3}{c}{All}
& \multicolumn{3}{c}{Low-hom.}
& \multicolumn{3}{c}{All}
& \multicolumn{3}{c}{Low-hom.}
& \multicolumn{3}{c}{All}
& \multicolumn{3}{c}{Low-hom.} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}
\cmidrule(lr){9-11}\cmidrule(lr){12-14}
\cmidrule(lr){15-17}\cmidrule(lr){18-20}
&
""" + "\n".join([r"& $F_{\max,w}\uparrow$ & $S_{\min,w}\downarrow$ & AUPR$_w\uparrow$"] * 6) + r""" \\
\midrule
"""
footer = r"""

\bottomrule
\end{tabular}
}
\end{table*}
"""
(OUT / "table_s13_cafa5_new_methods_seeds.tex").write_text(header + "\n".join(rows) + footer)
print("\n".join(md))
