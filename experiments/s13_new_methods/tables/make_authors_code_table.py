"""Authors'-code check: the SPROF-GO and PFresGO code on profuse-cafa5-min10 against our ports (AttnPoolMLP,
CrossAttnFusion), all scored with the S13-as-printed protocol on the full test sets.
Ours: five seeds, paths as in make_table_seeds.py. Authors: seed 1 from each their_code/compare.sh, seeds 2-5 from
sprof_go_esm1b/their_code/run_seeds_gpu0.sh and pfresgo_esm1b/their_code/run_seeds.sh. An aspect whose five authors'
seeds are not all scored shows seed 1 only, marked with a dagger.
Writes table_authors_code_check.{md,tex,csv} next to this script.
"""
from pathlib import Path

import numpy as np
import pandas as pd

O = Path("/cta/users/guludogan/profuse/outputs")
OUT = Path(__file__).resolve().parent
SP, PF = O / "sprof_go_esm1b", O / "pfresgo_esm1b"
SEEDS = (1, 2, 3, 4, 5)
METRICS = ("f_w", "s_w", "aupr_w")


def sprof(diffusion):
    sfx = "_diffusion" if diffusion else ""
    ours = lambda a, s: SP / (f"their_code/eval/ours{sfx}/{a}" if s == 1 else f"v2_random/eval/s13/seed{s}{sfx}/{a}")
    theirs = lambda a, s: SP / (f"their_code/eval/theirs{sfx}/{a}" if s == 1 else f"their_code/eval/theirs_seed{s}{sfx}/{a}")
    return ours, theirs


def pfresgo():
    ours = lambda a, s: PF / (f"their_code/eval/s13/profuse/{a}" if s == 1 else f"eval/s13/seeds/pfresgo_esm1b_{a.lower()}_seed{s}")
    theirs = lambda a, s: PF / (f"their_code/eval/s13/theirs/{a}" if s == 1 else f"their_code/eval/s13/theirs_seed{s}/{a}")
    return ours, theirs


MODELS = [  # (name, aspects, (ours(aspect, seed), theirs(aspect, seed)))
    ("AttnPoolMLP (ESM)", ("BPO", "CCO", "MFO"), sprof(False)),
    ("AttnPoolMLP (ESM) + diffusion", ("BPO", "CCO", "MFO"), sprof(True)),
    ("CrossAttnFusion (ESM, anc2vec)", ("CCO", "MFO"), pfresgo()),
]


def scored(d):
    return d is not None and (d / "All/metrics_best.csv").exists()


def read(d, metric):
    return float(pd.read_csv(d / "All/metrics_best.csv").set_index("best_metric").loc[metric, metric])


def num(v, metric):
    return f"{v:.3f}" if metric == "s_w" else f"{v:.3f}".lstrip("0")


def cell(xs, metric, tex):
    if len(xs) == 1:
        return num(xs[0], metric) + ("$^\\dagger$" if tex else "†")
    m, sd = num(np.mean(xs), metric), num(np.std(xs, ddof=1), metric)
    return f"{m}$_{{\\pm {sd}}}$" if tex else f"{m} ± {sd}"


rows, md, tex = [], [], []
md += ["| Model | Aspect | " + " | ".join(f"{m} ours | {m} authors" for m in METRICS) + " |", "|" + "---|" * (2 + 2 * len(METRICS))]
for name, aspects, (ours, theirs) in MODELS:
    for i, a in enumerate(aspects):
        theirs_dirs = [theirs(a, s) for s in SEEDS]
        if not all(scored(d) for d in theirs_dirs):
            theirs_dirs = theirs_dirs[:1]
        r = dict(model=name, aspect=a, n_authors=len(theirs_dirs))
        md_cells, tex_cells = [], []
        for m in METRICS:
            o = [read(ours(a, s), m) for s in SEEDS]
            t = [read(d, m) for d in theirs_dirs]
            r |= {f"{m}_ours_mean": np.mean(o), f"{m}_ours_sd": np.std(o, ddof=1), f"{m}_ours_lo": min(o), f"{m}_ours_hi": max(o),
                  f"{m}_authors_mean": np.mean(t), f"{m}_authors_sd": np.std(t, ddof=1) if len(t) > 1 else np.nan,
                  f"{m}_authors_lo": min(t), f"{m}_authors_hi": max(t)}
            md_cells += [cell(o, m, False), cell(t, m, False)]
            tex_cells += [cell(o, m, True), cell(t, m, True)]
        rows.append(r)
        md.append(f"| {name} | {a} | " + " | ".join(md_cells) + " |")
        first = f"\\multirow{{{len(aspects)}}}{{*}}{{{name}}}" if i == 0 else ""
        tex.append(f"{first} & {a} & " + " & ".join(tex_cells) + " \\\\")
    tex.append("\\midrule")
tex[-1] = "\\bottomrule"

pd.DataFrame(rows).round(4).to_csv(OUT / "table_authors_code_check.csv", index=False)
(OUT / "table_authors_code_check.md").write_text("\n".join(md) + "\n")
header = r"""\begin{table*}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{4pt}
\caption{Our implementations against the authors' code on profuse-cafa5-min10. ``Ours'' is the mean over five seeds with the standard deviation as a subscript, each seed scored separately. ``Authors'' is the same for five seeds of the authors' code, adapted only to our data and configuration (Supplementary Section~\ref{sec:authors_code_check}).DAGGER_NOTE The PFresGO code was not run on BPO (see text). All runs are scored on the full test sets with the protocol of Table~\ref{tab:seq_cafa5_new_methods_weighted_seeds}.}
\label{tab:authors_code_check}
\resizebox{\linewidth}{!}{
\begin{tabular}{llcccccc}
\toprule
\multirow{2}{*}{Model} & \multirow{2}{*}{Aspect}
& \multicolumn{2}{c}{$F_{\max,w}\uparrow$} & \multicolumn{2}{c}{$S_{\min,w}\downarrow$} & \multicolumn{2}{c}{AUPR$_w\uparrow$} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}
& & Ours & Authors & Ours & Authors & Ours & Authors \\
\midrule
"""
header = header.replace("DAGGER_NOTE", " $^\\dagger$ marks a single run (seed 1)." if any(r["n_authors"] == 1 for r in rows) else "")
footer = "\n\\end{tabular}\n}\n\\end{table*}\n"
(OUT / "table_authors_code_check.tex").write_text(header + "\n".join(tex) + footer)
print((OUT / "table_authors_code_check.md").read_text())
