"""LaTeX AUPR_t tables (mean±SD over 5 seeds) per training-frequency, depth and IA bin for LatentFusion and
PFresGO with each GO-label representation, BCE only, in the layout of
experiments/scripts/render_go_term_slice_tables.py, with alignment-baseline, ProteinCNN and SPROF-GO rows.

Input: slices_auprt_5seed.csv from slice_tables_5seed.py (per-seed AUPR_t; LatentFusion = clean-store rerun
outputs/latentfusion_clean/results_slices, BCE, seeds 1-5; PFresGO = go_reps/slices seed 1 and
go_reps_5seed/slices seeds 2-5). The PFresGO 5-seed-ensemble rows of that CSV are not used. Alignment and
SPROF-GO (seeds 1-5, ± diffusion) slices are read from outputs/s13_new_methods/sprof_alignment_slices.
Writes go_<prop>_auprt_lf_pfresgo_table.tex next to this script.
Run from the repo root: python outputs/pfresgo_esm1b/go_reps_5seed/render_slice_tables_5seed.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, "/cta/users/guludogan/profuse-pfresgo/experiments/scripts")
from render_go_term_slice_tables import EXTRA_BINS, TABLES, omitted_note, read_auprt, slice_dir  # noqa: E402

ROOT = Path("/cta/users/guludogan/profuse")
G = ROOT / "outputs/pfresgo_esm1b/go_reps_5seed"
TERMS = ROOT / "results_go_trainfreq/tables"  # evaluable terms per bin (same profuse-cafa5-l-min10 test GT)
# ProteinCNN: the Table S13 baseline runs (one model per aspect), sliced by outputs/s13_new_methods/proteincnn_slices
PCNN = ROOT / "outputs/s13_new_methods/proteincnn_slices"
PCNN_ROWS = [("One-Hot", "proteincnn_onehot"), ("ESM", "proteincnn_esm")]
# Alignment baselines (the Table S13 files) and SPROF-GO (v2_random seeds 1-5, without/with label diffusion), sliced
# by outputs/s13_new_methods/sprof_alignment_slices
SA = ROOT / "outputs/s13_new_methods/sprof_alignment_slices"
ALIGN_ROWS = [("BLASTp", "blastp"), ("DIAMOND", "diamond"), ("MMseqs2", "mmseqs2")]
SPROF_ROWS = [("ESM", "sprof_go"), ("+ diffusion", "sprof_go_diffusion")]
SEEDS = range(1, 6)
SINGLE = [("Alignment", SA, ALIGN_ROWS), ("ProteinCNN", PCNN, PCNN_ROWS)]  # one run per aspect
ASPECTS = ["BPO", "CCO", "MFO"]
MODELS = ["LatentFusion", "PFresGO"]
REPS = ["anc2vec", "Index", "SBERT"]

_COMMON = (r"LatentFusion and PFresGO are trained with binary cross-entropy; LatentFusion uses per-protein mean ESM-1b "
           r"embeddings and PFresGO ESM-1b residue embeddings. The alignment baselines, ProteinCNN and SPROF-GO have no "
           r"GO term embeddings; their rows give the alignment tool or the protein input (one-hot or ESM-1b residue "
           r"embeddings). SPROF-GO is trained with its hierarchy-aware MCLoss; ``+ diffusion'' applies its "
           r"homology-based label diffusion (training and validation proteins as reference) to each run's predictions. "
           r"Alignment and ProteinCNN rows are single runs. AUPR$_t$ is averaged over terms with at least one "
           r"positive in the test set; \#terms gives their number per bin. Bold marks the best value in each column.")
_HEAD = r"AUPR$_t$ (mean$\pm$SD over 5 training runs) across {what} for the alignment baselines, ProteinCNN, SPROF-GO, and LatentFusion and PFresGO with each GO-label representation on \texttt{{profuse-cafa5-min10}}. "
CAPTIONS = {
    "frequency": (_HEAD.format(what="training-frequency bins") + r"Training frequency is the number of training "
                  r"proteins annotated with the term after propagation. " + _COMMON, "tab:go_train_frequency_auprt_lf_pfresgo"),
    "depth": (_HEAD.format(what="GO depth bins") + r"Depth is the shortest path from the sub-ontology root; terms at "
              r"depth $\geq$10 are omitted ({omitted}). " + _COMMON, "tab:go_depth_auprt_lf_pfresgo"),
    "ia": (_HEAD.format(what="information accretion (IA) bins") + r"IA values are those used for the weighted "
           r"metrics (CAFA5 IA file). " + _COMMON, "tab:go_ia_auprt_lf_pfresgo"),
}

long = pd.read_csv(G / "slices_auprt_5seed.csv", dtype={"seed": str})
long = long[long.seed != "mean"]
stats = long.groupby(["model", "rep", "aspect", "prop", "bin"]).aupr_t.agg(["mean", "std", "count"])
assert (stats["count"] == 5).all()


def cell(m, s):
    return f"{m:.3f}".lstrip("0") + r"$\pm$" + f"{s:.3f}".lstrip("0")


for prop, (_, bins) in TABLES.items():
    labels = [b for *_, b in bins]
    cols = [(a, b) for a in ASPECTS for b in labels]

    def sliced(run_dir, a, lo, hi):
        return read_auprt(slice_dir(run_dir / "test" / a.lower(), prop, lo, hi) / "metrics_best.csv")

    # (model, [(row label, {(aspect, bin): (mean, sd or None)})]) in table order
    blocks = [(model, [(name, {(a, b): (sliced(root / d, a, lo, hi), None) for a in ASPECTS for lo, hi, b in bins})
                       for name, d in rows]) for model, root, rows in SINGLE]
    seeded = {(name, a, b): pd.Series([sliced(SA / f"{d}_seed{s}", a, lo, hi) for s in SEEDS])
              for name, d in SPROF_ROWS for a in ASPECTS for lo, hi, b in bins}
    blocks.append(("SPROF-GO", [(name, {c: (seeded[(name, *c)].mean(), seeded[(name, *c)].std()) for c in cols})
                                for name, _ in SPROF_ROWS]))
    blocks += [(model, [(rep, {(a, b): tuple(stats.loc[(model, rep, a, prop, b), ["mean", "std"]]) for a, b in cols})
                        for rep in REPS]) for model in MODELS]
    best = {c: max(round(v[c][0], 3) for _, rows in blocks for _, v in rows) for c in cols}
    counts = pd.read_csv(TERMS / f"go_{prop}_terms.csv")
    k = len(bins)
    lines = [
        "% Generated by outputs/pfresgo_esm1b/go_reps_5seed/render_slice_tables_5seed.py from slices_auprt_5seed.csv "
        "(LatentFusion: outputs/latentfusion_clean/results_slices, BCE, seeds 1-5; PFresGO: go_reps/slices seed 1, "
        "go_reps_5seed/slices seeds 2-5; alignment, SPROF-GO: outputs/s13_new_methods/sprof_alignment_slices; "
        "ProteinCNN: outputs/s13_new_methods/proteincnn_slices)",
        "% Requires booktabs and multirow.",
        r"\begin{table*}[t]",
        r"\centering",
    ]
    caption, label = CAPTIONS[prop]
    if "{omitted}" in caption:
        caption = caption.replace("{omitted}", omitted_note(counts, EXTRA_BINS[prop][0][2]))
    lines += [rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\small",
              rf"\begin{{tabular}}{{ll*{{{k * len(ASPECTS)}}}{{c}}}}", r"\toprule",
              " & & " + " & ".join(rf"\multicolumn{{{k}}}{{c}}{{{a}}}" for a in ASPECTS) + r" \\",
              " ".join(rf"\cmidrule(lr){{{3 + i * k}-{2 + (i + 1) * k}}}" for i in range(len(ASPECTS))),
              "Model & GO emb. & " + " & ".join(b.replace("–", "--") for _ in ASPECTS for b in labels) + r" \\",
              r"\midrule"]
    for i, (model, rows) in enumerate(blocks):
        if i:
            lines.append(r"\midrule")
        for j, (name, v) in enumerate(rows):
            cells = []
            for c in cols:
                m, s = v[c]
                t = f"{m:.3f}".lstrip("0") if s is None else cell(m, s)
                cells.append(rf"\textbf{{{t}}}" if round(m, 3) == best[c] else t)
            first = rf"\multirow{{{len(rows)}}}{{*}}{{{model}}}" if j == 0 else ""
            lines.append(f"{first} & {name} & " + " & ".join(cells) + r" \\")
    n = [str(int(counts[(counts.aspect == a) & (counts.bin == b)].terms.iloc[0])) for a, b in cols]
    lines += [r"\midrule", r"\multicolumn{2}{l}{\#terms} & " + " & ".join(n) + r" \\",
              r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    out = G / f"go_{prop}_auprt_lf_pfresgo_table.tex"
    out.write_text("\n".join(lines) + "\n")
    print(out.read_text())
