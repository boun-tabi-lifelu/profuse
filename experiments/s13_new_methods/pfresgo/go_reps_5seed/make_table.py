"""PFresGO-ESM1b GO representations, 5-seed means, Table S13 protocol (profuse-cafa5-min10).

Writes table_go_reps_5seed.md and table_go_reps_5seed_rows.tex next to this script.
"""
import re
from pathlib import Path

import pandas as pd
import torch

MAIN = Path("/cta/users/guludogan/profuse")
O = MAIN / "outputs/pfresgo_esm1b"
G = O / "go_reps_5seed"
ASPECTS, VIEWS, METRICS = ("BPO", "CCO", "MFO"), ("All", "Low-hom"), ("f_w", "s_w", "aupr_w")
COLS = [(a, v, m) for a in ASPECTS for v in VIEWS for m in METRICS]
ROWS = {
    "PFresGO (ESM, anc2vec)": O / "eval/s13/mean",
    "PFresGO (ESM, SBERT)": G / "eval/s13/sbert_mean",
    "PFresGO (ESM, learnt index)": G / "eval/s13/index_mean",
}

pc = pd.read_csv(MAIN / "outputs/baselines_lowhom/per_cell.csv")
pc = pc[(pc["gt"] == "unres") & (pc["bench"] == "profuse-cafa5-min10") & (pc["method"] == "ProteinCNN (ESM)")]
pc = pc.set_index(["aspect", "view"])


def get(base, a, v, m):
    p = base / a / ("All" if v == "All" else "subset_seq_30") / "metrics_best.csv"
    return float(pd.read_csv(p).set_index("best_metric").loc[m, m]) if p.exists() else float("nan")


vals = {"ProteinCNN (ESM)": [float(pc.loc[(a, v), m]) for a, v, m in COLS]}
vals.update({name: [get(base, *c) for c in COLS] for name, base in ROWS.items()})
best = []
for j, (_, _, m) in enumerate(COLS):
    col = [round(x[j], 3) for x in vals.values() if x[j] == x[j]]
    best.append(min(col) if m == "s_w" else max(col))


def fmt(v, m, j, bold):
    if v != v:
        return "–"
    s = f"{v:.3f}" if m == "s_w" else f"{v:.3f}".lstrip("0")
    return bold(s) if round(v, 3) == best[j] else s


head = "| Method | " + " | ".join(f"{a} {v} {dict(f_w='Fmax,w', s_w='Smin,w', aupr_w='AUPR,w')[m]}" for a, v, m in COLS) + " |"
md = [head, "|---" * (len(COLS) + 1) + "|"]
tex = []
for name, x in vals.items():
    md.append(f"| {name} | " + " | ".join(fmt(x[j], m, j, lambda s: f"**{s}**") for j, (_, _, m) in enumerate(COLS)) + " |")
    tex.append(f" & {name} & " + " & ".join(fmt(x[j], m, j, lambda s: rf"\textbf{{{s}}}").replace("–", "--") for j, (_, _, m) in enumerate(COLS)) + r" \\")

# training summary: best epoch (checkpoint) / epochs trained (log), per representation and seed
ansi = re.compile(r"\x1b\[[0-9;]*m")
log_dirs = {"anc2vec": [O / "logs"], "sbert": [O / "go_reps/logs", G / "logs"], "index": [O / "go_reps/logs", G / "logs"]}
summary = ["", "| Aspect | GO representation | Best epoch / epochs trained, seeds 1–5 |", "|---|---|---|"]
for a in ASPECTS:
    for rep in ("anc2vec", "sbert", "index"):
        cells = []
        for seed in range(1, 6):
            run = f"pfresgo_esm1b_{a.lower()}_seed{seed}" if rep == "anc2vec" else f"pfresgo_esm1b_{rep}_{a.lower()}_seed{seed}"
            ck = MAIN / f"models/profuse-cafa5-l-min10/{a}/{run}/checkpoints/best_model.ckpt"
            log = next((d / f"{run}.log" for d in log_dirs[rep] if (d / f"{run}.log").exists()), None)
            if not ck.exists() or log is None:
                cells.append("–")
                continue
            best_ep = torch.load(ck, map_location="cpu", weights_only=False, mmap=True)["epoch"] + 1
            text = ansi.sub("", log.read_text(errors="replace").replace("\r", "\n"))
            eps = {int(m[1]) for m in re.finditer(r"^Epoch (\d+): 100%", text, re.M)}
            cells.append(f"{best_ep}/{max(eps) + 1 if eps else '?'}")
        summary.append(f"| {a} | {rep} | " + ", ".join(cells) + " |")

(G / "table_go_reps_5seed.md").write_text("\n".join(md + summary) + "\n")
(G / "table_go_reps_5seed_rows.tex").write_text("\n".join(tex) + "\n")
print("\n".join(md + summary))
