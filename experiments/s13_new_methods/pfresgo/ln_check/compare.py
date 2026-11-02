"""PFresGO-ESM1b (anc2vec) with vs without the residue-input LayerNorm: per-seed and 5-seed-mean
Table S13 scores (profuse-cafa5-min10, unrestricted GT), seed SD and best epochs. Writes comparison.md."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

MAIN = Path("/cta/users/guludogan/profuse")
O = MAIN / "outputs/pfresgo_esm1b"
G = O / "ln_check"
ASPECTS, SEEDS = ("BPO", "MFO"), (1, 2, 3, 4, 5)
CELLS = [(v, m) for v in ("All", "Low-hom") for m in ("f_w", "aupr_w")]
NAMES = {"f_w": "Fmax,w", "aupr_w": "AUPR,w"}


def eval_dirs(variant, a):
    """Per-seed and mean eval dirs, each holding All/ and subset_seq_30/."""
    if variant == "LayerNorm":
        seeds = [G / f"eval/s13/pfresgo_esm1b_ln_{a.lower()}_seed{s}" for s in SEEDS]
        return seeds, G / f"eval/s13/pfresgo_esm1b_ln_{a.lower()}_mean"
    seed1 = O / ("go_reps/eval/s13/pfresgo_esm1b_bpo_seed1" if a == "BPO" else f"their_code/eval/s13/profuse/{a}")
    seeds = [seed1] + [O / f"eval/s13/seeds/pfresgo_esm1b_{a.lower()}_seed{s}" for s in SEEDS[1:]]
    return seeds, O / f"eval/s13/mean/{a}"


def score(d, v, m):
    p = d / ("All" if v == "All" else "subset_seq_30") / "metrics_best.csv"
    return float(pd.read_csv(p).set_index("best_metric").loc[m, m]) if p.exists() else float("nan")


ansi = re.compile(r"\x1b\[[0-9;]*m")


def epochs(variant, a, s):
    run = f"pfresgo_esm1b_{'ln_' if variant == 'LayerNorm' else ''}{a.lower()}_seed{s}"
    ck = MAIN / f"models/profuse-cafa5-l-min10/{a}/{run}/checkpoints/best_model.ckpt"
    log = (G / "logs" if variant == "LayerNorm" else O / "logs") / f"{run}.log"
    if not ck.exists() or not log.exists():
        return "–"
    best = torch.load(ck, map_location="cpu", weights_only=False, mmap=True)["epoch"] + 1
    text = ansi.sub("", log.read_text(errors="replace").replace("\r", "\n"))
    eps = {int(m[1]) for m in re.finditer(r"^Epoch (\d+): 100%", text, re.M)}
    return f"{best}/{max(eps) + 1 if eps else '?'}"


f3 = lambda x: "–" if x != x else f"{x:.3f}".lstrip("0")
out = []
for a in ASPECTS:
    out += [f"## {a}", "", "| Variant | Seed | " + " | ".join(f"{v} {NAMES[m]}" for v, m in CELLS) + " | Best epoch / trained |",
            "|---" * (len(CELLS) + 3) + "|"]
    summary = []
    for variant in ("no norm", "LayerNorm"):
        seeds, mean = eval_dirs(variant, a)
        vals = np.array([[score(d, v, m) for v, m in CELLS] for d in seeds])
        for s, row in zip(SEEDS, vals):
            out.append(f"| {variant} | {s} | " + " | ".join(map(f3, row)) + f" | {epochs(variant, a, s)} |")
        summary.append(f"| {variant} | seed mean ± SD | " + " | ".join(
            f"{f3(np.nanmean(c))} ± {f3(np.nanstd(c, ddof=1))}" for c in vals.T) + " | |")
        summary.append(f"| {variant} | 5-seed ensemble | " + " | ".join(f3(score(mean, v, m)) for v, m in CELLS) + " | |")
    out += summary + [""]
(G / "comparison.md").write_text("\n".join(out))
print("\n".join(out))
