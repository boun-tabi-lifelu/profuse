"""PFresGO-ESM1b GO representations (seed 1): anc2vec vs SBERT vs learnt index, Table S13 protocol."""
import re
from pathlib import Path

import pandas as pd
import torch

ROOT = Path("/cta/users/guludogan/profuse")
O = ROOT / "outputs/pfresgo_esm1b"
G = O / "go_reps"
ASPECTS = ("BPO", "CCO", "MFO")


def eval_dir(rep, aspect):
    if rep == "anc2vec" and aspect != "BPO":  # scored for the replication check
        return O / f"their_code/eval/s13/profuse/{aspect}"
    run = f"pfresgo_esm1b_{aspect.lower()}_seed1" if rep == "anc2vec" else f"pfresgo_esm1b_{rep}_{aspect.lower()}_seed1"
    return G / f"eval/s13/{run}"


names = {"anc2vec": "anc2vec (frozen)", "sbert": "SBERT (frozen)", "index": "learnt index"}
rows = []
for rep, name in names.items():
    for aspect in ASPECTS:
        for view, sub in (("All", "All"), ("Low-hom", "subset_seq_30")):
            p = eval_dir(rep, aspect) / sub / "metrics_best.csv"
            if p.exists():
                m = pd.read_csv(p).set_index("best_metric")
                rows.append(dict(method=f"PFresGO-ESM1b, {name}, seed 1", aspect=aspect, view=view,
                                 f_w=m.loc["f_w", "f_w"], s_w=m.loc["s_w", "s_w"], aupr_w=m.loc["aupr_w", "aupr_w"]))
for aspect in ASPECTS:  # reference: anc2vec 5-seed mean
    for view, sub in (("All", "All"), ("Low-hom", "subset_seq_30")):
        p = O / f"eval/s13/mean/{aspect}/{sub}/metrics_best.csv"
        if p.exists():
            m = pd.read_csv(p).set_index("best_metric")
            rows.append(dict(method="PFresGO-ESM1b, anc2vec, 5-seed mean (reference)", aspect=aspect, view=view,
                             f_w=m.loc["f_w", "f_w"], s_w=m.loc["s_w", "s_w"], aupr_w=m.loc["aupr_w", "aupr_w"]))
df = pd.DataFrame(rows)
cols = [(a, v, m) for a in ASPECTS for v in ("All", "Low-hom") for m in ("f_w", "s_w", "aupr_w")]
t = df.pivot_table(index="method", columns=["aspect", "view"], values=["f_w", "s_w", "aupr_w"])
t = t.reorder_levels([1, 2, 0], axis=1).reindex(columns=pd.MultiIndex.from_tuples(cols))
order = [f"PFresGO-ESM1b, {n}, seed 1" for n in names.values()] + ["PFresGO-ESM1b, anc2vec, 5-seed mean (reference)"]
t = t.reindex([m for m in order if m in t.index])
fmt = lambda metric, v: "–" if pd.isna(v) else (f"{v:.3f}" if metric == "s_w" else f"{v:.3f}".lstrip("0"))
lab = dict(f_w="Fmax,w", s_w="Smin,w", aupr_w="AUPR,w")
md = ["| Method | " + " | ".join(f"{a} {v} {lab[m]}" for a, v, m in cols) + " |", "|---" * (len(cols) + 1) + "|"]
md += ["| " + n + " | " + " | ".join(fmt(m, t.loc[n, (a, v, m)]) for a, v, m in cols) + " |" for n in t.index]
tex = [" & " + n + " & " + " & ".join(fmt(m, t.loc[n, (a, v, m)]) for a, v, m in cols) + r" \\" for n in t.index]

# training summary (best epoch from the checkpoint, val metrics at that epoch from the progress line)
ANSI = re.compile(r"\x1b\[[0-9;]*m")
EPOCH_END = re.compile(r"^Epoch (\d+): 100%.*?val_loss=([0-9.]+), val_fmax=([0-9.]+)")
summary = ["", "| Aspect | GO representation | Epochs trained | Best epoch | val_loss | val_fmax |", "|---|---|---|---|---|---|"]
for aspect in ASPECTS:
    for rep, name in names.items():
        run = f"pfresgo_esm1b_{aspect.lower()}_seed1" if rep == "anc2vec" else f"pfresgo_esm1b_{rep}_{aspect.lower()}_seed1"
        log = (O / "logs" if rep == "anc2vec" else G / "logs") / f"{run}.log"
        ckpt = ROOT / f"models/profuse-cafa5-l-min10/{aspect}/{run}/checkpoints/best_model.ckpt"
        if not log.exists():
            continue
        text = ANSI.sub("", log.read_text(errors="replace").replace("\r", "\n"))
        per_epoch = {int(m[1]): m.groups()[1:] for m in map(EPOCH_END.match, text.splitlines()) if m}
        best = torch.load(ckpt, map_location="cpu", weights_only=False)["epoch"] if ckpt.exists() else None
        vl, vf = per_epoch.get(best, ("–", "–"))
        summary.append(f"| {aspect} | {name} | {max(per_epoch) + 1 if per_epoch else 0} | "
                       f"{'–' if best is None else best + 1} | {vl} | {vf} |")
(G / "table_go_reps_seed1.md").write_text("\n".join(md + summary) + "\n")
(G / "table_go_reps_seed1_rows.tex").write_text("\n".join(tex) + "\n")
print("\n".join(md + summary))
