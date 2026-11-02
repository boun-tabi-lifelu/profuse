"""Table S13 (profuse-cafa5-min10 block) with SPROF-GO-ESM1b rows added.

Baseline rows: outputs/baselines_lowhom/per_cell.csv (the source of S13 as printed).
Ours: outputs/sprof_go_esm1b/eval/s13/<method>/<ASPECT>/{All,subset_seq_30}/metrics_best.csv,
scored with the same protocol (profuse-cafa5 directory GT, IA-weighted, seq_30 low-hom).
"""
from pathlib import Path
import pandas as pd

ROOT = Path("/cta/users/guludogan/profuse")
OUT = ROOT / "outputs/sprof_go_esm1b/v2_random"
V1 = ROOT / "outputs/sprof_go_esm1b"  # first run: offset-sampler chunk order (correlated batches)
pc = pd.read_csv(ROOT / "outputs/baselines_lowhom/per_cell.csv")
pc = pc[(pc["gt"] == "unres") & (pc["bench"] == "profuse-cafa5-min10")]
rows = pc[["method", "aspect", "view", "f_w", "s_w", "aupr_w"]].to_dict("records")
ours = {(V1, "mean"): "SPROF-GO-ESM1b, chunk order (5-seed mean)",
        (V1, "mean_diffusion"): "SPROF-GO-ESM1b, chunk order (5-seed mean + diffusion)",
        (OUT, "mean"): "SPROF-GO-ESM1b (5-seed mean)",
        (OUT, "mean_diffusion"): "SPROF-GO-ESM1b (5-seed mean + diffusion)"}
for (base, key), name in ours.items():
    for aspect in ("BPO", "CCO", "MFO"):
        for view, sub in (("All", "All"), ("Low-hom", "subset_seq_30")):
            p = base / f"eval/s13/{key}/{aspect}/{sub}/metrics_best.csv"
            if not p.exists():
                continue
            m = pd.read_csv(p).set_index("best_metric")
            rows.append(dict(method=name, aspect=aspect, view=view, f_w=m.loc["f_w", "f_w"],
                             s_w=m.loc["s_w", "s_w"], aupr_w=m.loc["aupr_w", "aupr_w"]))
df = pd.DataFrame(rows)
order = ["BLASTp", "DIAMOND", "MMseqs2", "ProteinCNN (One-Hot)", "ProteinCNN (ESM)", *ours.values()]
cols = [(a, v, m) for a in ("BPO", "CCO", "MFO") for v in ("All", "Low-hom") for m in ("f_w", "s_w", "aupr_w")]
t = df.pivot_table(index="method", columns=["aspect", "view"], values=["f_w", "s_w", "aupr_w"])
t = t.reorder_levels([1, 2, 0], axis=1).reindex(columns=pd.MultiIndex.from_tuples(cols))
t = t.reindex([m for m in order if m in t.index])

fmt = lambda metric, v: "–" if pd.isna(v) else (f"{v:.3f}" if metric == "s_w" else f"{v:.3f}".lstrip("0"))
head = "| Method | " + " | ".join(f"{a} {v} {dict(f_w='Fmax,w', s_w='Smin,w', aupr_w='AUPR,w')[m]}" for a, v, m in cols) + " |"
md = [head, "|---" * (len(cols) + 1) + "|"]
md += ["| " + name + " | " + " | ".join(fmt(m, t.loc[name, (a, v, m)]) for a, v, m in cols) + " |" for name in t.index]
tex = [" & " + name + " & " + " & ".join(fmt(m, t.loc[name, (a, v, m)]) for a, v, m in cols) + r" \\" for name in t.index]
(OUT / "table_s13_cafa5_min10.md").write_text("\n".join(md) + "\n")
(OUT / "table_s13_cafa5_min10_rows.tex").write_text("\n".join(tex) + "\n")
print("\n".join(md))


# --------------------------------------------------------------------------- #
# Training summary: best epoch (from best_model.ckpt), epochs trained, stop reason,
# validation metrics at the best epoch (from the end-of-epoch progress line).
# --------------------------------------------------------------------------- #
import re
import torch

ANSI = re.compile(r"\x1b\[[0-9;]*m")
EPOCH_END = re.compile(r"^Epoch (\d+): 100%.*?val_loss=([0-9.]+), val_fmax=([0-9.]+).*?val_smin=([0-9.]+).*?val_aupr_macro=([0-9.]+)")
summary = []
for aspect in ("BPO", "CCO", "MFO"):
    for seed in range(1, 6):
        run = f"sprof_go_esm1b_rand_{aspect.lower()}_seed{seed}"
        ckpt = ROOT / f"models/profuse-cafa5-l-min10/{aspect}/{run}/checkpoints/best_model.ckpt"
        log = OUT / f"logs/{run}.log"
        if not log.exists():
            continue
        text = ANSI.sub("", log.read_text(errors="replace").replace("\r", "\n"))
        per_epoch = {int(m[1]): m.groups()[1:] for m in map(EPOCH_END.match, text.splitlines()) if m}
        best = torch.load(ckpt, map_location="cpu", weights_only=False)["epoch"] if ckpt.exists() else None
        if "Signaling Trainer to stop" in text:
            stop = "early stopping"
        elif re.search(r"max_epochs=\d+` reached", text):
            stop = "max epochs"
        else:
            stop = "running" if not (ROOT / f"models/profuse-cafa5-l-min10/{aspect}/{run}/.done").exists() else "finished"
        vl, vf, vs, va = per_epoch.get(best, (None,) * 4)
        summary.append(dict(aspect=aspect, seed=seed, epochs_trained=max(per_epoch) + 1 if per_epoch else 0,
                            best_epoch=None if best is None else best + 1, stop=stop,
                            val_loss=vl, val_fmax=vf, val_smin=vs, val_aupr_macro=va))
s = pd.DataFrame(summary, columns=["aspect", "seed", "epochs_trained", "best_epoch", "stop", "val_loss", "val_fmax", "val_smin", "val_aupr_macro"])
s["best_epoch"] = s["best_epoch"].astype("Int64")
s.to_csv(OUT / "training_summary.csv", index=False)
s = s.astype(object).where(s.notna(), "–")
md = ["| Aspect | Seed | Epochs trained | Best epoch | Stop | val_loss | val_fmax | val_smin | val_aupr_macro |",
      "|---|---|---|---|---|---|---|---|---|"]
md += [f"| {r.aspect} | {r.seed} | {r.epochs_trained} | {r.best_epoch} | {r.stop} | {r.val_loss} | {r.val_fmax} | {r.val_smin} | {r.val_aupr_macro} |"
       for r in s.itertuples()]
(OUT / "training_summary.md").write_text(
    "Epochs are counted from 1. Validation metrics are the training-time monitors at the best epoch "
    "(val split, unweighted, label space of profuse-cafa5-l-min10).\n\n" + "\n".join(md) + "\n")
print("\n" + "\n".join(md))
