"""General comparison on profuse-cafa5-min10, Table S13 protocol (profuse-cafa5 directory GT,
IA-weighted, All + Low-hom seq_30, th-step 0.001): homology baselines, ProteinCNN, SPROF-GO-ESM1b,
PFresGO-ESM1b and the paper's LatentFusion GO ablation models.
Writes table_general_cafa5_min10.md (one table per aspect + the full 18-column table) and _rows.tex.
"""
from pathlib import Path

import pandas as pd

ROOT = Path("/cta/users/guludogan/profuse")
O = ROOT / "outputs/pfresgo_esm1b"
SPROF = ROOT / "outputs/sprof_go_esm1b/v2_random/eval/s13"
ASPECTS = ("BPO", "CCO", "MFO")
VIEWS = (("All", "All"), ("Low-hom", "subset_seq_30"))

pc = pd.read_csv(ROOT / "outputs/baselines_lowhom/per_cell.csv")
pc = pc[(pc["gt"] == "unres") & (pc["bench"] == "profuse-cafa5-min10")]
rows = pc[["method", "aspect", "view", "f_w", "s_w", "aupr_w"]].to_dict("records")


def pfresgo_seed1(rep, aspect):
    a = aspect.lower()
    if rep == "anc2vec":
        return (O / f"their_code/eval/s13/profuse/{aspect}") if aspect != "BPO" else (O / "go_reps/eval/s13/pfresgo_esm1b_bpo_seed1")
    return O / f"go_reps/eval/s13/pfresgo_esm1b_{rep}_{a}_seed1"


models = {  # name -> aspect -> eval dir holding {All,subset_seq_30}/metrics_best.csv
    "SPROF-GO-ESM1b (5-seed mean)": lambda a: SPROF / f"mean/{a}",
    "SPROF-GO-ESM1b (5-seed mean + diffusion)": lambda a: SPROF / f"mean_diffusion/{a}",
    "PFresGO-ESM1b, anc2vec (5-seed mean)": lambda a: O / f"eval/s13/mean/{a}",
    "PFresGO-ESM1b, anc2vec (seed 1)": lambda a: pfresgo_seed1("anc2vec", a),
    "PFresGO-ESM1b, SBERT (seed 1)": lambda a: pfresgo_seed1("sbert", a),
    "PFresGO-ESM1b, Index (seed 1)": lambda a: pfresgo_seed1("index", a),
}
for obj, obj_label in (("bce", "BCE"), ("bceclass", "BCEClass")):
    for rep, rep_label in (("anc2vec", "anc2vec"), ("sbert", "SBERT"), ("precomputed", "Index")):
        models[f"LatentFusion, {rep_label}, {obj_label} (1 run)"] = (
            lambda a, rep=rep, obj=obj: O / f"general/eval/s13/go_protein_go_fusion_{rep}_{obj}_{a.lower()}")

for name, where in models.items():
    for aspect in ASPECTS:
        for view, sub in VIEWS:
            p = where(aspect) / sub / "metrics_best.csv"
            if not p.exists():
                raise FileNotFoundError(p)
            m = pd.read_csv(p).set_index("best_metric")
            rows.append(dict(method=name, aspect=aspect, view=view, f_w=m.loc["f_w", "f_w"],
                             s_w=m.loc["s_w", "s_w"], aupr_w=m.loc["aupr_w", "aupr_w"]))
df = pd.DataFrame(rows)
order = ["BLASTp", "DIAMOND", "MMseqs2", "ProteinCNN (One-Hot)", "ProteinCNN (ESM)", *models]
t = df.pivot_table(index="method", columns=["aspect", "view"], values=["f_w", "s_w", "aupr_w"])
t = t.reorder_levels([1, 2, 0], axis=1).reindex(order)
lab = dict(f_w="Fmax,w", s_w="Smin,w", aupr_w="AUPR,w")
fmt = lambda metric, v: f"{v:.3f}" if metric == "s_w" else f"{v:.3f}".lstrip("0")


def render(cols, bold=True):
    best = {c: (t[c].min() if c[2] == "s_w" else t[c].max()) for c in cols}
    out = ["| Method | " + " | ".join(f"{v} {lab[m]}" if len({a for a, *_ in cols}) == 1 else f"{a} {v} {lab[m]}"
                                      for a, v, m in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for n in t.index:
        cells = []
        for c in cols:
            s = fmt(c[2], t.loc[n, c])
            cells.append(f"**{s}**" if bold and t.loc[n, c] == best[c] else s)
        out.append(f"| {n} | " + " | ".join(cells) + " |")
    return out


md = ["# profuse-cafa5-min10: general comparison (Table S13 protocol)", "",
      "Unrestricted GT from the profuse-cafa5 directory (446 MFO / 474 BPO / 461 CCO test proteins), IA-weighted; "
      "Low-hom = seq_30 subset (39 MFO / 52 BPO / 51 CCO proteins). Best per column in bold (Smin: lowest). "
      "Rows mix 5-seed means, seed 1 and single runs, as labelled. LatentFusion rows: the paper's GO "
      "ablation runs, which read the protein-level ESM-1b store with the mean-pooling padding bug; the "
      "PFresGO and SPROF-GO rows read the clean residue store.", ""]
for aspect in ASPECTS:
    md += [f"## {aspect}", ""] + render([(aspect, v, m) for v, _ in VIEWS for m in ("f_w", "s_w", "aupr_w")]) + [""]
full = [(a, v, m) for a in ASPECTS for v, _ in VIEWS for m in ("f_w", "s_w", "aupr_w")]
md += ["## All aspects", ""] + render(full) + [""]
tex = [" & " + n + " & " + " & ".join(fmt(m, t.loc[n, (a, v, m)]) for a, v, m in full) + r" \\" for n in t.index]
(O / "general/table_general_cafa5_min10.md").write_text("\n".join(md) + "\n")
(O / "general/table_general_cafa5_min10_rows.tex").write_text("\n".join(tex) + "\n")
print("\n".join(md))
