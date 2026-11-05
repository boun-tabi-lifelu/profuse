#!/usr/bin/env python
"""Collect the DeepGOPlus-ensemble evaluations into results.csv files and print a summary.

Reads <root>/<run>/dgp_eval/<gt>/<ASPECT>.json and
<root>/<run>/profuse_eval/<gt>/<setting>/<ASPECT>/metrics_best.csv (written by
run_deepgoplus_ensemble.sh) and writes <root>/<run>/results.csv with the columns of
eval_matrix.py, so make_report.py can render them next to the single models.
"""

import json
from pathlib import Path

import click as ck
import pandas as pd

ASPECTS = ["MFO", "BPO", "CCO"]
RUNS = [
    "E0_dgp_released_hits", "E1_dgp_diamond_rerun", "E2_unrestricted_diamond_M4r",
    "E3_unrestricted_diamond_C1", "D0_diamondscore_dgplabels_released",
    "D1_diamondscore_dgplabels_rerun", "D2_diamondscore_unrestricted",
]


def dgp_rows(run_dir: Path):
    for p in sorted(run_dir.glob("dgp_eval/*/*.json")):
        r = json.loads(p.read_text())
        yield dict(model=run_dir.name, evaluator="dgp", setting="paper", gt=p.parent.name,
                   aspect=p.stem, fmax=r["fmax"], tau=r["tmax"], precision=r["precision_at_fmax"],
                   recall=r["recall_at_fmax"], smin=r["smin"], aupr=r["aupr"],
                   n_gt=r["n_gt_proteins"], n_pred=r["n_pred_proteins_at_fmax"])


def profuse_rows(run_dir: Path):
    for best in sorted(run_dir.glob("profuse_eval/*/*/*/metrics_best.csv")):
        aspect, setting, gt = best.parent.name, best.parent.parent.name, best.parent.parent.parent.name
        m = pd.read_csv(best)
        m = m[m.ns == aspect] if "ns" in m.columns else m
        f = m[m.best_metric == "f"].iloc[0]
        s = m[m.best_metric == "s_w"].iloc[0]
        n_gt = None
        for line in open(best.parent / "eval.log"):
            if f"GT[{aspect}]: proteins=" in line:
                n_gt = int(line.split("proteins=")[1].split(",")[0])
        yield dict(model=run_dir.name, evaluator="profuse", setting=setting, gt=gt, aspect=aspect,
                   fmax=f["f"], tau=f["tau"], precision=f["pr"], recall=f["rc"], smin=s["s_w"],
                   aupr=f["aupr"], n_gt=n_gt, n_pred=f["n"])


@ck.command()
@ck.option("--root", required=True, type=ck.Path(path_type=Path))
def main(root):
    summary = []
    for run in RUNS:
        run_dir = root / run
        if not run_dir.exists():
            continue
        rows = list(dgp_rows(run_dir)) + list(profuse_rows(run_dir))
        if not rows:
            continue
        df = pd.DataFrame(rows).sort_values(["evaluator", "setting", "gt", "aspect"])
        df.to_csv(run_dir / "results.csv", index=False)
        summary.append(df)
    if not summary:
        print("no results yet")
        return
    df = pd.concat(summary)
    df["cell"] = df["evaluator"] + "/" + df["setting"] + "/" + df["gt"]
    wide = df.pivot_table(index=["model", "cell"], columns="aspect", values="fmax")
    print(wide.reindex(columns=ASPECTS).round(4).to_string())


if __name__ == "__main__":
    main()
