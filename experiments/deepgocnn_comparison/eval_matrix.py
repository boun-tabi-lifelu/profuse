#!/usr/bin/env python
"""Evaluate one model's test predictions under every evaluator x ground truth x setting.

Evaluators
  dgp      DeepGOPlus 2019 evaluator (deepgoplus_eval_2019.py, alpha=0)
  profuse  `profuse benchmark run`, settings:
             default   --propagate-mode fill --th-step 0.001  (profuse defaults)
             dgp_like  --propagate-mode max  --th-step 0.01   (closest to DeepGOPlus)

Ground truths (same 3,328 CAFA3 test proteins, different labels)
  dgp           DeepGOPlus test_data.pkl: all relations, cross-namespace, unrestricted
  unrestricted  is_a+part_of within namespace, no vocabulary cut (profuse `cafa3`)
  min50         unrestricted cut to the min50 training vocabulary (profuse-cafa3-l-min50)

Run with the DeepGOPlus venv python; the profuse CLI is called by absolute path.
"""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import click as ck
import pandas as pd

ROOT = Path("/cta/users/guludogan/profuse")
HERE = ROOT / "experiments" / "deepgocnn_comparison"
OUT = ROOT / "outputs" / "deepgocnn_comparison"
PROFUSE_BIN = Path.home() / "miniconda3" / "envs" / "profuse" / "bin" / "profuse"
PY = sys.executable
GO_OBO = ROOT / "data" / "benchmarks" / "cafa3" / "go.obo"
IA = ROOT / "data" / "benchmarks" / "cafa3" / "IA_computed.txt"

DGP_GT = {  # name -> (train pickle for IC, test pickle with GT annotations)
    "dgp": (ROOT / "data/external/deepgoplus/train_data.pkl",
            ROOT / "data/external/deepgoplus/test_data.pkl"),
    "unrestricted": (OUT / "data_unrestricted_dgpfmt/train_data.pkl",
                     OUT / "data_unrestricted_dgpfmt/test_data.pkl"),
    "min50": (OUT / "data_profuse_min50_dgpfmt/train_data.pkl",
              OUT / "data_profuse_min50_dgpfmt/test_data.pkl"),
}
PROFUSE_GT = {
    "dgp": OUT / "data_dgp_profusefmt",
    "unrestricted": ROOT / "data/benchmarks/cafa3",
    "min50": ROOT / "data/benchmarks/profuse-cafa3-l-min50",
}
PROFUSE_SETTINGS = {
    "default": [],
    "dgp_like": ["--propagate-mode", "max", "--th-step", "0.01"],
}
ONT = {"MFO": "mf", "BPO": "bp", "CCO": "cc"}


def run(cmd, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f:
        r = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)
    if r.returncode != 0:
        raise RuntimeError(f"failed ({r.returncode}): {' '.join(map(str, cmd))}; see {log}")


def dgp_job(model, preds_pkl, terms_pkl, gt, aspect, base):
    train_pkl, gt_pkl = DGP_GT[gt]
    paired = base / "dgp_eval" / f"paired_{gt}.pkl"
    out = base / "dgp_eval" / gt / f"{aspect}.json"
    if not out.exists():
        run([PY, HERE / "deepgoplus_eval_2019.py", "--go-file", GO_OBO,
             "--train-data-file", train_pkl, "--test-data-file", paired,
             "--terms-file", terms_pkl, "--ont", ONT[aspect], "--alpha", "0",
             "--workers", "12", "--out-json", out], out.with_suffix(".log"))
    r = json.loads(out.read_text())
    return dict(model=model, evaluator="dgp", setting="paper", gt=gt, aspect=aspect,
                fmax=r["fmax"], tau=r["tmax"], precision=r["precision_at_fmax"],
                recall=r["recall_at_fmax"], smin=r["smin"], aupr=r["aupr"],
                n_gt=r["n_gt_proteins"], n_pred=r["n_pred_proteins_at_fmax"])


def profuse_job(model, csv_dir, prefix, gt, setting, aspect, base):
    save = base / "profuse_eval" / gt / setting / aspect
    best = save / "metrics_best.csv"
    if not best.exists():
        run([PROFUSE_BIN, "benchmark", "run", PROFUSE_GT[gt], csv_dir / f"{prefix}_{aspect}.csv",
             "--split", "test", "--go-obo", GO_OBO, "--ia-file", IA, "--n-cpu", "8",
             "--save-dir", save, *PROFUSE_SETTINGS[setting]], save / "eval.log")
    m = pd.read_csv(best)
    m = m[m.ns == aspect] if "ns" in m.columns else m
    f = m[m.best_metric == "f"].iloc[0]
    s = m[m.best_metric == "s_w"].iloc[0]
    n_gt = None
    for line in open(save / "eval.log"):
        if f"GT[{aspect}]: proteins=" in line:
            n_gt = int(line.split("proteins=")[1].split(",")[0])
    return dict(model=model, evaluator="profuse", setting=setting, gt=gt, aspect=aspect,
                fmax=f["f"], tau=f["tau"], precision=f["pr"], recall=f["rc"], smin=s["s_w"],
                aupr=f["aupr"], n_gt=n_gt, n_pred=f["n"])


@ck.command()
@ck.option("--model", required=True)
@ck.option("--preds-pkl", required=True, type=ck.Path(path_type=Path),
           help="DGP-style pickle: proteins + preds (all 3,328 test proteins)")
@ck.option("--terms-pkl", required=True, type=ck.Path(path_type=Path))
@ck.option("--csv-dir", default=None, type=ck.Path(path_type=Path),
           help="existing profuse CSVs <prefix>_<ASPECT>.csv; generated when omitted")
@ck.option("--csv-prefix", default="predictions")
@ck.option("--evaluators", default="dgp,profuse")
@ck.option("--gts", default="dgp,unrestricted,min50")
@ck.option("--jobs", default=6)
def main(model, preds_pkl, terms_pkl, csv_dir, csv_prefix, evaluators, gts, jobs):
    base = OUT / "eval" / model
    base.mkdir(parents=True, exist_ok=True)
    evaluators, gts = evaluators.split(","), gts.split(",")
    tasks = []
    if "dgp" in evaluators:
        for gt in gts:  # paired pickles are shared by the three aspects: build serially
            paired = base / "dgp_eval" / f"paired_{gt}.pkl"
            if not paired.exists():
                run([PY, HERE / "convert_formats.py", "swap-gt", "--preds-pkl", preds_pkl,
                     "--gt-pkl", DGP_GT[gt][1], "--out-pkl", paired],
                    base / "dgp_eval" / f"swap_{gt}.log")
        for gt in gts:
            for a in ONT:
                tasks.append((dgp_job, (model, preds_pkl, terms_pkl, gt, a, base)))
    if "profuse" in evaluators:
        if csv_dir is None:
            csv_dir = base / "csv"
            if not (csv_dir / f"{csv_prefix}_CCO.csv").exists():
                run([PY, HERE / "convert_formats.py", "preds-to-csv", "--preds-pkl", preds_pkl,
                     "--terms-pkl", terms_pkl, "--go-obo", GO_OBO, "--out-dir", csv_dir,
                     "--prefix", csv_prefix], base / "preds_to_csv.log")
        for gt in gts:
            for setting in PROFUSE_SETTINGS:
                for a in ONT:
                    tasks.append((profuse_job, (model, csv_dir, csv_prefix, gt, setting, a, base)))
    rows, errors = [], []
    with ThreadPoolExecutor(jobs) as ex:
        futs = [ex.submit(fn, *args) for fn, args in tasks]
        for fut in futs:
            try:
                rows.append(fut.result())
            except Exception as e:  # keep going; report at the end
                errors.append(str(e))
    df = pd.DataFrame(rows).sort_values(["evaluator", "setting", "gt", "aspect"])
    df.to_csv(base / "results.csv", index=False)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    for e in errors:
        print("ERROR:", e)


if __name__ == "__main__":
    main()
