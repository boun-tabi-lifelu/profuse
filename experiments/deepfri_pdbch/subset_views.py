"""Compute subset views as separate single-view evaluate runs, in parallel, on the ground truth restricted to the subset's
chains. Such a run reproduces the evaluator's subset view exactly (checked on structure-only CCO seed 1: F_max .5805,
F_max,w .4927, S_min,w 13.0092, AUPR_w .4687, AUPR_t .1288 identical), but each view runs on its own core, which matters
for BPO (~1.5-2 h per view). score_all.py collect reads these when the run's own subset view is missing.
Output: $OUT/scores_subsetjobs/<tag>/<seed>/<aspect>/subset_<view>/metrics_best.csv

usage: python subset_views.py --views struct_tm50 [seq_30 ...] [--aspects BPO] [--tags deepfri_esm1b_eps10 ...] [-P 18]"""
import argparse
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from paths import CODE, GO_OBO, OUT, PY, SCORING
from score_all import jobs

OPTS = ["--go-obo", str(GO_OBO), "--ia-file", str(SCORING / "IA_pdbch_train.txt"),
        "--th-step", "0.001", "--exclude-generic", "True", "--allow-orphans", "False", "--n-cpu", "4"]


def subset_gt(view):
    path = SCORING / f"test_annotations_{view}.tsv"
    if not path.exists():
        m = pd.read_csv(SCORING / "test_manifest.csv")
        gt = pd.read_csv(SCORING / "test_annotations.tsv", sep="\t")
        gt[gt.EntryID.isin(set(m.loc[m[view].astype(bool), "uid"]))].to_csv(path, sep="\t", index=False)
    return path


def run(job):
    tag, seed, aspect, pred, view = job
    d = OUT / "scores_subsetjobs" / tag / seed / aspect / f"subset_{view}"
    if (d / "metrics_best.csv").exists() or (d / "eval.log").exists():
        return f"skip {d.relative_to(OUT)}"
    d.mkdir(parents=True, exist_ok=True)
    cmd = [PY, "-m", "profuse.cli", "evaluate", str(subset_gt(view)), str(pred), *OPTS, "--save-dir", str(d)]
    with open(d / "eval.log", "w") as f:
        f.write("# " + " ".join(cmd) + "\n")
        f.flush()
        rc = subprocess.run(cmd, cwd=d, env=dict(os.environ, PYTHONPATH=CODE, CUDA_VISIBLE_DEVICES=""),
                            stdout=f, stderr=subprocess.STDOUT).returncode
    return f"rc={rc} {d.relative_to(OUT)}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", nargs="+", required=True)
    ap.add_argument("--aspects", nargs="+", default=["BPO", "CCO", "MFO"])
    ap.add_argument("--tags", nargs="+", default=None)
    ap.add_argument("-P", type=int, default=18)
    a = ap.parse_args()
    for v in a.views:
        subset_gt(v)
    todo = [(tag, seed, asp, pred, v) for tag, seed, asp, pred, _ in jobs() for v in a.views
            if asp in a.aspects and (a.tags is None or tag in a.tags)]
    todo.sort(key=lambda j: j[2] != "BPO")  # slowest first
    print(len(todo), "jobs", flush=True)
    with ThreadPoolExecutor(a.P) as ex:
        for line in ex.map(run, todo):
            print(line, flush=True)
    print("SUBSET_VIEWS_DONE", flush=True)
