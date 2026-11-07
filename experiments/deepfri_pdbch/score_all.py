"""Score StructGNN (DeepFRI-style, structure-only and ESM-1b, 5 seeds) and Foldseek PDBch predictions with the protocol
of the paper's main tables: profuse.cli evaluate (PROFUSE_CODE checkout; the paper used main @ fd86240), --th-step 0.001
--exclude-generic True --allow-orphans False, GO 2019-11-01, IA from the PDBch training annotations, every test chain
counted (chains without predictions score zero). Views: All, struct_tm50 (best Foldseek TM-score to training < 0.5) and
seq_30 (< 30% sequence identity). Inputs from prep_scoring.py and make_novelty_subset.py.

usage: python score_all.py list | run [-P 8] | collect
  run      scores every prediction file present (skips scored ones); rerun to pick up new files. A BPO file takes
           ~1.5-2 h per view on one core; subset_views.py computes the subset views as separate parallel jobs.
  collect  -> $OUT/results_long.csv (per seed) and $OUT/summary.csv (mean and sd over seeds; Foldseek single runs)"""
import argparse
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import pandas as pd

from paths import CODE, GO_OBO, OUT, PY, ROOT, SCORING

SUBSETS = os.environ.get("SUBSETS", "struct_tm50,seq_30").split(",")
COMMON = ["--go-obo", str(GO_OBO), "--ia-file", str(SCORING / "IA_pdbch_train.txt"),
          "--test-subset-manifest", str(SCORING / "test_manifest.csv"), *[x for s in SUBSETS for x in ("--test-subset", s)],
          "--th-step", "0.001", "--exclude-generic", "True", "--allow-orphans", "False", "--n-cpu", "4"]
METHODS = {"deepfri_struct_eps10": "DeepFRI (structure)", "deepfri_esm1b_eps10": "DeepFRI (ESM-1b)",
           "foldseek_tm_score": "Foldseek (TM-score)", "foldseek_bitscore_identity": "Foldseek (bitscore x identity)"}
METRICS = ["f", "f_w", "s", "s_w", "aupr", "aupr_w", "aupr_term_macro"]
VIEWS = (("All", "All"), ("Low struct. sim. (TM<0.5)", "subset_struct_tm50"),
         ("Struct. hit identity <40% (old subset)", "subset_struct_40"), ("<30% seq. id.", "subset_seq_30"))


def jobs():
    out = []
    for tag in METHODS:
        for p in sorted((ROOT / "predictions/pdbch" / tag).glob("predictions_*.csv")):
            m = re.match(r"predictions_(MFO|BPO|CCO)_.*?(?:_s(\d))?\.csv$", p.name)
            if not m:
                continue
            aspect, seed = m.group(1), (f"seed{m.group(2)}" if m.group(2) else "single")
            out.append((tag, seed, aspect, p, OUT / "scores" / tag / seed / aspect))
    return out


def done(d):
    return (d / "All/metrics_best.csv").exists()


def score(job):
    tag, seed, aspect, pred, d = job
    if done(d):
        return None
    if (d / "eval.log").exists():  # another scoring pass is on it (or it failed: remove the dir to retry)
        return f"skip in-progress/failed {d.relative_to(OUT)}"
    d.mkdir(parents=True, exist_ok=True)
    cmd = [PY, "-m", "profuse.cli", "evaluate", str(SCORING / "test_annotations.tsv"), str(pred), *COMMON,
           "--save-dir", str(d)]
    head = subprocess.run(["git", "-C", CODE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    with open(d / "eval.log", "w") as f:
        f.write("# " + " ".join(cmd) + f"\n# code: {CODE} @ {head}")
        f.flush()
        rc = subprocess.run(cmd, cwd=d, env=dict(os.environ, PYTHONPATH=CODE, CUDA_VISIBLE_DEVICES=""),
                            stdout=f, stderr=subprocess.STDOUT).returncode
    line = f"{datetime.now():%F %T} rc={rc} {d.relative_to(OUT)}"
    with open(OUT / "score_status.txt", "a") as f:
        f.write(line + "\n")
    return line


def value(df, m):
    r = df[df.best_metric == m]
    if r.empty:
        return float("nan")
    v = r.iloc[0][m] if m in r.columns and pd.notna(r.iloc[0][m]) else r.iloc[0]["selected_score"]
    return float(v)


def collect():
    rows = []
    for tag, seed, aspect, pred, d in jobs():
        for view, sub in VIEWS:
            f = d / sub / "metrics_best.csv"
            if not (f.exists() and f.stat().st_size > 0) and sub != "All":  # view computed by subset_views.py
                f = OUT / "scores_subsetjobs" / d.relative_to(OUT / "scores") / sub / "metrics_best.csv"
            if not (f.exists() and f.stat().st_size > 0):
                continue
            df = pd.read_csv(f)
            df = df[df.ns == aspect] if "ns" in df else df
            for m in METRICS:
                rows.append(dict(method=METHODS[tag], tag=tag, seed=seed, aspect=aspect, view=view, metric=m,
                                 value=value(df, m)))
    long = pd.DataFrame(rows)
    long.to_csv(OUT / "results_long.csv", index=False)
    g = long.groupby(["method", "aspect", "view", "metric"]).value
    summ = pd.DataFrame({"mean": g.mean(), "sd": g.std(ddof=1), "n": g.size()}).reset_index()
    summ.to_csv(OUT / "summary.csv", index=False)
    print(long.groupby(["method", "aspect"]).seed.nunique().unstack().to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "collect", "list"])
    ap.add_argument("-P", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "list":
        js = jobs()
        print(len(js), "prediction files;", sum(done(j[4]) for j in js), "scored")
        sys.exit()
    if a.cmd == "collect":
        collect()
        sys.exit()
    with ThreadPoolExecutor(a.P) as ex:
        for line in ex.map(score, jobs()):
            if line:
                print(line, flush=True)
