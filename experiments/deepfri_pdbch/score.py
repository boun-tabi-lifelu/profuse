"""Score StructGNN and Foldseek PDBch predictions with the protocol of the paper's main tables: profuse.cli evaluate
(PROFUSE_CODE checkout; the paper used main @ fd86240), --th-step 0.001 --exclude-generic True --allow-orphans False,
GO 2019-11-01, IA from the propagated training annotations; every test chain counts (no predictions = zero).

  prep     ground truth (unpropagated PDBch test annotations; the evaluator propagates), IA, manifest with seq_30
           (<30% sequence identity); novelty_subset.py then adds struct_tm50
  run      score each prediction file: All + struct_tm50 + seq_30 in one pass (~1.5-2 h per view for BPO on one core)
  views    subset views as separate parallel runs on subset-restricted ground truth: the same numbers, faster for BPO
  collect  per-seed scores -> $OUT/results_long.csv; mean and sd over seeds -> $OUT/summary.csv

usage: python score.py prep | run [-P 8] | views [-P 18] [--aspects BPO ...] | collect"""
import argparse
import csv
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ.get("PROFUSE_ROOT", Path(__file__).resolve().parents[2]))
OUT = Path(os.environ.get("DEEPFRI_OUT", ROOT / "outputs/deepfri_pdbch_seeds"))
PDBCH = Path(os.environ.get("PDBCH_DIR", ROOT / "data/benchmarks_dep/PDBch"))
# https://release.geneontology.org/2019-11-01/ontology/go-basic.obo (the PDBch release named in the paper)
GO_OBO = Path(os.environ.get("GO_OBO", ROOT / "data/raw/go/2019-11-01/go-basic.obo"))
CODE = os.environ.get("PROFUSE_CODE", str(ROOT))
PY = os.environ.get("PY", sys.executable)
S = OUT / "scoring"
SUBSETS = ["struct_tm50", "seq_30"]
OPTS = ["--go-obo", str(GO_OBO), "--ia-file", str(S / "IA_pdbch_train.txt"), "--th-step", "0.001",
        "--exclude-generic", "True", "--allow-orphans", "False", "--n-cpu", "4"]
METHODS = {"deepfri_struct_eps10": "DeepFRI (structure)", "deepfri_esm1b_eps10": "DeepFRI (ESM-1b)",
           "foldseek_tm_score": "Foldseek (TM-score)", "foldseek_bitscore_identity": "Foldseek (bitscore x identity)"}
VIEWS = {"All": "All", "subset_struct_tm50": "Low struct. sim. (TM<0.5)", "subset_seq_30": "<30% seq. id."}
METRICS = ["f", "f_w", "s", "s_w", "aupr", "aupr_w", "aupr_term_macro"]


def prep():
    from profuse.data.goontology import GOOntology, IACalculator
    from profuse.data.io.pdbch import normalize_pdbch_uid

    S.mkdir(parents=True, exist_ok=True)
    lines = (PDBCH / "nrPDB-GO_annot.tsv").read_text().splitlines()
    rows = list(csv.DictReader(lines[next(i for i, l in enumerate(lines) if l.startswith("### PDB-chain")):],
                               delimiter="\t"))
    cols = {a: c for c in rows[0] for a, key in (("MFO", "molecular_function"), ("BPO", "biological_process"),
                                                 ("CCO", "cellular_component")) if key in c}
    ann = {r["### PDB-chain"].strip(): [(t.strip(), a) for a, c in cols.items() for t in (r[c] or "").split(",")
                                        if t.strip()] for r in rows}
    for split, name in (("test", "nrPDB-GO_test.txt"), ("train", "nrPDB-GO_train.txt")):
        ids = [l.strip() for l in open(PDBCH / name) if l.strip()]
        pd.DataFrame([(normalize_pdbch_uid(i), t, a) for i in ids for t, a in ann.get(i, [])],
                     columns=["EntryID", "term", "aspect"]).to_csv(S / f"{split}_annotations.tsv", sep="\t", index=False)
    m = pd.read_csv(PDBCH / "nrPDB-GO_test.csv")
    pd.DataFrame({"uid": m["PDB-chain"].map(normalize_pdbch_uid), "seq_30": m["<30%"].astype(int).astype(bool)}
                 ).to_csv(S / "test_manifest.csv", index=False)
    calc = IACalculator(ontology=GOOntology(valid_rel=("is_a", "part_of"), allow_orphans=False).load(obo_file=GO_OBO))
    calc.save_ia_file(calc.compute_ia_from_file(S / "train_annotations.tsv", propagate=True), S / "IA_pdbch_train.txt")


def jobs():
    out = []
    for tag in METHODS:
        for p in sorted((ROOT / "predictions/pdbch" / tag).glob("predictions_*.csv")):
            m = re.match(r"predictions_(MFO|BPO|CCO)_.*?(?:_s(\d))?\.csv$", p.name)
            if m:
                seed = f"seed{m.group(2)}" if m.group(2) else "single"
                out.append((tag, seed, m.group(1), p, OUT / "scores" / tag / seed / m.group(1)))
    return out


def evaluate(gt, pred, d, extra=()):
    if (d / "metrics_best.csv").exists() or (d / "All/metrics_best.csv").exists() or (d / "eval.log").exists():
        return f"skip {d.relative_to(OUT)}"  # done, running, or failed (remove the directory to retry)
    d.mkdir(parents=True, exist_ok=True)
    cmd = [PY, "-m", "profuse.cli", "evaluate", str(gt), str(pred), *OPTS, *extra, "--save-dir", str(d)]
    with open(d / "eval.log", "w") as f:
        f.write("# " + " ".join(cmd) + "\n")
        f.flush()
        rc = subprocess.run(cmd, cwd=d, env=dict(os.environ, PYTHONPATH=CODE, CUDA_VISIBLE_DEVICES=""),
                            stdout=f, stderr=subprocess.STDOUT).returncode
    return f"rc={rc} {d.relative_to(OUT)}"


def run_all(tasks, n):
    with ThreadPoolExecutor(n) as ex:
        for line in ex.map(lambda t: evaluate(*t), tasks):
            print(line, flush=True)


def subset_gt(view):
    path = S / f"test_annotations_{view}.tsv"
    if not path.exists():
        m, gt = pd.read_csv(S / "test_manifest.csv"), pd.read_csv(S / "test_annotations.tsv", sep="\t")
        gt[gt.EntryID.isin(set(m.loc[m[view].astype(bool), "uid"]))].to_csv(path, sep="\t", index=False)
    return path


def value(df, m):
    r = df[df.best_metric == m]
    if r.empty:
        return float("nan")
    v = r.iloc[0][m] if m in r.columns and pd.notna(r.iloc[0][m]) else r.iloc[0]["selected_score"]
    return float(v)


def collect():
    rows = []
    for tag, seed, aspect, _, d in jobs():
        for sub, view in VIEWS.items():
            f = d / sub / "metrics_best.csv"
            if sub != "All" and not (f.exists() and f.stat().st_size):  # computed by `views`
                f = OUT / "scores_subsetjobs" / d.relative_to(OUT / "scores") / sub / "metrics_best.csv"
            if f.exists() and f.stat().st_size:
                df = pd.read_csv(f)
                df = df[df.ns == aspect] if "ns" in df else df
                rows += [dict(method=METHODS[tag], tag=tag, seed=seed, aspect=aspect, view=view, metric=m,
                              value=value(df, m)) for m in METRICS]
    long = pd.DataFrame(rows)
    long.to_csv(OUT / "results_long.csv", index=False)
    g = long.groupby(["method", "aspect", "view", "metric"]).value
    pd.DataFrame({"mean": g.mean(), "sd": g.std(ddof=1), "n": g.size()}).reset_index().to_csv(OUT / "summary.csv",
                                                                                                index=False)
    print(long.groupby(["method", "aspect"]).seed.nunique().unstack().to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "run", "views", "collect"])
    ap.add_argument("-P", type=int, default=8)
    ap.add_argument("--aspects", nargs="+", default=["BPO", "CCO", "MFO"])
    a = ap.parse_args()
    if a.cmd == "prep":
        prep()
    elif a.cmd == "run":
        manifest = ["--test-subset-manifest", str(S / "test_manifest.csv"), *[x for s in SUBSETS for x in ("--test-subset", s)]]
        run_all([(S / "test_annotations.tsv", p, d, manifest) for _, _, _, p, d in jobs()], a.P)
    elif a.cmd == "views":
        tasks = [(subset_gt(v), p, OUT / "scores_subsetjobs" / tag / seed / asp / f"subset_{v}")
                 for tag, seed, asp, p, _ in jobs() if asp in a.aspects for v in SUBSETS]
        run_all(sorted(tasks, key=lambda t: "/BPO/" not in str(t[2])), a.P)  # BPO (slowest) first
    else:
        collect()
