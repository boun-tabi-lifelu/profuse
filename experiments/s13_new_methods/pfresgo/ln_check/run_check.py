"""Residue-input LayerNorm check for PFresGO-ESM1b (anc2vec), BPO and MFO, seeds 1-5.

Same protocol as the anc2vec runs (../train_one.sh) plus model.fusion.residue_input_norm=true.
Each job trains, predicts the l-min10 test split (../post_pipeline.sh PREDICT_ONLY) and scores the
seed with the Table S13 protocol. When an aspect's 5 seeds exist, their mean is scored too, then
compare.py writes comparison.md against the no-LayerNorm seeds.
Jobs: 10 trainings, 10 predictions, 12 S13 eval jobs (10 seeds + 2 means).
"""
import subprocess
import time
from collections import defaultdict
from pathlib import Path

MAIN = Path("/cta/users/guludogan/profuse")
O = MAIN / "outputs/pfresgo_esm1b"
G = O / "ln_check"
LOGS = G / "logs"
LOGS.mkdir(parents=True, exist_ok=True)
B = MAIN / "data/benchmarks"
PRED = MAIN / "predictions/pfresgo_esm1b"
PY = Path.home() / "miniconda3/envs/profuse/bin/python"
PROFUSE = Path.home() / "miniconda3/envs/profuse/bin/profuse"
SCORE = (f"{PROFUSE} benchmark run {B}/profuse-cafa5 {{csv}} --split test --go-obo {B}/cafa5/go-basic.obo "
         f"--ia-file {B}/cafa5/IA.txt --test-subset-manifest {B}/profuse-cafa5/test_trainvalref.csv "
         f"--test-subset seq_30 --th-step 0.001 --n-cpu 4 --save-dir {{ev}} > {{ev}}/eval.log 2>&1")

# GPU 2 (A6000) is faulty since 2026-10-20 (nvidia-smi "Unknown Error", CUDA cannot open it).
GPUS_FOR = {"BPO": [0], "MFO": [1, 0]}
MIN_FREE_MB = {"BPO": 16000, "MFO": 12000}
STAGGER_S = 240
ASPECTS, SEEDS = ("BPO", "MFO"), (1, 2, 3, 4, 5)


def log(msg):
    with open(LOGS / "status.txt", "a") as f:
        f.write(f"{time.strftime('%F %T')} {msg}\n")


def free_mb(gpu):
    out = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip()
    return int(out.splitlines()[0])


def run_name(aspect, seed):
    return f"pfresgo_esm1b_ln_{aspect.lower()}_seed{seed}"


def csv_path(run, aspect):
    return PRED / run / "test" / f"predictions_{aspect}_{run}.csv"


def eval_dir(run):
    return G / "eval/s13" / run


def job_cmd(aspect, seed, gpu):
    run = run_name(aspect, seed)
    model_dir = MAIN / f"models/profuse-cafa5-l-min10/{aspect}/{run}"
    ev = eval_dir(run)
    return (f"RUN={run} LOGS={LOGS} {O}/train_one.sh {gpu} {aspect} {seed} model.fusion.residue_input_norm=true && "
            f"PREDICT_ONLY=1 {O}/post_pipeline.sh {aspect} {gpu} '' {model_dir} {csv_path(run, aspect)} {LOGS}/infer_{run}.log && "
            f"mkdir -p {ev} && {SCORE.format(csv=csv_path(run, aspect), ev=ev)}")


def scored(run):
    return (eval_dir(run) / "subset_seq_30/metrics_best.csv").exists()


pending = [(a, s) for a in ASPECTS for s in SEEDS if not scored(run_name(a, s))]
attempts = defaultdict(int)
running = {}  # Popen -> (aspect, seed, gpu)
last_start = defaultdict(float)
log(f"start: {len(pending)} jobs")

while pending or running:
    for p in [p for p in running if p.poll() is not None]:
        a, s, gpu = running.pop(p)
        run = run_name(a, s)
        if p.returncode == 0 and scored(run):
            log(f"done {run} (gpu {gpu})")
        else:
            attempts[(a, s)] += 1
            log(f"FAILED {run} (gpu {gpu}, rc {p.returncode}, attempt {attempts[(a, s)]})")
            if attempts[(a, s)] < 2:
                done_marker = MAIN / f"models/profuse-cafa5-l-min10/{a}/{run}/.done"
                if not done_marker.exists():
                    subprocess.run(["rm", "-rf", str(done_marker.parent)])
                pending.append((a, s))
    for job in list(pending):
        a, s = job
        for gpu in GPUS_FOR[a]:
            if time.time() - last_start[gpu] < STAGGER_S or free_mb(gpu) < MIN_FREE_MB[a]:
                continue
            p = subprocess.Popen(["bash", "-c", job_cmd(a, s, gpu)], stdout=subprocess.DEVNULL,
                                 stderr=open(LOGS / f"job_{run_name(*job)}.err", "a"))
            running[p] = (a, s, gpu)
            last_start[gpu] = time.time()
            pending.remove(job)
            log(f"launch {run_name(*job)} on gpu {gpu} (free {free_mb(gpu)} MB before start)")
            break
    time.sleep(20)

for a in ASPECTS:
    paths = [csv_path(run_name(a, s), a) for s in SEEDS]
    if not all(p.exists() for p in paths):
        log(f"skip mean {a}: missing {[str(p) for p in paths if not p.exists()]}")
        continue
    mean_run = f"pfresgo_esm1b_ln_{a.lower()}_mean"
    mean_csv = csv_path(mean_run, a)
    subprocess.run([str(PY), "-c", """
import os, shutil, sys
import pandas as pd
out, paths = sys.argv[1], sys.argv[2:]
scores = pd.concat(pd.read_csv(p) for p in paths)
mean = scores.groupby(["protein_id", "go_term_id"], as_index=False)["score"].sum()
mean["score"] /= len(paths)
os.makedirs(os.path.dirname(out), exist_ok=True)
mean.to_csv(out, index=False)
shutil.copy(paths[0].replace(".csv", ".go_terms_to_ids.json"), out.replace(".csv", ".go_terms_to_ids.json"))
""", str(mean_csv), *map(str, paths)], check=True)
    ev = eval_dir(mean_run)
    ev.mkdir(parents=True, exist_ok=True)
    rc = subprocess.run(["bash", "-c", SCORE.format(csv=mean_csv, ev=ev)]).returncode
    log(f"scored {mean_run} (rc {rc})")

subprocess.run([str(PY), str(G / "compare.py")], stdout=open(LOGS / "compare.log", "w"), stderr=subprocess.STDOUT)
log("all done")
