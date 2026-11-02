"""PFresGO GO-representation comparison, seeds 2-5 for SBERT and learnt index (seed 1 is in go_reps/).

Same protocol as the anc2vec runs (../train_one.sh). Each job trains, then predicts the l-min10
test split (../post_pipeline.sh PREDICT_ONLY). Jobs start on a GPU only when it has enough free
memory, staggered so a new run's memory shows before the next start; a failed job is retried
once. When all seeds of a (representation, aspect) exist, the 5-seed mean is scored with the
Table S13 protocol, then make_table.py writes the comparison table.
"""
import os
import subprocess
import time
from collections import defaultdict
from pathlib import Path

MAIN = Path("/cta/users/guludogan/profuse")
O = MAIN / "outputs/pfresgo_esm1b"
G = O / "go_reps_5seed"
LOGS = G / "logs"
LOGS.mkdir(parents=True, exist_ok=True)
B = MAIN / "data/benchmarks"
PRED = MAIN / "predictions/pfresgo_esm1b"
PY = Path.home() / "miniconda3/envs/profuse/bin/python"
PROFUSE = Path.home() / "miniconda3/envs/profuse/bin/profuse"

# GPU 2 was faulty 2026-10-20/21 and works again after the 2026-10-21 reset. The A6000s also carry
# outputs/latentfusion_clean (3 slots per GPU), hence 4 runs each here.
GPUS_FOR = {"BPO": [0], "CCO": [2, 1, 0], "MFO": [1, 2, 0]}
MIN_FREE_MB = {"BPO": 16000, "MFO": 12000, "CCO": 10000}
MAX_RUNS = {0: 8, 1: 4, 2: 4}  # input-bound runs; 5 alone already saturate an A6000
STAGGER_S = 240
REPS, ASPECTS, SEEDS = ("sbert", "index"), ("BPO", "MFO", "CCO"), (2, 3, 4, 5)


def log(msg):
    with open(LOGS / "status.txt", "a") as f:
        f.write(f"{time.strftime('%F %T')} {msg}\n")


def free_mb(gpu):
    out = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip()
    return int(out.splitlines()[0])


def run_name(rep, aspect, seed):
    return f"pfresgo_esm1b_{rep}_{aspect.lower()}_seed{seed}"


def csv_path(run, aspect):
    return PRED / run / "test" / f"predictions_{aspect}_{run}.csv"


def job_cmd(rep, aspect, seed, gpu):
    run = run_name(rep, aspect, seed)
    model_dir = MAIN / f"models/profuse-cafa5-l-min10/{aspect}/{run}"
    env = f"MODEL=pfresgo_esm1b_{rep} RUN={run} LOGS={LOGS}"
    return (f"{env} {O}/train_one.sh {gpu} {aspect} {seed} && "
            f"PREDICT_ONLY=1 {O}/post_pipeline.sh {aspect} {gpu} '' {model_dir} {csv_path(run, aspect)} {LOGS}/infer_{run}.log")


pending = [(rep, a, s) for a in ASPECTS for rep in REPS for s in SEEDS if not csv_path(run_name(rep, a, s), a).exists()]
attempts = defaultdict(int)
running = {}  # Popen -> (rep, aspect, seed, gpu)
last_start = defaultdict(float)
log(f"start: {len(pending)} jobs")

while pending or running:
    for p in [p for p in running if p.poll() is not None]:
        rep, a, s, gpu = running.pop(p)
        run = run_name(rep, a, s)
        if p.returncode == 0 and csv_path(run, a).exists():
            log(f"done {run} (gpu {gpu})")
        else:
            attempts[(rep, a, s)] += 1
            log(f"FAILED {run} (gpu {gpu}, rc {p.returncode}, attempt {attempts[(rep, a, s)]})")
            if attempts[(rep, a, s)] < 2:
                done_marker = MAIN / f"models/profuse-cafa5-l-min10/{a}/{run}/.done"
                if not done_marker.exists():
                    subprocess.run(["rm", "-rf", str(done_marker.parent)])
                pending.append((rep, a, s))
    for job in list(pending):
        rep, a, s = job
        for gpu in GPUS_FOR[a]:
            if sum(g == gpu for *_, g in running.values()) >= MAX_RUNS[gpu]:
                continue
            if time.time() - last_start[gpu] < STAGGER_S or free_mb(gpu) < MIN_FREE_MB[a]:
                continue
            cmd = job_cmd(rep, a, s, gpu)
            p = subprocess.Popen(["bash", "-c", cmd], stdout=subprocess.DEVNULL, stderr=open(LOGS / f"job_{run_name(*job)}.err", "a"))
            running[p] = (rep, a, s, gpu)
            last_start[gpu] = time.time()
            pending.remove(job)
            log(f"launch {run_name(*job)} on gpu {gpu} (free {free_mb(gpu)} MB before start)")
            break
    time.sleep(20)

# 5-seed means (seed 1 from go_reps) and Table S13 scoring
for rep in REPS:
    for a in ASPECTS:
        runs = [run_name(rep, a, s) for s in (1, *SEEDS)]
        paths = [csv_path(r, a) for r in runs]
        if not all(p.exists() for p in paths):
            log(f"skip mean {rep} {a}: missing {[str(p) for p in paths if not p.exists()]}")
            continue
        mean_run = f"pfresgo_esm1b_{rep}_{a.lower()}_mean"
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
        ev = G / f"eval/s13/{rep}_mean/{a}"
        ev.mkdir(parents=True, exist_ok=True)
        with open(ev / "eval.log", "w") as f:
            rc = subprocess.run([str(PROFUSE), "benchmark", "run", str(B / "profuse-cafa5"), str(mean_csv), "--split", "test",
                                 "--go-obo", str(B / "cafa5/go-basic.obo"), "--ia-file", str(B / "cafa5/IA.txt"),
                                 "--test-subset-manifest", str(B / "profuse-cafa5/test_trainvalref.csv"), "--test-subset", "seq_30",
                                 "--th-step", "0.001", "--n-cpu", "4", "--save-dir", str(ev)], stdout=f, stderr=subprocess.STDOUT).returncode
        log(f"scored {mean_run} (rc {rc})")

subprocess.run([str(PY), str(G / "make_table.py")], stdout=open(LOGS / "table.log", "w"), stderr=subprocess.STDOUT)
log("all done")
