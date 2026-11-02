"""PFresGO-ESM1b (anc2vec) on profuse-cafa5-l-min50: 3 aspects x seeds 1-5 = 15 runs.

Same protocol as the min10 anc2vec runs (../train_one.sh); data is the SPROF-GO min50 release (fixed test FASTA
IDs, cut test annotations). Each job trains, predicts the release's test split (../post_pipeline.sh PREDICT_ONLY;
same 489/475/460 test proteins as SPROF-GO min50's full-test inference set), then scores the seed with the
Table S13 protocol into eval/s13/<run>. When all 5 seeds of an aspect exist, the 5-seed mean is scored into
eval/s13/mean/<ASPECT>.

GPUs are shared with outputs/proteincnn_seeds/run_all_v2.sh, which starts an ESM run only with >= 22 GB free.
Its slots are all in use, so it starts a run only after one of its own (~16.6 GB each) has ended; a job starts on
a GPU only if RESERVE_MB is still free after its own MIN_FREE_MB, so that start still fits. A job also needs
RAM_MB_PER_RUN + RAM_FLOOR_MB of available RAM (a BPO run has ~10 GB PSS). Starts are staggered so a new run's
memory shows before the next check; a failed job is retried once. Job chains left running by an earlier driver
are adopted.

To stop: kill this driver first, then the training processes, then remove stray .done markers: a SIGTERM makes
Lightning exit 0, so train_one.sh would touch .done and the chain would go on to prediction.
Launch from anywhere: setsid nohup python run_all.py >> logs/driver.out 2>&1 < /dev/null &
"""
import os
import re
import subprocess
import time
from collections import defaultdict
from pathlib import Path

MAIN = Path("/cta/users/guludogan/profuse")
O = MAIN / "outputs/pfresgo_esm1b"
M = O / "min50"
LOGS = M / "logs"
LOGS.mkdir(parents=True, exist_ok=True)
B = MAIN / "data/benchmarks"
PRED = MAIN / "predictions/pfresgo_esm1b"
PY = Path.home() / "miniconda3/envs/profuse/bin/python"
PROFUSE = Path.home() / "miniconda3/envs/profuse/bin/profuse"
BENCHMARK_ID = "profuse-cafa5-l-min50"
SRC = MAIN / "outputs/sprof_go_esm1b/bpo_probes/data/profuse-cafa5-L-min50"

GPUS_FOR = {"BPO": [0], "MFO": [0, 1, 2], "CCO": [0, 1, 2]}  # BPO, the longest, on the H200
MIN_FREE_MB = {"BPO": 6000, "MFO": 6000, "CCO": 6000}  # a BPO min50 run uses ~2.9 GB
RESERVE_MB = 8000  # ProteinCNN ESM: 22000 MB needed at start - ~16600 MB freed by its finished run + margin
MAX_RUNS = {0: 9, 1: 3, 2: 3}
RAM_MB_PER_RUN, RAM_FLOOR_MB = 12000, 40000
STAGGER_S = 120  # dataset setup takes minutes before a run allocates its memory
ASPECTS, SEEDS = ("BPO", "MFO", "CCO"), (1, 2, 3, 4, 5)


def log(msg):
    with open(LOGS / "status.txt", "a") as f:
        f.write(f"{time.strftime('%F %T')} {msg}\n")


def free_mb(gpu):
    out = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip()
    return int(out.splitlines()[0])


def avail_ram_mb():
    with open("/proc/meminfo") as f:
        return next(int(l.split()[1]) for l in f if l.startswith("MemAvailable")) // 1024


class Adopted:
    """A job chain left running by an earlier driver; done when its PID is gone (success is judged by the scores)."""

    def __init__(self, pid):
        self.pid, self.returncode = pid, None

    def poll(self):
        try:
            os.kill(self.pid, 0)
        except ProcessLookupError:
            self.returncode = 0
        return self.returncode


def find_chain(aspect, seed):
    """(PID, GPU) of a running job chain for this run, else None."""
    out = subprocess.run(["pgrep", "-af", f"train_one.sh [0-9] {aspect} {seed} &&"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        pid, _, cmd = line.partition(" ")
        if f"eval/s13/{run_name(aspect, seed)} " in cmd:
            return int(pid), int(re.search(rf"train_one\.sh (\d) {aspect} {seed} ", cmd).group(1))
    return None


def run_name(aspect, seed):
    return f"pfresgo_esm1b_{aspect.lower()}_min50_seed{seed}"


def csv_path(run, aspect):
    return PRED / run / "test" / f"predictions_{aspect}_{run}.csv"


def score_cmd(csv, ev):
    """Table S13 as printed: unrestricted profuse-cafa5 directory GT, IA-weighted, All + Low-hom (seq_30)."""
    return (f"mkdir -p {ev} && {PROFUSE} benchmark run {B}/profuse-cafa5 {csv} --split test "
            f"--go-obo {B}/cafa5/go-basic.obo --ia-file {B}/cafa5/IA.txt "
            f"--test-subset-manifest {B}/profuse-cafa5/test_trainvalref.csv --test-subset seq_30 "
            f"--th-step 0.001 --n-cpu 4 --save-dir {ev} > {ev}/eval.log 2>&1")


def scored(ev):
    return (ev / "All/metrics_best.csv").exists() and (ev / "subset_seq_30/metrics_best.csv").exists()


def job_cmd(aspect, seed, gpu):
    run = run_name(aspect, seed)
    model_dir = MAIN / f"models/{BENCHMARK_ID}/{aspect}/{run}"
    csv = csv_path(run, aspect)
    return (f"{O}/train_one.sh {gpu} {aspect} {seed} && "
            f"{{ [[ -f {csv} ]] || PREDICT_ONLY=1 {O}/post_pipeline.sh {aspect} {gpu} '' {model_dir} {csv} {LOGS}/infer_{run}.log; }} && "
            + score_cmd(csv, M / "eval/s13" / run))


env = {**os.environ, "BENCHMARK_ID": BENCHMARK_ID, "SRC": str(SRC), "LOGS": str(LOGS), "WANDB_MODE": "disabled"}
pending = [(a, s) for a in ASPECTS for s in SEEDS if not scored(M / "eval/s13" / run_name(a, s))]
attempts = defaultdict(int)
running = {}  # Popen or Adopted -> (aspect, seed, gpu)
last_start = defaultdict(float)
log(f"driver pid {os.getpid()}: {len(pending)} jobs")
for job in list(pending):
    if found := find_chain(*job):
        running[Adopted(found[0])] = (*job, found[1])
        pending.remove(job)
        log(f"adopted {run_name(*job)} (pid {found[0]}, gpu {found[1]})")

while pending or running:
    for p in [p for p in running if p.poll() is not None]:
        a, s, gpu = running.pop(p)
        run = run_name(a, s)
        if p.returncode == 0 and scored(M / "eval/s13" / run):
            log(f"done {run} (gpu {gpu})")
        else:
            attempts[(a, s)] += 1
            log(f"FAILED {run} (gpu {gpu}, rc {p.returncode}, attempt {attempts[(a, s)]})")
            if attempts[(a, s)] < 2:
                done_marker = MAIN / f"models/{BENCHMARK_ID}/{a}/{run}/.done"
                if not done_marker.exists():
                    subprocess.run(["rm", "-rf", str(done_marker.parent)])
                pending.append((a, s))
    for job in list(pending):
        a, s = job
        if avail_ram_mb() < RAM_MB_PER_RUN + RAM_FLOOR_MB:
            break
        for gpu in GPUS_FOR[a]:
            if sum(g == gpu for *_, g in running.values()) >= MAX_RUNS[gpu]:
                continue
            if time.time() - last_start[gpu] < STAGGER_S or free_mb(gpu) < MIN_FREE_MB[a] + RESERVE_MB:
                continue
            run = run_name(a, s)
            p = subprocess.Popen(["bash", "-c", job_cmd(a, s, gpu)], env={**env, "RUN": run},
                                 stdout=subprocess.DEVNULL, stderr=open(LOGS / f"job_{run}.err", "a"))
            running[p] = (a, s, gpu)
            last_start[gpu] = time.time()
            pending.remove(job)
            log(f"launch {run} on gpu {gpu} (free {free_mb(gpu)} MB before start)")
            break
    time.sleep(20)

# 5-seed means and Table S13 scoring
for a in ASPECTS:
    paths = [csv_path(run_name(a, s), a) for s in SEEDS]
    if not all(p.exists() for p in paths):
        log(f"skip mean {a}: missing {[str(p) for p in paths if not p.exists()]}")
        continue
    mean_run = f"pfresgo_esm1b_{a.lower()}_min50_mean"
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
    ev = M / "eval/s13/mean" / a
    rc = subprocess.run(["bash", "-c", score_cmd(mean_csv, ev)]).returncode
    log(f"scored {mean_run} (rc {rc})")

log("all done")
