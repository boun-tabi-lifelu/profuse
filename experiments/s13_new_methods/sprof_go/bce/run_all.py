"""SPROF-GO-ESM1b trained with plain BCE instead of MCLoss: min10 and min50 x 3 aspects x seeds 1-5 = 30 jobs
(BPO min10 seed 1 is the 2026-10-19 probe, already trained and predicted with MCM).

Each job (job.sh) trains, predicts the full test set with the eval-time max constraint (MCM) on and off, label-
diffuses both and scores all four with the Table S13 protocol into eval/s13/<name>. When all jobs are done, the
5-seed means (MCM on/off) are diffused and scored (post.sh mean).

GPUs are shared with outputs/proteincnn_seeds/run_all_v2.sh, which starts an ESM run only with >= 22 GB free; its
slots are all in use, so it starts a run only after one of its own (~16.6 GB) has ended. A job starts on a GPU only
if RESERVE_MB is still free after its own MIN_FREE_MB, and only with RAM_MB_PER_RUN + RAM_FLOOR_MB available.
Starts are staggered so a new run's memory shows before the next check; a failed job is retried once; jobs left
running by an earlier driver are adopted.

To stop: kill this driver first, then the job.sh chains and training processes, then remove stray .done markers:
a SIGTERM makes Lightning exit 0, so train_one.sh would touch .done and the chain would go on to prediction.
Launch: setsid nohup python run_all.py >> logs/driver.out 2>&1 < /dev/null &
"""
import os
import subprocess
import time
from collections import defaultdict
from pathlib import Path

MAIN = Path("/cta/users/guludogan/profuse")
T = MAIN / "outputs/sprof_go_esm1b/bce"
LOGS = T / "logs"
LOGS.mkdir(parents=True, exist_ok=True)

GPUS_FOR = {"BPO": [0], "MFO": [0, 1, 2], "CCO": [0, 1, 2]}  # BPO (largest label space) on the H200
MIN_FREE_MB = {"BPO": 12000, "MFO": 8000, "CCO": 8000}
RESERVE_MB = 8000  # ProteinCNN ESM: 22000 MB needed at start - ~16600 MB freed by its finished run + margin
MAX_RUNS = {0: 10, 1: 2, 2: 2}
RAM_MB_PER_RUN, RAM_FLOOR_MB = 12000, 40000
STAGGER_S = 180
BENCHES, ASPECTS, SEEDS = ("min10", "min50"), ("BPO", "MFO", "CCO"), (1, 2, 3, 4, 5)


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


def run_name(bench, aspect, seed):
    return f"sprof_go_esm1b_rand_{aspect.lower()}_bce{'_min50' if bench == 'min50' else ''}_seed{seed}"


def scored(name):
    e = T / "eval/s13" / name
    return (e / "All/metrics_best.csv").exists() and (e / "subset_seq_30/metrics_best.csv").exists()


def finished(bench, aspect, seed):
    r = run_name(bench, aspect, seed)
    return all(scored(n) for n in (r, f"{r}_diffusion", f"{r}_nomcm", f"{r}_nomcm_diffusion"))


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


def find_chain(bench, aspect, seed):
    """(PID, GPU) of a running job.sh for this job, else None."""
    out = subprocess.run(["pgrep", "-af", f"bce/job.sh [0-9] {bench} {aspect} {seed}$"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        pid, _, cmd = line.partition(" ")
        return int(pid), int(cmd.split()[-4])
    return None


pending = [(b, a, s) for b in BENCHES for a in ASPECTS for s in SEEDS if not finished(b, a, s)]
attempts = defaultdict(int)
running = {}  # Popen or Adopted -> (bench, aspect, seed, gpu)
last_start = defaultdict(float)
log(f"driver pid {os.getpid()}: {len(pending)} jobs")
for job in list(pending):
    if found := find_chain(*job):
        running[Adopted(found[0])] = (*job, found[1])
        pending.remove(job)
        log(f"adopted {run_name(*job)} (pid {found[0]}, gpu {found[1]})")

while pending or running:
    for p in [p for p in running if p.poll() is not None]:
        b, a, s, gpu = running.pop(p)
        run = run_name(b, a, s)
        if p.returncode == 0 and finished(b, a, s):
            log(f"finished {run} (gpu {gpu})")
        else:
            attempts[(b, a, s)] += 1
            log(f"FAILED {run} (gpu {gpu}, rc {p.returncode}, attempt {attempts[(b, a, s)]})")
            if attempts[(b, a, s)] < 2:
                done_marker = MAIN / f"models/profuse-cafa5-l-{b}/{a}/{run}/.done"
                if not done_marker.exists():
                    subprocess.run(["rm", "-rf", str(done_marker.parent)])
                pending.append((b, a, s))
    for job in list(pending):
        b, a, s = job
        if avail_ram_mb() < RAM_MB_PER_RUN + RAM_FLOOR_MB:
            break
        for gpu in GPUS_FOR[a]:
            if sum(g == gpu for *_, g in running.values()) >= MAX_RUNS[gpu]:
                continue
            if time.time() - last_start[gpu] < STAGGER_S or free_mb(gpu) < MIN_FREE_MB[a] + RESERVE_MB:
                continue
            p = subprocess.Popen(["bash", str(T / "job.sh"), str(gpu), b, a, str(s)],
                                 stdout=subprocess.DEVNULL, stderr=open(LOGS / f"job_{run_name(*job)}.err", "a"))
            running[p] = (b, a, s, gpu)
            last_start[gpu] = time.time()
            pending.remove(job)
            log(f"launch {run_name(*job)} on gpu {gpu} (free {free_mb(gpu)} MB before start)")
            break
    time.sleep(20)

# 5-seed means (MCM on/off), their diffusion and scores
for b in BENCHES:
    for a in ASPECTS:
        if not all(finished(b, a, s) for s in SEEDS):
            log(f"skip means {b} {a}: not all seeds finished")
            continue
        rc = subprocess.run(["bash", str(T / "post.sh"), "mean", b, a]).returncode
        log(f"means {b} {a} (rc {rc})")

log("all done")
