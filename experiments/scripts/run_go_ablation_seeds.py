"""Train, predict and evaluate extra seeds of the GO representation ablation (Table 5 cells).

Each job trains from the published run's full training config
(``models_go/<run>/checkpoints/config.yaml``: model with cosine scoring, logit scale and term
bias, fixed per-class pos_weight, optimizer, callbacks), redirects every output path to
``<run>_seed<N>``, sets ``seed=<N>``, and adds global gradient-norm clipping at 0.1, which the
published training loop applied in its optimizer_step. Jobs run on a queue of worker slots
pinned to GPUs, longest (BPO) first. A step counts as done only after it exits cleanly
(``_state/<run>.<step>.done``), so the driver can be re-run to resume.

Example (run from the checkout or worktree whose code should be used; ``data/`` must resolve):
    WANDB_MODE=offline python experiments/scripts/run_go_ablation_seeds.py \
        --root /cta/users/guludogan/profuse --seeds 1 2 3 --gpus 0 1 2 --slots-per-gpu 3
"""
from __future__ import annotations

import argparse
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

REPRESENTATIONS = ["anc2vec", "precomputed", "sbert"]
OBJECTIVES = ["bce", "bceclass"]
ASPECTS = ["BPO", "CCO", "MFO"]  # BPO first: its runs take ~10x longer
TERM_FILTERS = ("frequency:0-10;frequency:10-20;frequency:20-50;frequency:50-100;frequency:100-max;"
                "ia:0-0;ia:0-1;ia:1-2;ia:2-4;ia:4-max;depth:0-4;depth:4-7;depth:7-10;depth:10-max")
CLI = "import sys; from profuse.cli import cli; sys.argv[0] = 'profuse'; sys.exit(cli())"


def job_steps(args, run: str, aspect: str, seed: int) -> list[tuple[str, list[str], Path]]:
    root = args.root
    seeded = f"{run}_seed{seed}"
    model_dir = root / "models_go_seeds" / seeded
    pred_csv = root / "predictions_go_seeds" / seeded / "test" / f"predictions_{aspect}_{seeded}.csv"
    result_dir = root / "results_go_seeds" / seeded / "test" / aspect.lower()
    py = sys.executable
    train = [py, "-m", "profuse.train",
             "--config-path", str(root / "models_go" / run / "checkpoints"), "--config-name", "config",
             f"hydra.run.dir={model_dir}", f"exp_name={seeded}", f"+seed={seed}",
             f"callbacks.model_checkpoint.dirpath={model_dir}/checkpoints",
             f"logger.save_dir={model_dir}", f"logger.name={seeded}", "logger.offline=true",
             f"dataset.label_map_path={model_dir}/go_terms_to_ids.json",
             "+trainer.gradient_clip_val=0.1", "+trainer.gradient_clip_algorithm=norm"]
    infer = [py, "-m", "profuse.inference", "inference.model_source=local",
             f"inference.model_dir={model_dir}/checkpoints", "inference.model_filename=best_model.ckpt",
             "inference.source=dataset", "inference.split=test", "inference.map_location=auto",
             "inference.device=auto", "inference.batch_size=128", "inference.num_workers=4",
             f"inference.output_csv={pred_csv}", "inference.enforce_label_space_match=false"]
    evaluate = [py, "-c", CLI, "benchmark", "run", str(root / "data/benchmarks/profuse-cafa5-l-min10"), str(pred_csv),
                "--split", "test", "--go-obo", str(root / "data/benchmarks/cafa5/go-basic.obo"),
                "--ia-file", str(root / "data/benchmarks/cafa5/IA.txt"), "--n-cpu", "8",
                "--term-filters", TERM_FILTERS, "--save-dir", str(result_dir)]
    return [
        ("train", train, model_dir / "checkpoints" / "best_model.ckpt"),
        ("infer", infer, pred_csv),
        ("eval", evaluate, result_dir / "All_terms_depth_10_max" / "metrics_best.csv"),
    ]


def worker(args, gpu: str, jobs: "queue.Queue", status_file: Path, lock: threading.Lock) -> None:
    log_dir = args.root / "results_go_seeds" / "_logs"
    state_dir = args.root / "results_go_seeds" / "_state"
    while True:
        try:
            run, aspect, seed = jobs.get_nowait()
        except queue.Empty:
            return
        seeded = f"{run}_seed{seed}"
        state = "done"
        for step, cmd, output in job_steps(args, run, aspect, seed):
            done = state_dir / f"{seeded}.{step}.done"
            if done.exists():
                continue
            model_dir = args.root / "models_go_seeds" / seeded
            if step == "train" and model_dir.exists():
                # An unfinished run leaves best_model.ckpt behind; move it aside so the new run
                # does not write best_model-v1.ckpt next to it.
                model_dir.rename(model_dir.with_name(f"{seeded}.stale-{time.strftime('%Y%m%d%H%M%S')}"))
            output.parent.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONUNBUFFERED="1", HYDRA_FULL_ERROR="1")
            start = time.time()
            with open(log_dir / f"{seeded}.{step}.log", "w") as log:
                rc = subprocess.run(cmd, cwd=args.code_dir, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            with lock, status_file.open("a") as f:
                f.write(f"{time.strftime('%F %T')} {seeded} {step} gpu={gpu} rc={rc} {time.time() - start:.0f}s\n")
            if rc != 0 or not output.exists():
                state = f"failed at {step}"
                break
            done.touch()
        with lock, status_file.open("a") as f:
            f.write(f"{time.strftime('%F %T')} {seeded} {state}\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="Checkout holding models_go/, data/ and the outputs.")
    ap.add_argument("--code-dir", type=Path, default=Path.cwd(), help="Checkout whose code runs (cwd of each step).")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--gpus", nargs="+", default=["0", "1", "2"])
    ap.add_argument("--slots-per-gpu", type=int, default=3)
    args = ap.parse_args()

    log_dir = args.root / "results_go_seeds" / "_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    (args.root / "results_go_seeds" / "_state").mkdir(parents=True, exist_ok=True)
    (log_dir / "driver.pid").write_text(str(os.getpid()))
    jobs: "queue.Queue" = queue.Queue()
    for aspect in ASPECTS:
        for seed in args.seeds:
            for rep in REPRESENTATIONS:
                for obj in OBJECTIVES:
                    jobs.put((f"go_protein_go_fusion_{rep}_{obj}_{aspect.lower()}", aspect, seed))
    print(f"{jobs.qsize()} jobs on {len(args.gpus) * args.slots_per_gpu} slots; code from {args.code_dir}", flush=True)
    lock = threading.Lock()
    status_file = log_dir / "status.txt"
    threads = [threading.Thread(target=worker, args=(args, gpu, jobs, status_file, lock))
               for gpu in args.gpus for _ in range(args.slots_per_gpu)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print("all jobs finished", flush=True)


if __name__ == "__main__":
    main()
