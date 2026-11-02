"""Retrain the LatentFusion GO ablation (18 cells x --seeds) on the clean protein-level ESM-1b store.

Each job trains from the published run's own config (models_go/<run>/checkpoints/config.yaml), as
experiments/scripts/run_go_ablation_seeds.py does (seed=N, gradient-norm clipping at 0.1, offline
logger), with one change: the protein featuriser reads data/embeddings/profuse-cafa5-esm1b-all-residuemean
(per-protein means over the trimmed residue memmap) instead of profuse-cafa5-esm1b-all (padded-batch
means). Then: test prediction, the paper's slice evaluation (profuse-cafa5-l-min10 GT, term filters),
and the Table S13 evaluation (profuse-cafa5 directory GT, IA, seq_30 low-hom). Finally the existing
contaminated _seed<N> runs (predictions_go_seeds, --contaminated-seeds) are scored with the S13
protocol for same-seed comparisons.
Steps are resumable (_state/<job>.<step>.done).

usage (from the profuse-lf-clean worktree):
    python run_clean.py --gpus 0 1 2 --slots-per-gpu 3 --seeds 1 2 3 4 5 --contaminated-seeds 1 2 3
"""
import argparse
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

MAIN = Path("/cta/users/guludogan/profuse")
OUT = MAIN / "outputs/latentfusion_clean"
STORE = MAIN / "data/embeddings/profuse-cafa5-esm1b-all-residuemean"
REPRESENTATIONS = ["anc2vec", "precomputed", "sbert"]
OBJECTIVES = ["bce", "bceclass"]
ASPECTS = ["BPO", "CCO", "MFO"]  # BPO first: longest
TERM_FILTERS = ("frequency:0-10;frequency:10-20;frequency:20-50;frequency:50-100;frequency:100-max;"
                "ia:0-0;ia:0-1;ia:1-2;ia:2-4;ia:4-max;depth:0-4;depth:4-7;depth:7-10;depth:10-max")
CLI = "import sys; from profuse.cli import cli; sys.argv[0] = 'profuse'; sys.exit(cli())"
B = MAIN / "data/benchmarks"
COMMON = ["--go-obo", str(B / "cafa5/go-basic.obo"), "--ia-file", str(B / "cafa5/IA.txt")]


def s13(pred_csv: Path, save_dir: Path) -> list:
    return [sys.executable, "-c", CLI, "benchmark", "run", str(B / "profuse-cafa5"), str(pred_csv), "--split", "test",
            *COMMON, "--test-subset-manifest", str(B / "profuse-cafa5/test_trainvalref.csv"),
            "--test-subset", "seq_30", "--th-step", "0.001", "--n-cpu", "4", "--save-dir", str(save_dir)]


def clean_steps(run: str, aspect: str, seed: int):
    seeded = f"{run}_seed{seed}"
    model_dir = OUT / "models" / seeded
    pred = OUT / "predictions" / seeded / "test" / f"predictions_{aspect}_{seeded}.csv"
    slices = OUT / "results_slices" / seeded / "test" / aspect.lower()
    s13_dir = OUT / "eval_s13" / seeded
    py = sys.executable
    store = [f"model.featuriser.cfg.precomputed_cfg.{k}={v}" for k, v in
             (("manifest_path", STORE / "manifest.json"), ("cache_dir", STORE), ("local_dir", STORE))]
    train = [py, "-m", "profuse.train", "--config-path", str(MAIN / "models_go" / run / "checkpoints"),
             "--config-name", "config", f"hydra.run.dir={model_dir}", f"exp_name={seeded}_residuemean", f"+seed={seed}",
             f"callbacks.model_checkpoint.dirpath={model_dir}/checkpoints", f"logger.save_dir={model_dir}",
             f"logger.name={seeded}_residuemean", "logger.offline=true",
             f"dataset.label_map_path={model_dir}/go_terms_to_ids.json",
             "+trainer.gradient_clip_val=0.1", "+trainer.gradient_clip_algorithm=norm", *store]
    infer = [py, "-m", "profuse.inference", "inference.model_source=local",
             f"inference.model_dir={model_dir}/checkpoints", "inference.model_filename=best_model.ckpt",
             "inference.source=dataset", "inference.split=test", "inference.map_location=auto",
             "inference.device=auto", "inference.batch_size=128", "inference.num_workers=4",
             f"inference.output_csv={pred}", "inference.enforce_label_space_match=false"]
    evaluate = [py, "-c", CLI, "benchmark", "run", str(B / "profuse-cafa5-l-min10"), str(pred), "--split", "test",
                *COMMON, "--n-cpu", "8", "--term-filters", TERM_FILTERS, "--save-dir", str(slices)]
    return [("train", train, model_dir / "checkpoints" / "best_model.ckpt"), ("infer", infer, pred),
            ("slices", evaluate, slices / "All_terms_depth_10_max" / "metrics_best.csv"),
            ("s13", s13(pred, s13_dir), s13_dir / "subset_seq_30" / "metrics_best.csv")]


def contaminated_steps(run: str, aspect: str, seed: int):
    seeded = f"{run}_seed{seed}"
    pred = MAIN / "predictions_go_seeds" / seeded / "test" / f"predictions_{aspect}_{seeded}.csv"
    s13_dir = OUT / "eval_s13_contaminated" / seeded
    return [("s13", s13(pred, s13_dir), s13_dir / "subset_seq_30" / "metrics_best.csv")]


def worker(gpu, jobs, status, lock, code_dir):
    while True:
        try:
            name, steps = jobs.get_nowait()
        except queue.Empty:
            return
        state = "done"
        for step, cmd, output in steps:
            done = OUT / "_state" / f"{name}.{step}.done"
            if done.exists():
                continue
            if step == "train" and output.parent.parent.exists():
                # An interrupted run leaves best_model.ckpt behind: the new run would write
                # best_model-v1.ckpt next to it and the stale file would pass the output check.
                stale = output.parent.parent
                stale.rename(stale.with_name(f"{stale.name}.stale-{time.strftime('%Y%m%d%H%M%S')}"))
            output.parent.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONUNBUFFERED="1", HYDRA_FULL_ERROR="1", WANDB_MODE="offline")
            start = time.time()
            with open(OUT / "logs" / f"{name}.{step}.log", "w") as log:
                rc = subprocess.run(cmd, cwd=code_dir, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            with lock, status.open("a") as f:
                f.write(f"{time.strftime('%F %T')} {name} {step} gpu={gpu} rc={rc} {time.time() - start:.0f}s\n")
            if rc != 0 or not output.exists():
                state = f"FAILED at {step}"
                break
            done.touch()
        with lock, status.open("a") as f:
            f.write(f"{time.strftime('%F %T')} {name} {state}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", nargs="+", default=["0", "1", "2"])
    ap.add_argument("--slots-per-gpu", type=int, default=3)
    ap.add_argument("--code-dir", type=Path, default=Path.cwd())
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--contaminated-seeds", type=int, nargs="+", default=[1])
    args = ap.parse_args()
    for d in ("logs", "_state"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    (OUT / "logs" / "driver.pid").write_text(str(os.getpid()))
    jobs = queue.Queue()
    for aspect in ASPECTS:
        for seed in args.seeds:
            for rep in REPRESENTATIONS:
                for obj in OBJECTIVES:
                    run = f"go_protein_go_fusion_{rep}_{obj}_{aspect.lower()}"
                    jobs.put((f"{run}_seed{seed}", clean_steps(run, aspect, seed)))
    for aspect in ASPECTS:  # CPU-only scoring, queued after the training jobs
        for seed in args.contaminated_seeds:
            for rep in REPRESENTATIONS:
                for obj in OBJECTIVES:
                    run = f"go_protein_go_fusion_{rep}_{obj}_{aspect.lower()}"
                    jobs.put((f"{run}_seed{seed}_contaminated", contaminated_steps(run, aspect, seed)))
    status = OUT / "logs" / "status.txt"
    print(f"{jobs.qsize()} jobs on {len(args.gpus) * args.slots_per_gpu} slots; code from {args.code_dir}", flush=True)
    lock = threading.Lock()
    threads = [threading.Thread(target=worker, args=(gpu, jobs, status, lock, args.code_dir))
               for gpu in args.gpus for _ in range(args.slots_per_gpu)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    with status.open("a") as f:
        f.write(f"{time.strftime('%F %T')} all done\n")


if __name__ == "__main__":
    main()
