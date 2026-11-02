"""LatentFusion (clean residue-mean store, BCE) on profuse-cafa5-l-min50: 3 GO representations x 3 aspects x
seeds 1-5 = 45 jobs, for the min50 block of the S13 tables.

Each job trains from the published min10 run's config (models_go/<run>/checkpoints/config.yaml) with exactly the
overrides of ../run_clean.py (seed, gradient clipping 0.1, offline logger, clean store), plus the min50 dataset:
the SPROF-GO/PFresGO min50 release (fixed test FASTA IDs), num_classes and support_threshold left to the runtime,
the config's embedded min10 vocabulary dropped (label2id/id2label, or the learnt index's term2id, refilled at
runtime), and the label-space sizes tied to ${dataset.num_classes}.
Composing from the current model configs instead would not reproduce the published runs (different fusion widths,
no cosine scoring/term bias, plateau scheduler). Then: test prediction (the release's test split, 489/475/460
proteins as for SPROF-GO/PFresGO min50) and the Table S13 evaluation. No term-bin slices: those tables are min10.
After all jobs: 5-seed mean prediction per representation and aspect, scored like ../score_bce_5seed_means.sh.
Steps are resumable (_state/<job>.<step>.done).

usage (from the profuse-lf-clean worktree):
    setsid nohup python .../min50/run_min50.py --slots 0:6 1:2 2:3 >> .../min50/logs/driver.out 2>&1 < /dev/null &
"""
import argparse
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

from omegaconf import OmegaConf

MAIN =Path("/cta/users/guludogan/profuse")
OUT = MAIN / "outputs/latentfusion_clean/min50"
STORE = MAIN / "data/embeddings/profuse-cafa5-esm1b-all-residuemean"
SRC = MAIN / "outputs/sprof_go_esm1b/bpo_probes/data/profuse-cafa5-L-min50"
REPRESENTATIONS = ["anc2vec", "precomputed", "sbert"]
ASPECTS = ["BPO", "CCO", "MFO"]  # BPO first: longest
SEEDS = [1, 2, 3, 4, 5]
CLI = "import sys; from profuse.cli import cli; sys.argv[0] = 'profuse'; sys.exit(cli())"
B = MAIN / "data/benchmarks"
MEAN = """
import os, shutil, sys
import pandas as pd
out, paths = sys.argv[1], sys.argv[2:]
scores = pd.concat(pd.read_csv(p) for p in paths)
mean = scores.groupby(["protein_id", "go_term_id"], as_index=False)["score"].sum()
mean["score"] /= len(paths)
os.makedirs(os.path.dirname(out), exist_ok=True)
mean.to_csv(out, index=False)
shutil.copy(paths[0].replace(".csv", ".go_terms_to_ids.json"), out.replace(".csv", ".go_terms_to_ids.json"))
"""


def s13(pred_csv: Path, save_dir: Path) -> list:
    return [sys.executable, "-c", CLI, "benchmark", "run", str(B / "profuse-cafa5"), str(pred_csv), "--split", "test",
            "--go-obo", str(B / "cafa5/go-basic.obo"), "--ia-file", str(B / "cafa5/IA.txt"),
            "--test-subset-manifest", str(B / "profuse-cafa5/test_trainvalref.csv"),
            "--test-subset", "seq_30", "--th-step", "0.001", "--n-cpu", "4", "--save-dir", str(save_dir)]


def label_space_overrides(base: str) -> list:
    """Drop the min10 vocabulary a published config embeds: anc2vec/SBERT configs carry model.label2id/id2label;
    the learnt-index config carries the OneHotGOFeaturizer term2id and a SimpleGOEncoder sized to it. train.py
    refills a null term2id from the runtime label map."""
    model = OmegaConf.load(MAIN / "models_go" / base / "checkpoints" / "config.yaml").model
    out = [f"~model.{k}" for k in ("label2id", "id2label") if k in model]
    if OmegaConf.select(model, "go_featuriser.term2id") is not None and "OneHotGOFeaturizer" in model.go_featuriser._target_:
        out.append("model.go_featuriser.term2id=null")
    if OmegaConf.select(model, "go_encoder.num_embeddings") is not None:
        out.append("model.go_encoder.num_embeddings=${dataset.num_classes}")
    return out


def pred_path(name: str, aspect: str) -> Path:
    return OUT / "predictions" / name / "test" / f"predictions_{aspect}_{name}.csv"


def steps(rep: str, aspect: str, seed: int):
    base = f"go_protein_go_fusion_{rep}_bce_{aspect.lower()}"
    name = f"{base}_min50_seed{seed}"
    model_dir = OUT / "models" / name
    pred = pred_path(name, aspect)
    s13_dir = OUT / "eval_s13" / name
    py = sys.executable
    store = [f"model.featuriser.cfg.precomputed_cfg.{k}={v}" for k, v in
             (("manifest_path", STORE / "manifest.json"), ("cache_dir", STORE), ("local_dir", STORE))]
    min50 = [f"dataset.source={SRC}", "dataset.dataset_name=profuse-cafa5-l-min50", "dataset.num_classes=null",
             "dataset.support_threshold=null",
             *[f"{k}=${{dataset.num_classes}}" for k in ("model.fusion.term_bias_num_terms", "model.head.input_dim",
                                                         "model.head.output_dim", "objective.num_classes")],
             *label_space_overrides(base)]
    train = [py, "-m", "profuse.train", "--config-path", str(MAIN / "models_go" / base / "checkpoints"),
             "--config-name", "config", f"hydra.run.dir={model_dir}", f"exp_name={name}_residuemean", f"+seed={seed}",
             f"callbacks.model_checkpoint.dirpath={model_dir}/checkpoints", f"logger.save_dir={model_dir}",
             f"logger.name={name}_residuemean", "logger.offline=true",
             f"dataset.label_map_path={model_dir}/go_terms_to_ids.json",
             "+trainer.gradient_clip_val=0.1", "+trainer.gradient_clip_algorithm=norm", *store, *min50]
    infer = [py, "-m", "profuse.inference", "inference.model_source=local",
             f"inference.model_dir={model_dir}/checkpoints", "inference.model_filename=best_model.ckpt",
             "inference.source=dataset", "inference.split=test", "inference.map_location=auto",
             "inference.device=auto", "inference.batch_size=128", "inference.num_workers=4",
             f"inference.output_csv={pred}", "inference.enforce_label_space_match=false",
             f"hydra.run.dir={OUT}/hydra/infer_{name}"]
    return name, [("train", train, model_dir / "checkpoints" / "best_model.ckpt"), ("infer", infer, pred),
                  ("s13", s13(pred, s13_dir), s13_dir / "subset_seq_30" / "metrics_best.csv")]


def log(status, lock, msg):
    with lock, status.open("a") as f:
        f.write(f"{time.strftime('%F %T')} {msg}\n")


def worker(gpu, jobs, status, lock, code_dir):
    while True:
        try:
            name, job_steps = jobs.get_nowait()
        except queue.Empty:
            return
        state = "done"
        for step, cmd, output in job_steps:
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
            with open(OUT / "logs" / f"{name}.{step}.log", "w") as f:
                rc = subprocess.run(cmd, cwd=code_dir, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
            log(status, lock, f"{name} {step} gpu={gpu} rc={rc} {time.time() - start:.0f}s")
            if rc != 0 or not output.exists():
                state = f"FAILED at {step}"
                break
            done.touch()
        log(status, lock, f"{name} {state}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slots", nargs="+", default=["0:6", "1:2", "2:3"], help="GPU:slots")
    ap.add_argument("--code-dir", type=Path, default=Path.cwd())
    args = ap.parse_args()
    for d in ("logs", "_state"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    (OUT / "logs" / "driver.pid").write_text(str(os.getpid()))
    status, lock = OUT / "logs" / "status.txt", threading.Lock()
    jobs = queue.Queue()
    for aspect in ASPECTS:
        for seed in SEEDS:
            for rep in REPRESENTATIONS:
                jobs.put(steps(rep, aspect, seed))
    slots = [(g, int(n)) for g, n in (s.split(":") for s in args.slots)]
    log(status, lock, f"driver pid {os.getpid()}: {jobs.qsize()} jobs on slots {args.slots}; code from {args.code_dir}")
    threads = [threading.Thread(target=worker, args=(g, jobs, status, lock, args.code_dir)) for g, n in slots for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # 5-seed means per representation and aspect, scored with the S13 protocol
    for rep in REPRESENTATIONS:
        for aspect in ASPECTS:
            base = f"go_protein_go_fusion_{rep}_bce_{aspect.lower()}_min50"
            paths = [pred_path(f"{base}_seed{s}", aspect) for s in SEEDS]
            if not all(p.exists() for p in paths):
                log(status, lock, f"skip mean {base}: missing seeds")
                continue
            mean, ev = pred_path(f"{base}_mean", aspect), OUT / "eval_s13" / f"{base}_mean"
            if (ev / "subset_seq_30" / "metrics_best.csv").exists():
                continue
            subprocess.run([sys.executable, "-c", MEAN, str(mean), *map(str, paths)], check=True)
            with open(OUT / "logs" / f"{base}_mean.s13.log", "w") as f:
                rc = subprocess.run(s13(mean, ev), cwd=args.code_dir, stdout=f, stderr=subprocess.STDOUT).returncode
            log(status, lock, f"scored {base}_mean rc={rc}")
    log(status, lock, "all done")


if __name__ == "__main__":
    main()
