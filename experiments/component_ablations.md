# `profuse-cafa5` ESM1b Component Ablations

> **Final test set (2026-11-05).** Results here use the earlier profuse-cafa5 val/test files. The final releases keep only each protein's target aspects under the CAFA 5 13-code evidence rule (test: 582 proteins, 10,916 annotations; training unchanged); see [profuse_cafa5_final.md](profuse_cafa5_final.md). The models and predictions behind the paper tables are collected in `outputs/paper_final/`.

This guide runs a small component grid on `profuse-cafa5` using pooled ESM1b
protein embeddings. The run names describe the components directly instead of
using reference-model names.

Use the shared conventions in [experiments_overview.md](experiments_overview.md)
first.

## Component Names

| Run component name | Hydra model config | Components |
| --- | --- | --- |
| `protein_esm1b_mlp` | `component_protein_esm1b` | pooled ESM1b protein embedding -> MLP head |
| `protein_esm1b_go_fusion` | `component_protein_esm1b_go_latent` | pooled ESM1b protein embedding + GO embedding encoder -> latent fusion -> classwise refinement head |

The component configs are intentionally named by what they wire together. They
replace the older reference-family labels in experiment names and output paths.

## Experiment Grid

| Benchmark variant | Objective | Runs |
| --- | --- | --- |
| `profuse-cafa5-l-min10` | `bce` | `protein_esm1b_mlp`, `protein_esm1b_go_fusion` |
| `profuse-cafa5-l-min10_random_tv` | `zlpr` | `protein_esm1b_mlp_zlpr`, `protein_esm1b_go_fusion_zlpr` |

The random train/val variant preserves the `profuse-cafa5-l-min10` test split.

## Shared Setup

```bash
export ROOT=$PWD
export ASPECT=MFO
export EPOCHS=50
export CAFA5_EMBED_DIR=$ROOT/data/embeddings/profuse-cafa5-esm1b-all
export CAFA5_OBO=$ROOT/data/benchmarks/cafa5/Train/go-basic.obo
```

If `data/benchmarks/profuse-cafa5` does not exist yet, build it with:

```bash
python -m profuse.data_pipeline pipeline=cafa5
```

Create pooled ESM1b embeddings once:

```bash
python -m profuse.embed_protein \
  dataset=profuse-cafa5 \
  encoder=esm1b \
  pooling=mean \
  +embed_protein=profuse_cafa5_esm1b
```

Create the min10 benchmark:

```bash
profuse create-dataset \
  --benchmark profuse-cafa5 \
  --name profuse-cafa5-l-min10 \
  --support-threshold 10 \
  --output-dir $ROOT/data \
  --output-format hdf5
```

Create the random train/val variant while preserving the min10 test split:

```bash
profuse create-split random \
  --dataset $ROOT/data/benchmarks/profuse-cafa5-l-min10 \
  --preserve-test \
  --seed 42 \
  --output $ROOT/data/benchmarks/profuse-cafa5-l-min10_random_tv
```

## Linear Runner

The accompanying script follows the same linear style as the drift runner: set
shell variables, then it optionally prepares datasets, trains, runs inference,
and evaluates.

Dry-run the command grid first:

```bash
DRY_RUN=1 bash experiments/scripts/run_profuse_cafa5_component_ablation.sh
```

Run the full grid for one aspect:

```bash
ASPECT=MFO GPU=1 bash experiments/scripts/run_profuse_cafa5_component_ablation.sh
```

Run all aspects:

```bash
ASPECTS="MFO BPO CCO" GPU=1 \
  bash experiments/scripts/run_profuse_cafa5_component_ablation.sh
```

Useful variables:

```bash
# create profuse-cafa5-l-min10 and profuse-cafa5-l-min10_random_tv first
RUN_PREPARE_DATA=1 bash experiments/scripts/run_profuse_cafa5_component_ablation.sh

# train only one benchmark family
BENCHMARKS=min10 bash experiments/scripts/run_profuse_cafa5_component_ablation.sh
BENCHMARKS=random_tv bash experiments/scripts/run_profuse_cafa5_component_ablation.sh

# train only one component
COMPONENTS=protein_esm1b_mlp bash experiments/scripts/run_profuse_cafa5_component_ablation.sh
COMPONENTS=protein_esm1b_go_fusion bash experiments/scripts/run_profuse_cafa5_component_ablation.sh

# skip long stages while testing commands
RUN_INFER=0 RUN_EVAL=0 bash experiments/scripts/run_profuse_cafa5_component_ablation.sh
RUN_TRAIN=0 bash experiments/scripts/run_profuse_cafa5_component_ablation.sh
```

## Manual Training Commands

Protein-only ESM1b plus MLP on min10:

```bash
export BENCHMARK_ID=profuse-cafa5-l-min10
export BENCHMARK_DIR=$ROOT/data/benchmarks/$BENCHMARK_ID
export RUN=protein_esm1b_mlp_${BENCHMARK_ID}_${ASPECT,,}

CUDA_VISIBLE_DEVICES=1 python -m profuse.train \
  model=component_protein_esm1b \
  dataset=profuse-cafa5 \
  dataset.source=$BENCHMARK_DIR \
  dataset.format=null \
  dataset.dataset_name=$BENCHMARK_ID \
  dataset.download_if_missing=false \
  dataset.go_obo_path=$CAFA5_OBO \
  dataset.aspect=$ASPECT \
  model.featuriser.cfg.precomputed_cfg.manifest_path=$CAFA5_EMBED_DIR/manifest.json \
  model.featuriser.cfg.precomputed_cfg.cache_dir=$CAFA5_EMBED_DIR \
  model.featuriser.cfg.precomputed_cfg.local_dir=$CAFA5_EMBED_DIR \
  trainer.max_epochs=$EPOCHS \
  exp_name=$RUN \
  test=false
```

ESM1b plus GO encoder and latent fusion on min10:

```bash
export RUN=protein_esm1b_go_fusion_${BENCHMARK_ID}_${ASPECT,,}

CUDA_VISIBLE_DEVICES=1 python -m profuse.train \
  model=component_protein_esm1b_go_latent \
  dataset=profuse-cafa5 \
  dataset.source=$BENCHMARK_DIR \
  dataset.format=null \
  dataset.dataset_name=$BENCHMARK_ID \
  dataset.download_if_missing=false \
  dataset.go_obo_path=$CAFA5_OBO \
  dataset.aspect=$ASPECT \
  model.featuriser.cfg.precomputed_cfg.manifest_path=$CAFA5_EMBED_DIR/manifest.json \
  model.featuriser.cfg.precomputed_cfg.cache_dir=$CAFA5_EMBED_DIR \
  model.featuriser.cfg.precomputed_cfg.local_dir=$CAFA5_EMBED_DIR \
  trainer.max_epochs=$EPOCHS \
  exp_name=$RUN \
  test=false
```

For the random train/val ZLPR ablations, change only:

```bash
export BENCHMARK_ID=profuse-cafa5-l-min10_random_tv
export BENCHMARK_DIR=$ROOT/data/benchmarks/$BENCHMARK_ID
export RUN=protein_esm1b_mlp_zlpr_${BENCHMARK_ID}_${ASPECT,,}
```

and add:

```bash
objective=zlpr
```

to the training command.

## Inference And Evaluation

```bash
export SPLIT=test
python -m profuse.inference \
  inference.model_dir=$ROOT/models/$BENCHMARK_ID/$ASPECT/$RUN \
  inference.model_filename=checkpoints/best_model.ckpt \
  inference.source=dataset \
  inference.split=$SPLIT \
  inference.output_csv=$ROOT/predictions/$BENCHMARK_ID/$RUN/$SPLIT/predictions_${ASPECT}_${RUN}.csv
```

```bash
profuse benchmark run \
  "$BENCHMARK_DIR" \
  "$ROOT/predictions/$BENCHMARK_ID/$RUN/test/predictions_${ASPECT}_${RUN}.csv" \
  --split test \
  --go-obo "$CAFA5_OBO" \
  --test-subset-manifest "$BENCHMARK_DIR/test.csv" \
  --save-dir "$ROOT/results/$BENCHMARK_ID/$RUN/test/${ASPECT,,}"
```

## Output Layout

These commands write to:

- `models/<benchmark_id>/<aspect>/<run_name>/`
- `predictions/<benchmark_id>/<run_name>/{val,test}/`
- `results/<benchmark_id>/<run_name>/{val,test}/`
