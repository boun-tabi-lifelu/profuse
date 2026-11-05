# Sequential CAFA3/CAFA5 Component Ablations

> **Final test set (2026-11-05).** Results here use the earlier profuse-cafa5 val/test files. The final releases keep only each protein's target aspects under the CAFA 5 13-code evidence rule (test: 582 proteins, 10,916 annotations; training unchanged); see [profuse_cafa5_final.md](profuse_cafa5_final.md). The models and predictions behind the paper tables are collected in `outputs/paper_final/`.

This is the sequential-model version of the `profuse-cafa5` component grid. It
uses neutral component names rather than external reference-model names.

Use the shared conventions in [experiments_overview.md](experiments_overview.md)
first.

## Component Names

| Run component name | Hydra model config | Sequential class | Components |
| --- | --- | --- | --- |
| `protein_embedding_mlp` | `protein_embedding_mlp` | `ProteinEmbeddingMLP` | pooled ESM1b protein embedding -> MLP head |
| `protein_go_fusion` | `protein_go_fusion_precomputed` | `ProteinGOFusion` | pooled ESM1b protein embedding + GO embedding encoder -> latent fusion -> classwise refinement head |

## Experiment Grid

| Benchmark variant | Objective | Runs |
| --- | --- | --- |
| `profuse-cafa5-l-min10` | `bce` | `protein_embedding_mlp`, `protein_go_fusion` |
| `profuse-cafa5-l-min10_random_tv` | `zlpr` | `protein_embedding_mlp_zlpr`, `protein_go_fusion_zlpr` |

## Shared Setup

```bash
export ROOT=$PWD
export ASPECT=MFO
export EPOCHS=50
export CAFA5_EMBED_DIR=$ROOT/data/embeddings/profuse-cafa5-esm1b-all
export CAFA5_OBO=$ROOT/data/benchmarks/cafa5/Train/go-basic.obo
```

Create pooled ESM1b embeddings once:

```bash
python -m profuse.embed_protein \
  dataset=profuse-cafa5 \
  encoder=esm1b \
  pooling=mean \
  +embed_protein=profuse_cafa5_esm1b
```

Create the min10 benchmark and preserved-test random train/val variant:

```bash
profuse create-dataset \
  --benchmark profuse-cafa5 \
  --name profuse-cafa5-l-min10 \
  --support-threshold 10 \
  --output-dir $ROOT/data \
  --output-format hdf5
```

```bash
profuse create-split random \
  --dataset $ROOT/data/benchmarks/profuse-cafa5-l-min10 \
  --preserve-test \
  --seed 42 \
  --output $ROOT/data/benchmarks/profuse-cafa5-l-min10_random_tv
```

## Linear Runner

The runner is intentionally linear: set shell variables, then it optionally
prepares datasets, trains, runs inference, and evaluates.

Dry-run the command grid first:

```bash
DRY_RUN=1 bash experiments/scripts/run_profuse_cafa5_sequential_component_ablation.bash
```

Run one aspect:

```bash
ASPECT=MFO GPU=1 bash experiments/scripts/run_profuse_cafa5_sequential_component_ablation.bash
```

Run all aspects:

```bash
ASPECTS="MFO BPO CCO" GPU=1 \
  bash experiments/scripts/run_profuse_cafa5_sequential_component_ablation.bash
```

Useful variables:

```bash
RUN_PREPARE_DATA=1 bash experiments/scripts/run_profuse_cafa5_sequential_component_ablation.bash
BENCHMARKS=min10 bash experiments/scripts/run_profuse_cafa5_sequential_component_ablation.bash
BENCHMARKS=random_tv bash experiments/scripts/run_profuse_cafa5_sequential_component_ablation.bash
COMPONENTS=protein_embedding_mlp bash experiments/scripts/run_profuse_cafa5_sequential_component_ablation.bash
COMPONENTS=protein_go_fusion bash experiments/scripts/run_profuse_cafa5_sequential_component_ablation.bash
RUN_INFER=0 RUN_EVAL=0 bash experiments/scripts/run_profuse_cafa5_sequential_component_ablation.bash
RUN_TRAIN=0 bash experiments/scripts/run_profuse_cafa5_sequential_component_ablation.bash
```

## Output Layout

These commands write to:

- `models/<benchmark_id>/<aspect>/<run_name>/`
- `predictions/<benchmark_id>/<run_name>/{val,test}/`
- `results/<benchmark_id>/<run_name>/{val,test}/`
