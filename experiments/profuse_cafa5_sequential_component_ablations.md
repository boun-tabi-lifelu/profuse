# `profuse-cafa5` Sequential Component Ablations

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

## Runner

Dry-run the command grid first:

```bash
bash experiments/scripts/run_profuse_cafa5_sequential_component_ablation.bash --dry-run
```

Run one aspect:

```bash
ASPECTS=MFO CUDA_VISIBLE_DEVICES=1 \
  bash experiments/scripts/run_profuse_cafa5_sequential_component_ablation.bash
```

Run all aspects:

```bash
ASPECTS="MFO BPO CCO" CUDA_VISIBLE_DEVICES=1 \
  bash experiments/scripts/run_profuse_cafa5_sequential_component_ablation.bash
```

Useful switches:

```bash
PREPARE_DATA=1 bash experiments/scripts/run_profuse_cafa5_sequential_component_ablation.bash
BENCHMARK_SET=min10 bash experiments/scripts/run_profuse_cafa5_sequential_component_ablation.bash
BENCHMARK_SET=random_tv bash experiments/scripts/run_profuse_cafa5_sequential_component_ablation.bash
COMPONENT_SET=protein_embedding_mlp bash experiments/scripts/run_profuse_cafa5_sequential_component_ablation.bash
COMPONENT_SET=protein_go_fusion bash experiments/scripts/run_profuse_cafa5_sequential_component_ablation.bash
STAGES=train bash experiments/scripts/run_profuse_cafa5_sequential_component_ablation.bash
STAGES="infer eval" bash experiments/scripts/run_profuse_cafa5_sequential_component_ablation.bash
```

## Output Layout

These commands write to:

- `models/<benchmark_id>/<aspect>/<run_name>/`
- `predictions/<benchmark_id>/<run_name>/{val,test}/`
- `results/<benchmark_id>/<run_name>/{val,test}/`
