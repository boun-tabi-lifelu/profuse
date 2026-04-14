# Quick Start

This page gives a minimal, runnable path through ProFuSE.

## 1. Install

```bash
pip install -e .
```

Optional (for training workflows):

```bash
pip install -e ".[training]"
```

Set data directory (optional):

```bash
export PROFUSE_DATA_DIR=/absolute/path/to/data
```

## 2. Inspect CLI

```bash
profuse --help
profuse benchmark --help
```

## 3. Prepare data

Download CAFA5 benchmark resources:

```bash
profuse download-dataset --benchmark cafa5
```

Create benchmark-style datasets and splits with Hydra pipeline presets:

```bash
python -m profuse.data_pipeline pipeline=cafa5
```

## 4. Train models

### Neural model

```bash
python -m profuse.train \
  model=deepgoplus \
  dataset=cafa3 \
  dataset.aspect=MFO \
  exp_name=deepgoplus_cafa3_mfo
```

Optional: export and push trained model to HF Hub:

```bash
python -m profuse.train \
  model=deepgoplus \
  dataset=cafa3 \
  dataset.aspect=MFO \
  exp_name=deepgoplus_cafa3_mfo \
  save_model.enabled=true \
  save_model.save_local=true \
  save_model.push_to_hub=true \
  save_model.repo_id=your-org/profuse-deepgoplus-cafa3-mfo \
  save_model.token=${HF_TOKEN}
```

### Optional: Create precomputed embeddings

```bash
python -m profuse.embed_protein \
  dataset=profuse-cafa5 \
  encoder=esm1b \
  pooling=mean \
  +embed_protein=profuse_cafa5_esm1b
```

### Baseline model

```bash
profuse train-baseline mmseqs2 \
  --dataset data/benchmarks/cafa5 \
  --output predictions/mmseqs2 \
  --aspect MFO
```

Optional: run baseline inference from HF-hosted artifacts:

```bash
python -m profuse.baseline \
  mode=inference \
  baseline=mmseqs2 \
  baseline.load_from_hub=true \
  baseline.hub_repo_id=your-org/profuse-cafa5-mfo-mmseqs2 \
  dataset.fasta_path=data/queries.fasta
```

## 5. Evaluate

Benchmark-aware evaluation:

```bash
profuse benchmark run cafa5 predictions/my_predictions.csv --split test --save-dir results/cafa5
```

Path-based evaluation:

```bash
profuse evaluate data/benchmarks/cafa5/dataset.json predictions/my_predictions.csv --save-dir results/eval
```

## 6. Useful next commands

```bash
# Benchmarks
profuse benchmark list
profuse benchmark show cafa5

# Split creation (CLI)
profuse create-split sequence_similarity --dataset exp_seq_only --thresholds 0.4,0.7,0.95

# Dataset creation (CLI)
profuse create-dataset --name exp_seq_only --uniprot-version 2024_04 --go-version 2024-11-03 --evidence-codes EXP,IDA
```

`sequence_similarity` uses MMseqs by default and produces a `test.csv` manifest when
test subsets are written. The manifest keeps the legacy cumulative novelty columns
(`seq_30`, `seq_40`, ...) and, for MMseqs sequence splits, also adds disjoint
difficulty buckets (`seq_hard`, `seq_medium`, `seq_easy`). For existing split
datasets, use `--dataset-similarity-partition train` or `train,val` to decide
which reference partitions define those test subsets. For newly generated
sequence or structural splits, use `--test-subset-reference train` or
`train,val` to score the test subsets against the generated reference set you
want.

## Next

- [Dataset Creation Tutorial](tutorials/dataset_creation.md)
- [Embedding Creation Tutorial](tutorials/embedding_creation.md)
- [Split Creation Tutorial](tutorials/split_creation.md)
- [Neural Model Training Tutorial](tutorials/neural_model_training.md)
- [Evaluation Tutorial](tutorials/evaluation.md)
