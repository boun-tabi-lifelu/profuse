# Welcome to ProFuSE

ProFuSE is a modular benchmarking framework for protein function prediction.

It provides end-to-end workflows for:
- Dataset download and curation
- Embedding creation (protein or residue level)
- Split creation (random, similarity-based, temporal, species)
- Baseline and neural model training
- Ensemble inference
- CAFA-style evaluation and benchmark reporting

## What changed in the current workflow

Recent updates organize configs and workflows around:
- `profuse/conf/` for reusable defaults
- `experiments/configs/` for benchmark and experiment presets
- Hydra entrypoints for reproducible pipelines:
  - `python -m profuse.create_dataset`
  - `python -m profuse.create_split`
  - `python -m profuse.data_pipeline`
  - `python -m profuse.train`
  - `python -m profuse.baseline`
  - `python -m profuse.ensemble`

## Quick start examples

```bash
# Download a benchmark
profuse download-dataset --benchmark cafa5

# Create benchmark datasets and splits via preset pipeline
python -m profuse.data_pipeline pipeline=cafa5

# Train a neural model
python -m profuse.train model=deepgoplus dataset=cafa3 dataset.aspect=MFO exp_name=deepgoplus_cafa3_mfo

# Evaluate on benchmark
profuse benchmark run cafa5 predictions/my_predictions.csv --split test --save-dir results/cafa5
```

```{toctree}
:caption: Getting Started
:maxdepth: 2
:hidden:

installation
quickstart
architectural_overview
```

```{toctree}
:caption: Tutorials
:maxdepth: 2
:hidden:

tutorials/index
tutorials/dataset_creation
tutorials/split_creation
tutorials/evaluation
```

```{toctree}
:caption: Development
:maxdepth: 1
:hidden:

contributing
license
```

```{toctree}
:caption: API Reference
:maxdepth: 2
:hidden:

modules/cli
modules/data
modules/models
modules/evaluation
```
