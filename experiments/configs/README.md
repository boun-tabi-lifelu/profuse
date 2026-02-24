# Experiment Configurations

This directory contains experiment-specific Hydra configurations that extend the library defaults.

## Directory Structure

```
experiments/configs/
├── dataset/                 # Experiment-specific datasets (benchmarks/custom)
│   ├── cafa3.yaml
│   ├── cafa5.yaml
│   ├── blast_knn.yaml
│   └── example.yaml         # Template for custom dataset configs
├── dataset_creation/        # Experiment-specific dataset creation configs
│   ├── blastknn.yaml
│   ├── cafa5.yaml
│   └── cafa6.yaml
├── embed_protein/           # Experiment-specific embedding presets
├── embed_residue/           # Experiment-specific residue embedding presets
├── ensemble_members/        # Experiment-specific ensemble member configs
│   ├── cafa3_deepgoplus_diamond_*.yaml
│   └── cafa3_deepgoplus_mmseqs2_*.yaml
├── features/                # Experiment-specific feature presets (e.g. precomputed ESM)
├── fusion/                  # Reusable experiment fusion presets
├── model/                   # Experiment-specific model presets
├── prediction_head/         # Reusable experiment head presets
├── pipeline/                # Experiment-specific data pipeline configs
│   ├── blastknn.yaml
│   ├── cafa5.yaml
│   └── cafa6.yaml
├── split_creation/          # Experiment-specific split configs
│   ├── blastknn_split.yaml
│   ├── cafa5_split.yaml
│   └── cafa6_split.yaml
├── split_runtime/           # Runtime split presets for train/baseline scripts
│   ├── cafa3_random.yaml
│   ├── cafa3_sequence_similarity_s50.yaml
│   └── cafa5_three_way_temporal.yaml
└── README.md
```

## Usage

### Option 1: Use --config-dir flag
```bash
python -m profuse.ensemble \
    --config-dir experiments/configs \
    ensemble_members=cafa3_deepgoplus_diamond_mfo
```

### Option 2: Use searchpath plugin (automatic)
The SearchPathPlugin in `profuse/utils/hydra_plugins.py` automatically adds 
`experiments/configs/` to Hydra's search path when importing `profuse.ensemble`.
You can override this path by setting the `PROFUSE_EXPERIMENTS_CONFIG_PATH` environment variable.

```bash
python -m profuse.ensemble ensemble_members=cafa3_deepgoplus_diamond_mfo
```

## Config Naming Conventions

### Ensemble Members
```
{dataset}_{model}_{baseline}_{aspect}.yaml
```
Example: `cafa3_deepgoplus_diamond_mfo.yaml`

### Dataset Configs

Benchmark and custom datasets live in `experiments/configs/dataset/`.
To add a custom dataset, copy `experiments/configs/dataset/example.yaml`:

```
{dataset_name}.yaml
```
Example: `my_custom_dataset.yaml`

### Split Creation
```
{dataset}_split.yaml
```
Example: `cafa5_split.yaml`

### Runtime Split Presets
```
{dataset}_{split_type}.yaml
```
Example: `cafa3_sequence_similarity_s50.yaml`

## Library vs Experiment Configs

| Location | Purpose | Examples |
|----------|---------|----------|
| `profuse/conf/` | Reusable library defaults | `default.yaml`, `custom.yaml` |
| `experiments/configs/` | Experiment-specific configs | `cafa3.yaml`, `cafa5_split.yaml` |

## Library Default Templates

| Directory | Template |
|-----------|----------|
| `profuse/conf/dataset/` | `default.yaml` |
| `profuse/conf/model/` | `default_model.yaml` |
| `profuse/conf/features/` | `default.yaml` |
| `profuse/conf/featuriser/` | `default.yaml` |
| `profuse/conf/prediction_head/` | `default.yaml` |
| `profuse/conf/fusion/` | `default.yaml` |
| `profuse/conf/pooling/` | `default.yaml` |
| `profuse/conf/dataset_creation/` | `custom.yaml` |
| `profuse/conf/split_creation/` | `default.yaml` |
| `profuse/conf/split_runtime/` | `default.yaml`, `none.yaml` |
| `profuse/conf/pipeline/` | `default.yaml` |
| `profuse/conf/ensemble_members/` | `file_neural.yaml` |
