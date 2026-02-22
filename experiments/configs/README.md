# Experiment Configurations

This directory contains experiment-specific Hydra configurations that extend the library defaults.

## Directory Structure

```
experiments/configs/
├── dataset/                 # Experiment-specific dataset overrides
│   └── example.yaml         # Template for custom dataset configs
├── dataset_creation/        # Experiment-specific dataset creation configs
│   ├── blastknn.yaml
│   ├── cafa5.yaml
│   └── cafa6.yaml
├── ensemble_members/        # Experiment-specific ensemble member configs
│   ├── cafa3_deepgoplus_diamond_*.yaml
│   └── cafa3_deepgoplus_mmseqs2_*.yaml
├── pipeline/                # Experiment-specific data pipeline configs
│   ├── blastknn.yaml
│   ├── cafa5.yaml
│   └── cafa6.yaml
├── split_creation/          # Experiment-specific split configs
│   ├── blastknn_split.yaml
│   ├── cafa5_split.yaml
│   └── cafa6_split.yaml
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

The library provides standard benchmark configs in `profuse/conf/dataset/` (e.g., `cafa3.yaml`).
To add a custom dataset or override a default, copy `experiments/configs/dataset/example.yaml`:

```
{dataset_name}.yaml
```
Example: `my_custom_dataset.yaml`

### Split Creation
```
{dataset}_split.yaml
```
Example: `cafa5_split.yaml`

## Library vs Experiment Configs

| Location | Purpose | Examples |
|----------|---------|----------|
| `profuse/conf/` | Reusable library defaults | `default.yaml`, `custom.yaml` |
| `experiments/configs/` | Experiment-specific configs | `cafa3.yaml`, `cafa5_split.yaml` |

## Library Default Templates

| Directory | Template |
|-----------|----------|
| `profuse/conf/dataset/` | `default.yaml` |
| `profuse/conf/dataset_creation/` | `custom.yaml` |
| `profuse/conf/split_creation/` | `default.yaml` |
| `profuse/conf/pipeline/` | `default.yaml` |
| `profuse/conf/ensemble_members/` | `file_neural.yaml` |
