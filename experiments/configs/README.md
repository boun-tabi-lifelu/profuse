# Experiment Configurations

This directory contains experiment-specific Hydra configurations that extend the library defaults.

## Directory Structure

```
experiments/configs/
├── ensemble_members/        # Experiment-specific ensemble member configs
│   ├── cafa3_deepgoplus_diamond_*.yaml
│   └── cafa3_deepgoplus_mmseqs2_*.yaml
└── README.md
```

## Usage

### Option 1: Use --config-dir flag
```bash
python -m profuse.ensemble \
    --config-dir experiments/configs \
    ensemble_members=cafa3_deepgoplus_diamond_mfo
```

### Option 2: Use searchpath in CLI (if configured)
```bash
python -m profuse.cli ensemble ensemble_members=cafa3_deepgoplus_diamond_mfo
```

## Config Naming Convention

Experiment configs follow the pattern:
```
{dataset}_{model}_{baseline}_{aspect}.yaml
```

Example: `cafa3_deepgoplus_diamond_mfo.yaml`
- Dataset: cafa3
- Model: deepgoplus
- Baseline: diamond
- Aspect: MFO (Molecular Function Ontology)

## Library vs Experiment Configs

| Location | Purpose | Example |
|----------|---------|---------|
| `profuse/conf/` | Reusable library defaults | `file_neural.yaml` |
| `experiments/configs/` | Experiment-specific overrides | `cafa3_deepgoplus_diamond_mfo.yaml` |
