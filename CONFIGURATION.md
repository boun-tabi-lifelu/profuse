# profuse Configuration Guide

profuse composes its configuration with Hydra and OmegaConf. Data, output and cache paths are resolved from
environment variables, so the same configs run on different machines.

## Quick Start

### 1. Environment Setup
```bash
# Copy the environment template and edit its paths (absolute paths are safest)
cp .env.example .env
vim .env

# profuse does not read .env itself: export its variables into the shell
set -a; source .env; set +a
```

### 2. Basic Usage
```bash
# Compose a configuration: model and dataset configs come from profuse/conf/ and experiments/configs/
profuse train dataset=cafa5 model=esm_mlp_preset

# Override specific parameters
profuse train dataset=cafa5 model=esm_mlp_preset trainer.max_epochs=50

# Print the composed configuration without running
profuse train dataset=cafa5 model=esm_mlp_preset --cfg job
```

## Configuration Architecture

### Hierarchy (Priority Order)
1. **Command-line overrides** (highest priority)
2. **Environment variables** (for example exported from a `.env` file)
3. **Hydra YAML configs** (lowest priority)

### Core Components

#### Path Configuration (`profuse/conf/env/default.yaml`)
Paths are read from environment variables, with fallbacks:

```yaml
paths:
  # Primary data directory - aligns with get_data_root()
  data_dir: ${oc.env:PROFUSE_DATA_DIR,${oc.env:PWD}/data}
  
  # Derived paths
  benchmarks_dir: ${env.paths.data_dir}/benchmarks
  output_dir: ${oc.env:PROFUSE_OUTPUT_DIR,${env.paths.root}/logs}
  cache_dir: ${oc.env:PROFUSE_CACHE_DIR,${env.paths.root}/.cache}
```

#### Dataset Configuration (`profuse/conf/dataset/`)
Dataset configs build their paths from these variables:

```yaml
# cafa5.yaml
source: ${env.paths.benchmarks_dir}/cafa5  # Resolves to absolute path
format: cafa5
aspect: MFO
download_if_missing: True
```

## Environment Variables

### Path Variables
| Variable | Description | Default | Example |
|----------|-------------|---------|---------|
| `PROFUSE_DATA_DIR` | Data directory | `./data` | `/home/user/profuse-data` |
| `PROFUSE_ROOT` | Base project directory | Current directory | `/home/user/profuse` |

### Optional Variables  
| Variable | Description | Default | Example |
|----------|-------------|---------|---------|
| `PROFUSE_OUTPUT_DIR` | Training outputs/logs | `$PROFUSE_ROOT/logs` | `/tmp/profuse-logs` |
| `PROFUSE_CACHE_DIR` | Model/download cache | `$PROFUSE_ROOT/.cache` | `/shared/cache` |
| `WANDB_ENTITY` | Weights & Biases entity | `gokceuludogan` | `your-username` |
| `WANDB_PROJECT` | W&B project name | `profuse` | `protein-analysis` |

## Usage Examples

### Basic Training
```bash
# Custom batch size and epochs
profuse train dataset=cafa5 model=esm_mlp_preset dataset.batch_size=32 trainer.max_epochs=100

# Multi-GPU training
profuse train dataset=cafa5 model=esm_mlp_preset trainer.accelerator=gpu trainer.devices=2
```

### Environment Overrides
```bash
# Temporary data directory override
PROFUSE_DATA_DIR=/tmp/data profuse train dataset=cafa5 model=esm_mlp_preset

# Custom root, output directory and W&B project
PROFUSE_ROOT=/production/profuse \
PROFUSE_OUTPUT_DIR=/production/logs \
WANDB_PROJECT=production-run \
profuse train dataset=cafa5 model=esm_mlp_preset
```

### Configuration Composition
```bash
# Override specific config groups
profuse train dataset=cafa5 model=esm_mlp_preset optimizer=adamw scheduler=cosine
```

For another set of paths, add `profuse/conf/env/<name>.yaml` with the keys of `default.yaml` and select it with
`env=<name>`.

## Paths in Python and in configs

`get_data_root()` and the Hydra configs read the same environment variable:

```python
from profuse.data.utils import get_data_root
data_path = get_data_root() / "benchmarks" / "cafa5"

# In a Hydra config, cfg.dataset.source is ${env.paths.benchmarks_dir}/cafa5;
# both resolve to the same absolute path
```

In your own configs, use these variables instead of hard-coded paths:

```yaml
# Hard-coded
source: /home/user/profuse/data/benchmarks/cafa5

# From the environment
source: ${env.paths.benchmarks_dir}/cafa5
```

## Path Resolution

### Relative vs Absolute Paths
A relative path in an environment variable resolves against the working directory, so set absolute paths:

```bash
# Resolves against the working directory
PROFUSE_DATA_DIR="./data" profuse train dataset=cafa5 model=esm_mlp_preset

# Independent of the working directory
PROFUSE_DATA_DIR="/absolute/path/to/data" profuse train dataset=cafa5 model=esm_mlp_preset
```

### Unset Environment Variables
Unset variables fall back to defaults: `PROFUSE_DATA_DIR` to `$PWD/data`, `PROFUSE_ROOT` to `$PWD`, and the output and
cache directories to `logs/` and `.cache/` under it. Running from another directory therefore changes these paths.
