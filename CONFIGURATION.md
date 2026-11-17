# profuse Configuration Guide

profuse uses **Hydra with OmegaConf** for dynamic, hierarchical configuration management. This system provides environment-aware path resolution, making the framework portable across different users, machines, and deployment environments.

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
python -m profuse.train dataset=cafa5 model=esm_mlp_preset

# Override specific parameters
python -m profuse.train dataset=cafa5 model=esm_mlp_preset trainer.max_epochs=50

# Print the composed configuration without running
python -m profuse.train dataset=cafa5 model=esm_mlp_preset --cfg job
```

## Configuration Architecture

### Hierarchy (Priority Order)
1. **Command-line overrides** (highest priority)
2. **Environment variables** (for example exported from a `.env` file)
3. **Hydra YAML configs** (lowest priority)

### Core Components

#### Path Configuration (`profuse/conf/env/default.yaml`)
Dynamic path resolution using environment variables with intelligent fallbacks:

```yaml
paths:
  # Primary data directory - aligns with get_data_root()
  data_dir: ${oc.env:PROFUSE_DATA_DIR,${oc.env:PWD}/data}
  
  # Derived paths
  benchmarks_dir: ${env.paths.data_dir}/benchmarks
  output_dir: ${oc.env:PROFUSE_OUTPUT_DIR,${env.paths.root}/logs}
  cache_dir: ${oc.env:PROFUSE_CACHE_DIR,${env.paths.root}/.cache}
```

#### Dataset Configuration (`experiments/configs/dataset/`)
Each dataset references the dynamic path system:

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
| `PROFUSE_DATA_DIR` | **Primary data directory** | `./data` | `/home/user/profuse-data` |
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
# Default configuration
python -m profuse.train dataset=cafa5 model=esm_mlp_preset

# Custom batch size and epochs
python -m profuse.train dataset=cafa5 model=esm_mlp_preset dataset.batch_size=32 trainer.max_epochs=100

# Multi-GPU training
python -m profuse.train dataset=cafa5 model=esm_mlp_preset trainer.accelerator=gpu trainer.devices=2
```

### Environment Overrides
```bash
# Temporary data directory override
PROFUSE_DATA_DIR=/tmp/data python -m profuse.train dataset=cafa5 model=esm_mlp_preset

# Production environment with custom paths
PROFUSE_ROOT=/production/profuse \
PROFUSE_OUTPUT_DIR=/production/logs \
WANDB_PROJECT=production-run \
python -m profuse.train dataset=cafa5 model=esm_mlp_preset
```

### Configuration Composition
```bash
# Override specific config groups
python -m profuse.train dataset=cafa5 model=esm_mlp_preset optimizer=adamw scheduler=cosine
```

For another set of paths, add `profuse/conf/env/<name>.yaml` with the keys of `default.yaml` and select it with
`env=<name>`.

## Path System Alignment

### Consistency Check
Both the legacy `get_data_root()` function and the new Hydra system use identical environment variables:

```python
# Legacy approach (still works)
from profuse.data.utils import get_data_root
data_path = get_data_root() / "benchmarks" / "cafa5"

# New Hydra approach (automatic)
# cfg.dataset.source → ${env.paths.benchmarks_dir}/cafa5
# Both resolve to the same absolute path
```

### Migration Path
Replace hard-coded paths in your configurations:

```yaml
# Hard-coded (brittle)
source: /home/user/profuse/data/benchmarks/cafa5

# Dynamic (portable) 
source: ${env.paths.benchmarks_dir}/cafa5
```
### Common Issues

#### Relative vs Absolute Paths
**Problem**: Paths resolve differently depending on working directory
```bash
# ❌ Can cause issues
PROFUSE_DATA_DIR="./data" python -m profuse.train dataset=cafa5 model=esm_mlp_preset

# ✅ Recommended
PROFUSE_DATA_DIR="/absolute/path/to/data" python -m profuse.train dataset=cafa5 model=esm_mlp_preset
```

**Solution**: Always use absolute paths in environment variables for consistency.

#### Unset Environment Variables
Unset variables fall back to defaults: `PROFUSE_DATA_DIR` to `$PWD/data`, `PROFUSE_ROOT` to `$PWD`, and the output and
cache directories to `logs/` and `.cache/` under it. Running from another directory therefore changes these paths.

This configuration system provides the flexibility and portability needed for modern ML workflows while maintaining backward compatibility with existing profuse installations.
