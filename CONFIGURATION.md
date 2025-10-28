# ProFuSE Configuration Guide

ProFuSE uses **Hydra with OmegaConf** for dynamic, hierarchical configuration management. This system provides environment-aware path resolution, making the framework portable across different users, machines, and deployment environments.

## Quick Start

### 1. Environment Setup
```bash
# Copy the environment template
cp .env.example .env

# Edit with your paths (all paths should be absolute for best results)
vim .env
```

### 2. Basic Usage
```bash
# Use default configuration
profuse train dataset=cafa5 model=esm

# Override specific parameters
profuse train dataset=cafa5 model=esm trainer.max_epochs=50

# Use custom environment configuration
profuse train env=custom dataset=cafa5
```

## Configuration Architecture

### Hierarchy (Priority Order)
1. **Command-line overrides** (highest priority)
2. **Environment variables** 
3. **`.env` file**
4. **Hydra YAML configs** (lowest priority)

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

#### Dataset Configuration (`profuse/conf/dataset/`)
Each dataset references the dynamic path system:

```yaml
# cafa5.yaml
source: ${env.paths.benchmarks_dir}/cafa5  # Resolves to absolute path
format: cafa5
aspect: MFO
download_if_missing: True
```

## Environment Variables

### Required Variables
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
profuse train dataset=cafa5 model=esm

# Custom batch size and epochs  
profuse train dataset=cafa5 model=esm dataset.batch_size=32 trainer.max_epochs=100

# Multi-GPU training
profuse train dataset=cafa5 model=esm trainer.accelerator=gpu trainer.devices=2
```

### Environment Overrides
```bash
# Temporary data directory override
PROFUSE_DATA_DIR=/tmp/data profuse train dataset=cafa5

# Production environment with custom paths
PROFUSE_ROOT=/production/profuse \
PROFUSE_OUTPUT_DIR=/production/logs \
WANDB_PROJECT=production-run \
profuse train dataset=cafa5 model=esm
```

### Configuration Composition
```bash
# Use custom environment configuration
profuse train env=cluster dataset=cafa5 model=esm

# Override specific config groups
profuse train dataset=cafa5 model=esm optimizer=adamw scheduler=cosine
```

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
source: /users/gokce.uludogan/profuse/data/benchmarks/cafa5

# Dynamic (portable) 
source: ${env.paths.benchmarks_dir}/cafa5
```
### Common Issues

#### Relative vs Absolute Paths
**Problem**: Paths resolve differently depending on working directory
```bash
# ❌ Can cause issues
PROFUSE_DATA_DIR="./data" profuse train

# ✅ Recommended  
PROFUSE_DATA_DIR="/absolute/path/to/data" profuse train
```

**Solution**: Always use absolute paths in environment variables for consistency.

#### Missing Environment Variables
**Problem**: Configuration fails with missing variable errors
```bash
# ❌ Error: missing PROFUSE_DATA_DIR
unset PROFUSE_DATA_DIR
profuse train dataset=cafa5
```

This configuration system provides the flexibility and portability needed for modern ML workflows while maintaining backward compatibility with existing ProFuSE installations.
