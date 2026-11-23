# Installation Guide

## Overview

profuse can be installed in three ways:

1. **pip**: in a Python 3.10 environment (conda or venv), with the PyTorch build of your choice
2. **Development**: editable install
3. **Docker**: CPU and GPU images with the alignment tools preinstalled

## Python Environment

```bash
git clone https://github.com/boun-tabi-lifelu/profuse
cd profuse
conda create -n profuse python=3.10
conda activate profuse
```

The experiments in `experiments/` were run with Python 3.10 and PyTorch 2.7.

## pip Installation

The base package:

```bash
pip install .
```

This installs the core dependencies: tqdm, hydra-core, numpy, pandas, scikit-learn, torch, torch-geometric, click,
goatools, cafaeval, biopython, lmdb and h5py. Most workflows also need the optional extras:

```bash
pip install ".[hf]"         # transformers, datasets, fair-esm, sentence-transformers, huggingface-hub, ...
pip install ".[training]"   # pytorch-lightning, wandb, graphein
pip install ".[docs]"       # sphinx documentation
pip install ".[dev]"        # pytest, pytest-cov and the docs tools
```

### Choosing the PyTorch Build

Install PyTorch first, then profuse; pip keeps the installed PyTorch when it satisfies `torch>=2.0`.

```bash
# CPU
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install ".[hf,training]"

# GPU (adjust the CUDA version to your driver)
pip install torch --index-url https://download.pytorch.org/whl/cu118
pip install ".[hf,training]"
```

## Development Installation

```bash
pip install -e ".[hf,training,dev]"
```

## External Tools

Some workflows need external binaries: `diamond`, `mmseqs`, `blastp` (BLAST+) and `foldseek` for the alignment
baselines and structural splits, and `cd-hit` for sequence-similarity splitting. With conda:

```bash
conda install -c bioconda -c conda-forge cd-hit foldseek blast diamond mmseqs2
```

## Docker Installation

The images include profuse and MMseqs2, Foldseek, DIAMOND, BLAST+ and CD-HIT. Build them from the repository root:

```bash
# CPU image (CPU PyTorch)
docker build -f containers/Dockerfile.cpu -t profuse:cpu .
docker run --rm -it profuse:cpu profuse --help

# GPU image (PyTorch cu118 wheels on a CUDA 12.1 runtime image)
docker build -f containers/Dockerfile.gpu -t profuse:gpu .
docker run --rm -it --gpus all profuse:gpu profuse --help
```

[containers/README.md](containers/README.md) covers the published images, data mounts and docker compose.

## Troubleshooting

### PyTorch and CUDA

Check the CUDA version of the driver with `nvidia-smi` and install the matching PyTorch build:

- CUDA 11.8: `pip install torch --index-url https://download.pytorch.org/whl/cu118`
- CUDA 12.1: `pip install torch --index-url https://download.pytorch.org/whl/cu121`
- CPU only: `pip install torch --index-url https://download.pytorch.org/whl/cpu`

### Docker

Building the images needs Docker 20.10+ (Docker Compose 2.0+ for `docker compose`) and at least 4GB of free RAM.

## System Requirements

- Python 3.10+
- 8GB RAM (more for residue-level embedding stores)
- NVIDIA GPU with CUDA support for GPU training and embedding

## Verification

```bash
# CLI
profuse --help

# Python package
python -c "import profuse; print('profuse installed successfully')"

# PyTorch
python -c "import torch; print(f'PyTorch version: {torch.__version__}')"

# CUDA (GPU only)
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

## Docker vs Local Installation

| Feature | Local Installation | Docker CPU | Docker GPU |
|---------|-------------------|------------|------------|
| PyTorch Version | Your choice | CPU build | CUDA build |
| CUDA Support | Manual setup | No | Yes |
| Alignment tools | Install separately | Included | Included |
| Isolation | Virtual env | Container | Container |
