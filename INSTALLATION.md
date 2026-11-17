# Installation Guide

## Overview

profuse can be installed in different ways depending on your needs:

1. **Conda environment** - the environment of the experiment guides
2. **pip** - with the PyTorch build of your choice
3. **Development** - editable install for contributing
4. **Docker** - CPU and GPU images with the alignment tools preinstalled

## Conda Environment

```bash
git clone https://github.com/boun-tabi-lifelu/profuse
cd profuse
conda env create -f env.yml -n profuse
conda activate profuse
pip install -e ".[hf,training]"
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

For contributing to the project:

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

### PyTorch Installation Issues

If you encounter issues with PyTorch installation:

1. **Check your CUDA version**:
   ```bash
   nvidia-smi
   ```

2. **Install the matching PyTorch build**:
   - For CUDA 11.8: `pip install torch --index-url https://download.pytorch.org/whl/cu118`
   - For CUDA 12.1: `pip install torch --index-url https://download.pytorch.org/whl/cu121`
   - For CPU only: `pip install torch --index-url https://download.pytorch.org/whl/cpu`

### Docker Issues

If Docker containers fail to build:

1. **Check Docker version**: Ensure you have Docker 20.10+ and Docker Compose 2.0+
2. **Clear Docker cache**: `docker system prune -a`
3. **Check available memory**: Ensure you have at least 4GB RAM available

### Permission Issues

If you encounter permission errors:

```bash
# Use user installation
pip install --user .

# Or use a virtual environment
python -m venv profuse-env
source profuse-env/bin/activate  # On Windows: profuse-env\Scripts\activate
pip install .
```

## System Requirements

- Python 3.10+
- 8GB RAM (more for residue-level embedding stores)
- NVIDIA GPU with CUDA support for GPU training and embedding
- Disk space for datasets and embedding stores: the ESM-1b residue store of `profuse-cafa5` alone is about 350 GB

## Verification

After installation, verify that everything works:

```bash
# Test basic functionality
profuse --help

# Test with Python
python -c "import profuse; print('profuse installed successfully')"

# Test PyTorch
python -c "import torch; print(f'PyTorch version: {torch.__version__}')"

# Test CUDA (if using GPU)
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

## Docker vs Local Installation

| Feature | Local Installation | Docker CPU | Docker GPU |
|---------|-------------------|------------|------------|
| PyTorch Version | Your choice | CPU build | CUDA build |
| CUDA Support | Manual setup | No | Yes |
| Alignment tools | Install separately | Included | Included |
| Isolation | Virtual env | Container | Container |
| Setup Complexity | Medium | Low | Low |
| Performance | Native | Slight overhead | Native GPU |
