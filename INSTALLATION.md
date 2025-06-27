# Installation Guide

## Overview

ProFuSE can be installed in different ways depending on your needs:

1. **Standard installation** - All dependencies included
2. **Custom PyTorch installation** - Choose CPU or GPU PyTorch
3. **Development** - For contributing to the project
4. **Docker** - Containerized installation with optimized PyTorch versions

## Standard Installation

Install the package with all dependencies:

```bash
pip install .
```

This installs:
- Core data processing libraries (numpy, pandas, scikit-learn)
- PyTorch ecosystem (torch, torchvision, torchaudio)
- Machine learning libraries (transformers, datasets, etc.)
- CLI interface (click)
- Development tools (pytest, sphinx, etc.)

## Custom PyTorch Installation

If you want to use a specific PyTorch version (CPU or GPU):

### CPU Installation

```bash
# Install CPU PyTorch first
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# Install ProFuSE without PyTorch dependencies
pip install . 


### GPU Installation

```bash
# Install GPU PyTorch first (adjust CUDA version as needed)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install ProFuSE without PyTorch dependencies
pip install . 

```

## Development Installation

For contributing to the project:

```bash
# Install in editable mode
pip install -e .
```

## Docker Installation

### CPU Version

```bash
# Build CPU container (uses CPU PyTorch)
docker-compose build profuse-cpu

# Run CPU container
docker-compose run profuse-cpu profuse --help
```

### GPU Version

```bash
# Build GPU container (uses GPU PyTorch with CUDA 11.8)
docker-compose build profuse

# Run GPU container
docker-compose run profuse profuse --help
```

## Dependency Overview

### Core Dependencies
- **Data Processing**: numpy, pandas, scikit-learn
- **PyTorch Ecosystem**: torch, torchvision, torchaudio
- **Machine Learning**: transformers, datasets, tokenizers, sentencepiece
- **Utilities**: accelerate, safetensors, wandb, huggingface-hub
- **Specialized**: torch-geometric, graphein
- **CLI**: click
- **Development**: pytest, sphinx, etc.

### Optional Dependencies
- **dev**: Development tools (pytest, sphinx, etc.)

## Troubleshooting

### PyTorch Installation Issues

If you encounter issues with PyTorch installation:

1. **Check your CUDA version**:
   ```bash
   nvidia-smi
   ```

2. **Install the correct PyTorch version**:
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

### Minimum Requirements
- Python 3.8+
- 4GB RAM
- 2GB disk space

### Recommended Requirements
- Python 3.10+
- 8GB RAM
- 10GB disk space
- NVIDIA GPU with CUDA support (for GPU features)

### GPU Requirements
- NVIDIA GPU with CUDA 11.8 or 12.1
- NVIDIA drivers
- CUDA toolkit (for development)

## Verification

After installation, verify that everything works:

```bash
# Test basic functionality
profuse --help

# Test with Python
python -c "import profuse; print('ProFuSE installed successfully')"

# Test PyTorch
python -c "import torch; print(f'PyTorch version: {torch.__version__}')"

# Test CUDA (if using GPU)
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

## Docker vs Local Installation

| Feature | Local Installation | Docker CPU | Docker GPU |
|---------|-------------------|------------|------------|
| PyTorch Version | Default (CPU) | CPU optimized | GPU optimized |
| CUDA Support | Manual setup | No | Yes |
| Dependencies | All included | All included | All included |
| Isolation | Virtual env | Container | Container |
| Setup Complexity | Medium | Low | Low |
| Performance | Native | Slight overhead | Native GPU | 