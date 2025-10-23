# Installation Guide

## Profuse Library Installation

"pip install -e ." command works with python 3.10+ versions to satisfy this condition you can open a virtual environment
inside the project directory. You can use [conda](https://repo.anaconda.com/miniconda/) to create a virtual environment.

```bash
conda create -n <env_name> python=<version>
```

```bash
conda create -n profuse-env python=3.10
conda activate profuse-env
```

After activating the environment, you can install ProFuSE from the source code:

```bash
git clone https://github.com/boun-tabi-lifelu/profuse
cd profuse
pip install -e . 
```

Or install directly from PyPI:

```bash
pip install profuse
```

## Installing Foldseek

ProFuSE requires Foldseek for structural similarity calculations. Install it based on your system:

### Using Conda (Recommended)

```bash
conda install -c conda-forge -c bioconda foldseek
```

<details> 
<summary><strong style="font-size: 1.1em;">Manual  Installation (click to expand)</strong></summary>
<br>
    
**Linux AVX2:**
```bash
wget https://mmseqs.com/foldseek/foldseek-linux-avx2.tar.gz
tar xvzf foldseek-linux-avx2.tar.gz
export PATH=$(pwd)/foldseek/bin/:$PATH
```

**Linux ARM64:**

```bash
wget https://mmseqs.com/foldseek/foldseek-linux-arm64.tar.gz
tar xvzf foldseek-linux-arm64.tar.gz
export PATH=$(pwd)/foldseek/bin/:$PATH
```

**Linux with GPU Support:**

```bash
# Requires glibc >= 2.17 and NVIDIA driver >= 525.60.13
wget https://mmseqs.com/foldseek/foldseek-linux-gpu.tar.gz
tar xvfz foldseek-linux-gpu.tar.gz
export PATH=$(pwd)/foldseek/bin/:$PATH

# Also install GPU dependencies
pip install -e ".[gpu]"
```

**MacOS:**

```bash
wget https://mmseqs.com/foldseek/foldseek-osx-universal.tar.gz
tar xvzf foldseek-osx-universal.tar.gz
export PATH=$(pwd)/foldseek/bin/:$PATH
```

Note: For permanent installation, add the Foldseek path to your shell configuration file (.bashrc, .zshrc, etc.):

```bash
echo 'export PATH="/path/to/foldseek/bin:$PATH"' >> ~/.bashrc
source ~/.bashrc
```

</details>

## Installing CD-HIT

ProFuSE uses [CD-HIT](https://github.com/weizhongli/cdhit) to cluster protein sequences and remove redundancy. You can
install it using Conda (recommended) or build it manually.

### Using Conda (Linux or macOS) - Recommended

```bash 
conda install -c bioconda -c conda-forge cd-hit
```

<details> 
<summary><strong style="font-size: 1.1em;">Manual  Installation - Advanced (click to expand)</strong></summary>
<br>

```bash
# Download and extract the source code
wget https://github.com/weizhongli/cdhit/archive/refs/tags/V4.8.1.tar.gz
tar -xzvf V4.8.1.tar.gz
cd cdhit-4.8.1

# Compile the binary
make

# (Optional) Add to PATH for global access
export PATH=$(pwd):$PATH
```

For permanent access, add CD-HIT to your shell configuration file (e.g., .bashrc, .zshrc):

```bash
echo 'export PATH="/path/to/cdhit:$PATH"' >> ~/.zshrc
source ~/.zshrc
```
</details>

After installation, the profuse command-line tool should be available on your system.

## Using Docker

ProFuSE provides Docker images for both GPU and CPU-only environments.

### Testing Docker Installation

To verify your Docker installation:

```bash
# Test CPU version
docker-compose run profuse-cpu profuse --help

# Test GPU version (if available)
docker-compose run profuse profuse nvidia-smi

# Run all tests
./test_docker.sh
```

The test script will verify:

- Basic CLI functionality
- Required installations
- Data volume mounting
- GPU availability (if applicable)

### GPU Version

```bash
# Build and run with GPU support
docker-compose up profuse

# Or run specific commands
docker-compose run profuse profuse download-dataset --uniprot 2023_01 --go-evidence-codes EXP,IDA
```

### CPU Version

```bash
# Build and run CPU-only version
docker-compose up profuse-cpu

# Or run specific commands
docker-compose run profuse-cpu profuse evaluate benchmark pdbch predictions/
```

The data directory is mounted at `/data` inside the container. Use this path for input/output operations.

