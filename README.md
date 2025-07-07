# ProFuSE

#### A Benchmarking Library for Structure-based Protein Function Prediction

[![PyPI](https://img.shields.io/pypi/v/template-repo)](https://pypi.org/project/template-repo/)
[![Conda](https://img.shields.io/conda/v/conda-forge/template-repo?label=conda&color=success)](https://anaconda.org/conda-forge/template-repo)
[![PyPI - Downloads](https://img.shields.io/pypi/dm/template-repo)](https://pypi.org/project/template-repo/)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/template-repo)](https://pypi.org/project/template-repo/)
[![Code license](https://img.shields.io/badge/Code%20License-MIT-green.svg)](https://github.com/boun-tabi-lmt/blob/main/LICENSE)
[![GitHub Repo stars](https://img.shields.io/github/stars/boun-tabi-lifelu/template-repo)](https://github.com/boun-tabi-lifelu/template-repo/stargazers)
[![arXiv](https://img.shields.io/badge/arxiv-ID.svg)](https://arxiv.org/pdf/<arxiv-ID>.pdf)

## Table of Contents

- [Overview](#overview)
- [Installation](#installation-guide)
    - [ProFuse Library Installation](#profuse-library-installation)
    - [Installing Foldseek](#installing-foldseek)
        - [Using Conda (Recommended)](#using-conda-recommended)
        - [Manual Installation (click to expand)](#manual-installation-click-to-expand)
    - [Using Docker](#using-docker)
        - [Testing Docker Installation](#testing-docker-installation)
        - [GPU Version](#gpu-version)
        - [CPU Version](#cpu-version)
    - [Installing CD-HIT](#installing-cd-hit)
        - [Using Conda (Linux or macOS)](#using-conda-linux-or-macos)
        - [Manual Installation (Advanced)](#manual-installation-advanced)
- [Quick Start](#quick-start)
    - [Download Dataset](#1-download-dataset)
    - [Create Dataset](#2-create-dataset)
    - [Create Split](#3-create-split)
    - [Evaluate Predictions](#4-evaluate-predictions)

## Overview

ProFuse provides a standardized framework for:

- Collecting protein structure and sequence data from multiple sources (e.g., UniProt, PDB, AlphaFold DB).
- Filtering data using Gene Ontology (GO) evidence codes.
- Creating curated datasets for function prediction tasks.
- Splitting datasets (random, temporal, species-based, sequence similarity, structural similarity) for fair and
  reproducible benchmarking.
- Evaluating model performance with multiple metrics (Fmax, Smin, AUPR, AUC, etc.).

The goal is to streamline and unify the process of benchmarking structure-based protein function prediction methods,
ensuring that different tools can be directly compared on identical datasets and splits.

## Installation Guide

### Profuse Library Installation

"pip install -e ." command works with python 3.10+ versions to satisfy this condition you can open a virtual environment
inside the project directory. You can use [conda](https://repo.anaconda.com/miniconda/) to create a virtual environment.

```bash
conda create -n <env_name> python=<version>
```

```bash
conda create -n py310 python=3.10
conda activate py310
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

### Installing Foldseek

ProFuSE requires Foldseek for structural similarity calculations. Install it based on your system:

#### Using Conda (Recommended)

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

### Using Docker

ProFuSE provides Docker images for both GPU and CPU-only environments.

#### Testing Docker Installation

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
- Foldseek installation
- Data volume mounting
- GPU availability (if applicable)

#### GPU Version

```bash
# Build and run with GPU support
docker-compose up profuse

# Or run specific commands
docker-compose run profuse profuse download-dataset --uniprot 2023_01 --go-evidence-codes EXP,IDA
```

#### CPU Version

```bash
# Build and run CPU-only version
docker-compose up profuse-cpu

# Or run specific commands
docker-compose run profuse-cpu profuse evaluate benchmark pdbch predictions/
```

The data directory is mounted at `/data` inside the container. Use this path for input/output operations.

### Installing CD-HIT

ProFuSE uses [CD-HIT](https://github.com/weizhongli/cdhit) to cluster protein sequences and remove redundancy. You can
install it using Conda (recommended) or build it manually.

#### Using Conda (Linux or macOS)

```bash 
conda install -c bioconda -c conda-forge cd-hit
```

#### Manual Installation (Advanced)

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

After installation, the profuse command-line tool should be available on your system.

## Quick Start

1. Download a protein dataset (UniProt, PDB, AlphaFold, etc.)
2. Create a curated dataset by filtering with GO evidence codes and removing incomplete structures
3. Split the dataset for fair and reproducible benchmarking
4. Evaluate your structure-based protein function prediction models on the curated splits

### Commands

#### 1. Download Dataset

The `download-dataset` command retrieves protein sequences, GO annotations, and structural data using a schema-based system compatible with UniProt, GO, PDB, and AlphaFoldDB. It supports versioned and structured downloads for downstream protein function/structure analysis.

```bash
profuse download-dataset \
  [--uniprot-version <UNIPROT_VERSION>] \
  [--go-version <GO_VERSION>] \
  [--dataset-file <EXISTING_DATASET>] \
  [--structure-format <pdb|mmcif|cif|bcif>] \
  [--output-dir <OUTPUT_DIRECTORY>] \
  [--max-workers <NUM>] \
  [--afdb-version <AFDB_VERSION>]
```

- `--uniprot-version <UNIPROT_VERSION>`: Specify the UniProt release version (e.g., 2023_01)
- `--go-version <GO_VERSION>`: Download Gene Ontology `.obo` file from the official GO release archive
  (e.g., 2024-11-03)
- `--dataset-file <PATH>` : Path to an existing dataset (JSON or Pickle) to use for downloading structures
- `--structure-format <FORMAT>` : Format for PDB structures (pdb, mmcif, cif, bcif). Default: pdb
- `--output-dir <DIR>` : Where to store downloaded files. Default: data/downloads/
- `--max-workers <NUM>` : Number of threads for parallel structure downloads. Default: 8
- `--afdb-version <NUM>`: AlphaFold DB version. Default: 4

#### Examples

Download UniProt and GO annotations:

```bash
profuse download-dataset \
    --uniprot-version 2010_01
```

Download AlphaFold structures:

```bash
profuse download-dataset \ 
    --uniprot-version 2010_01 \
    --afdb-version 3
```

Download Gene Ontology file:

```bash
profuse download-dataset --go-version 2024-11-03
```

Download structures from existing dataset:
```bash
profuse download-dataset \
    --dataset-file data/datasets/dataset.json \
    --download-structures
```

### Notes

- The downloaded data are organized under a versioned directory, (e.g, uniprot_release_2010_01/)
- You *can* mix multiple flags in a single command **after** the filtered dataset has been created.

Example — all flags in one go

```bash
profuse download-dataset \
  --uniprot 2023_01 \
  --afdb-version 4 \
  --go-version 2024-11-03
```

#### 2. Create Dataset

```bash
profuse create-dataset \
    --uniprot-version <UNIPROT_VERSION> \
    --go-version <GO_VERSION> \
    --evidence-codes EXP,IDA,IPI \
    --output-dir <OUTPUT_DATASET_PATH>
    --structure-source pdb, afdb \
    --download-structures \
    --extract-pdb-chains \
    --structure-format pdb, mmcif, cif, bcif \
```

- `--uniprot-version <UNIPROT_VERSION>`: Specify the UniProt release version (e.g., 2023_01)
- `--go-version <GO_VERSION>`: Download Gene Ontology `.obo` file from the official GO release archive
  (e.g., 2024-11-03)
- `--evidence-codes EXP,IDA,IPI`: Filter proteins by specific GO evidence codes
- `--structure-source pdb`: Structure source for dataset (pdb or afdb)
- `--download-structures`: Download PDB and AlphaFold structures
- `--extract-pdb-chains`: Extract sequences at the PDB chain level
- `--structure-format`: Format for downloaded structures (pdb, mmcif, cif, bcif)

#### Examples

Create a sequence-only dataset with experimental evidence codes:

```bash
profuse create-dataset \
    --uniprot-version 2024_04 \
    --go-version 2024-11-03 \
    --evidence-codes EXP \
    --sequence-only \
```

Create a dataset with AlphaFold structures:

```bash
profuse create-dataset \
    --uniprot-version 2024_04 \
    --structure-source afdb \
    --download-structures \
```

#### 3. Create Split

```bash
profuse create-split <SPLIT_TYPE> \
    --dataset <DATASET_PATH> \
    --output <SPLIT_OUTPUT_PATH> \
    [--test-ratio <FLOAT>] \
    [--val-ratio <FLOAT>] \
    [--seed <INT>] \
    [--thresholds <FLOAT> ...] \
    [--species <SPECIES>] \
    [--test-species <TEST_SPECIES>]
```

Supported `<SPLIT_TYPE>` values include:

- `random`: Randomly partition proteins into training, validation, and test sets
- `temporal`: Split based on release or publication date
- `species`: Group by organism/taxonomy to ensure no overlap across splits
- `sequence_similarity`: Cluster proteins by sequence similarity (e.g., 40% ID threshold) before splitting
- `structural_similarity`: Cluster proteins by structural similarity (e.g., RMSD thresholds, structural alignments) to
  avoid overlap across splits

Example usage:

```bash
profuse create-split random \
    --dataset my_dataset.json \
    --output splits/random_split.json
```

#### 4. Evaluate Predictions

Evaluate model predictions against benchmark datasets:

```bash
profuse evaluate benchmark <DATASET> <PREDICTIONS_DIR> [--output OUTPUT_PATH]
```

- `<DATASET>`: Name of the benchmark dataset (e.g., 'pdbch', 'afch')
- `<PREDICTIONS_DIR>`: Directory containing model prediction files
- `--output, -o`: Optional path to save evaluation results as JSON

Example usage:

```bash
# Evaluate models on PDB chain benchmark
profuse evaluate benchmark pdbch predictions/

# Evaluate and save results
profuse evaluate benchmark afch predictions/ -o results/afch_eval.json
```

##### Prediction File Format

Model predictions should be provided as CSV files in the predictions directory, with one file per model:

```csv
protein_id,go_term_id,probability
1abc_A,GO:0003674,0.95
1abc_A,GO:0005575,0.82
...
```

##### Evaluation Metrics

The evaluation command calculates several standard metrics:

- **Fmax**: Maximum F1 score across different probability thresholds
- **AUPR**: Area Under the Precision-Recall Curve
- **AUC**: Area Under the ROC Curve

Example output:

```
model_name:
  fmax: 0.7523
  fmax_threshold: 0.4200
  aupr: 0.6891
  auc: 0.8234
```

##### Benchmark Datasets

Available benchmark datasets:

- `pdbch`: PDB chain-level benchmark
- `afch`: AlphaFold chain-level benchmark

### Usage Examples

Download with GO Evidence Codes:

```bash
profuse download-dataset \
    --uniprot 2023_01 \
    --go-evidence-codes EXP,IDA
```

Create a PDB-based Dataset:

```bash
profuse create-dataset pdb_ch \
    --input data/uniprot_2023_01_raw/ \
    --output data/pdb_ch_dataset.json
```

Generate a Structural Similarity Split:

```bash
profuse create-split structural_similarity \
    --dataset data/pdb_ch_dataset.json \
    --output splits/pdb_ch_structural_split.json
```

### Data Flow Overview

Below is a simplified representation of the ProFuse data flow:

1. **Data Collection**
    - UniProt sequences and GO annotations
    - PDB / AlphaFold structures
    - Filter by GO evidence codes

2. **Dataset Creation**
    - Combine sequence + structure data
    - Perform any cleaning, normalization, or advanced filtering (e.g., resolution, coverage)

3. **Splits**
    - Random or Temporal splits
    - Species-based or Similarity-based splits
    - Ensures reproducibility and fair comparison of methods

4. **Model Training**
    - Users can train GVP-GNN, ESM, GCN, or any other method on the resulting splits

5. **Evaluation**
    - Evaluate predictions with metrics like Fmax, Smin, AUPR, AUC, etc.

### Evaluation Metrics

ProFuse supports multiple metrics commonly used in protein function prediction:

- Fmax (Maximum F-Score)
- Smin (Semantic distance-based measure)
- AUPR (Area Under Precision-Recall Curve)
- AUC (Area Under ROC Curve)

You can configure these metrics via ProFuse's settings file or command-line flags (to be detailed in the official docs).

## Documentation

The documentation is hosted at [profuse.boun-tabi-lifelu.github.io](https://profuse.boun-tabi-lifelu.github.io/).

### Building Documentation Locally

To build the documentation locally:

```bash
# Install documentation dependencies
pip install -e ".[docs]"

# Build the docs
cd docs
make html
```

The documentation will be available in `docs/_build/html/index.html`.

### Deploying Documentation

The documentation is automatically deployed to GitHub Pages through GitHub Actions whenever changes are pushed to the
main branch. The process:

1. Push your changes to the main branch:
```bash
   git add .
   git commit -m "Update documentation"
   git push origin main
```

2. GitHub Actions will:
    - Build the documentation
    - Deploy to the gh-pages branch
    - Make it available at profuse.boun-tabi-lifelu.github.io

You can monitor the deployment status in the GitHub Actions tab of the repository.

#### Manual Deployment (if needed)

1. Build the documentation
2. Push to the gh-pages branch:
```bash
cd docs/_build/html
git init
git add .
git commit -m "Deploy documentation"
git push -f origin HEAD:gh-pages
```

Note: Manual deployment should rarely be necessary as the automated process handles this for you.

## Tests

To run the tests:

```bash
pytest tests/
```

For coverage report:

```bash
pytest --cov=profuse tests/
```

## License

ProFuse is released under the MIT License, making it freely available for academic and commercial use. We encourage
contributions from the community to expand and refine the library.

## Reference

If you use this repository, please cite the following related [paper]():

```bibtex
@article{,
  title={},
  author={},
  journal={},
  year={},
  publisher={}
}
```

