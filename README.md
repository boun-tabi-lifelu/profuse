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
    - [Installing Baseline Tools](#installing-baseline-tools)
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
    - [Train a Model](#4-train-a-model)
    - [Evaluate Predictions](#5-evaluate-predictions)
- [Model Architecture](#model-architecture)
    - [Core Components](#core-components)
    - [Available Encoders](#available-encoders)
    - [Available Pooling Methods](#available-pooling-methods)
    - [Available Prediction Heads](#available-prediction-heads)
    - [Training Configuration](#training-configuration)
    - [Training Examples](#training-examples)

## Overview

ProFuse provides a standardized framework for:

- Collecting protein structure and sequence data from multiple sources (e.g., UniProt, PDB, AlphaFold DB).
- Filtering data using Gene Ontology (GO) evidence codes.
- Creating curated datasets for function prediction tasks.
- Splitting datasets (random, temporal, species-based, sequence similarity, structural similarity) for fair and
  reproducible benchmarking.
- Training and evaluating protein function prediction models with flexible architectures.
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
- Required installations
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

### Installing Baseline Tools

ProFuSE includes baseline models that require external alignment tools. These tools are optional but recommended for using baseline comparison methods:

#### BLAST+ (for BlastBaseline)

**Using Conda (Recommended):**
```bash
conda install -c bioconda blast
```

**Manual Installation:**
- Download from [NCBI BLAST+](https://blast.ncbi.nlm.nih.gov/Blast.cgi?PAGE_TYPE=BlastDocs&DOC_TYPE=Download)
- Extract and add to PATH, or specify full path in code:
```python
from profuse.models.baselines.blast import BlastBaseline
# Option 1: Use PATH
baseline = BlastBaseline()  # Uses 'blastp' from PATH

# Option 2: Specify full path
baseline = BlastBaseline(blast_exe="/path/to/blastp")
```

#### Diamond (for DiamondBaseline)

**Using Conda (Recommended):**
```bash
conda install -c bioconda diamond
```

**Manual Installation:**
- Download from [Diamond GitHub](https://github.com/bbuchfink/diamond)
- Add to PATH or specify full path:
```python
from profuse.models.baselines.diamond import DiamondBaseline
baseline = DiamondBaseline(diamond_exe="/path/to/diamond")
```

#### MMseqs2 (for MMSeqs2Baseline)

**Using Conda (Recommended):**
```bash
conda install -c bioconda mmseqs2
```

**Manual Installation:**
- Download from [MMseqs2 GitHub](https://github.com/soedinglab/MMseqs2)
- Add to PATH or specify full path:
```python
from profuse.models.baselines.mmseqs2 import MMSeqs2Baseline
baseline = MMSeqs2Baseline(mmseqs_exe="/path/to/mmseqs")
```

**Note:** All baseline tools support both automatic PATH detection and explicit path specification. If tools are not in PATH, ProFuSE will provide informative error messages with installation suggestions.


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
  [--goa-version <GOA_VERSION>] \
  [--current-fasta] \
  [--cafa5] \
  [--blast-knn] \
  [--dataset-file <EXISTING_DATASET>] \
  [--output-dir <OUTPUT_DIRECTORY>] \
  [--dataset-name <DATASET_NAME>] \
  [--evidence-codes EXP,IDA,IPI] \
  [--structure-format <pdb|mmcif|cif|bcif>] \
  [--max-workers <NUM>] \
  [--afdb-version <AFDB_VERSION>]
```

`--uniprot-version`: TEXT
UniProt release version, e.g., '2024_04'.
Downloads SwissProt `.dat` files containing protein sequence and annotation data.

`--go-version`: TEXT
Gene Ontology release version, e.g., '2024-11-03'.
Downloads ontology structure and term definitions used to classify protein function.

`--goa-version`: TEXT
Gene Ontology Annotation release version, e.g., '2023-12-04'.
Downloads GOA files that provide functional annotations for proteins.

`--current-fasta`:
If set, downloads the current UniProt FASTA dataset.
Useful for obtaining the latest sequences.

`--cafa5`:
Downloads the CAFA5 benchmark dataset.

`--blast-knn`:
Downloads the BlastKNN dataset.

`--dataset-file`: TEXT
Path to an existing protein dataset (JSON or pickle format) containing protein records.
Structures will be downloaded for the proteins in this dataset if provided.

`--output-dir`: PATH
Directory to store downloaded data. Defaults to `data/raw` or `$PROFUSE_DATA_DIR/raw` if set.

`--dataset-name`: TEXT
Name for the dataset (used to store filtered annotations for profuse create_dataset).

- `--evidence-codes`:
Comma-separated GO evidence codes to filter (e.g., EXP,IDA,IPI). Only annotations with these codes are retained.

`--structure-format`: [pdb|mmcif|cif|bcif]
Format to use when downloading PDB structures. Defaults to 'pdb'.

`--max-workers`: INTEGER
Number of parallel workers for downloading structures. Default: 8.

`--afdb-version`: INTEGER
Version of AlphaFold DB to use (currently fixed at v4 for most applications).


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

Download GOA data:
```bash
profuse download-dataset \
    --goa-version 2023-12-04
```

Download CAFA5 dataset:
```bash
profuse download-dataset \
    --cafa5
```

Download BLAST KNN dataset:
```bash
profuse download-dataset \
    --blast-knn
```

Download current UniProt FASTA dataset:
```bash
profuse download-dataset --current-fasta
```

Download UniProt data and filter by evidence codes:
```bash
profuse download-dataset \
    --uniprot-version 2024_04 \
    --evidence-codes "EXP,IDA" \
    --dataset-name my_dataset
```

Download everything (UniProt, GO and GOA ) and filter by evidence codes:
```bash
profuse download-dataset \
    --uniprot-version 2024_04 \
    --go-version 2024-11-03 \
    --goa-version 2023-12-04 \
    --evidence-codes EXP,IDA \
    --dataset-file data/benchmarks/datasets/dataset.json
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
    --goa-version <GOA_VERSION> \
    --seq-sources swissprot, cafa5  \
    --evidence-codes EXP,IDA,IPI \
    --output-dir <OUTPUT_DATASET_PATH> \
    --structure-source pdb, afdb \
    --download-structures \
    --extract-pdb-chains \
    --structure-format pdb, mmcif, cif, bcif \
```

- `--name`: (required)
Name for the output dataset. A folder with this name will be created under <output-dir>/benchmarks/ (default: ./data/benchmarks/<name>/).

- `--output-dir`: (default: data/ or $PROFUSE_DATA_DIR/)
Base directory to store all files.

- `--uniprot-version`: (optional)
UniProt release version (e.g., 2024_04). If provided, UniProt data will be downloaded and parsed.

- `--go-version`: (optional)
Gene Ontology (GO) release date (e.g., 2024-11-03). Used to map GO terms to ontology aspects (MFO/BPO/CCO).

- `--goa-version`: (optional)
Gene Ontology Annotation (GOA) release version (e.g., 2024-01-01).
Downloads GOA annotation files providing functional annotations for UniProt proteins.

- `--seq-sources`: (optional)
Comma-separated list of sequence sources to include when filtering GOA annotations (e.g., swissprot,cafa5).

- `--evidence-codes`: (optional)
Comma-separated GO evidence codes to filter (e.g., EXP,IDA,IPI). Only annotations with these codes are retained.

- `--protein-ids-file`: (optional)
Path to a file containing UniProt accessions:

    - TXT: one ID per line (#-prefixed lines ignored)

    - CSV: must contain a "uid" column

- `--structure-source`: (optional) [pdb|afdb]
Restrict to structures from a specific source (pdb or afdb).
Omit this option for sequence-only datasets.

- `--extract-pdb-chains`: (flag)
Extract chain-level sequences for PDB entries (only applies if  `--structure-source pdb`).

- `--download-structures`: (flag)
Download PDB or AlphaFold DB structures referenced by the dataset.

- `--structure-format`: (default: pdb) [pdb|mmcif|cif|bcif]
File format for downloaded PDB structures.

- `--max-workers`: (default: 8)
Number of parallel workers used for structure downloads.

- `--afdb-version`: (default: 4)
AlphaFold DB version hint (reserved for future use).

#### Examples

Create a sequence-only dataset with experimental evidence codes:

```bash
profuse create-dataset \
    --uniprot-version 2024_04 \
    --go-version 2024-11-03 \
    --evidence-codes EXP \
```

Create a dataset with AlphaFold structures:

```bash
profuse create-dataset \
    --uniprot-version 2024_04 \
    --structure-source afdb \
    --download-structures \
```

You can specify the source of the protein sequences and filter by evidence codes
```bash
# Create a dataset from current SwissProt with specific evidence codes
        profuse create-dataset --name swissprot_exp \
        --goa-version 2016-06-08 \
        --evidence-codes EXP,IDA \
        --seq-sources current-swissprot
```

You can specify the protein IDs for the dataset

```bash
# Create a dataset using a list of UniProt IDs from a file
profuse create-dataset \
    --name custom_protein_dataset \
    --protein-ids-file protein_ids.txt \
    --uniprot-version 2024_04 \
    --go-version 2024-11-03 \
    --download-structures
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

#### 4. Train a Model

ProFuSE provides a flexible model architecture for protein function prediction. You can train models using the provided training script:

```bash
python -m profuse.train
```

The training uses Hydra for configuration management. You can customize the training by modifying the configuration files in `profuse/conf/`.

**Basic Training:**

```bash
# Train with default configuration
python -m profuse.train

# Train with custom configuration
python -m profuse.train model=interplm_classifier trainer.max_epochs=20 dataset.batch_size=32
```

**Training with Custom Dataset:**

```bash
python -m profuse.train dataset.path=/path/to/your/dataset.json dataset.format=json dataset.aspect=MFO
```

**Training with GPU:**

```bash
python -m profuse.train trainer.accelerator=gpu trainer.devices=1
```

**Training with Multiple GPUs:**

```bash
python -m profuse.train trainer.accelerator=gpu trainer.devices=4 trainer.strategy=ddp
```

#### 5. Evaluate Predictions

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


## Model Architecture

ProFuSE provides a modular and extensible model architecture for protein function prediction. The architecture consists of several key components that can be mixed and matched to create custom models.

### Core Components

The model architecture is built around these core components:

1. **Protein Encoder**: Encodes protein sequences or structures into embeddings
2. **Pooling**: Aggregates residue-level embeddings to protein-level representations
3. **Prediction Head**: Maps protein embeddings to function predictions
4. **GO Encoder** (Optional): Encodes GO terms for multi-modal learning
5. **Fusion** (Optional): Combines different modalities

### Available Encoders

#### Sequence Encoders

- **ESM Protein Encoder**: Uses ESM-2 models for sequence encoding
  ```yaml
  protein_encoder:
    _target_: profuse.models.encoders.sequence.esm.ESMProteinEncoder
    model: ESM-2-8M  # or ESM-2-35M, ESM-2-150M
    path: ~/.cache/profuse/esm
  ```

- **InterPLM Encoder**: Uses InterPLM for sequence encoding
  ```yaml
  protein_encoder:
    _target_: profuse.models.encoders.sequence.interplm.InterPLMEncoder
    model: ESM2-650M
    layer: 24
    path: ~/.cache/profuse/interplm
  ```

#### Structure Encoders


### Available Pooling Methods

- **Mean Pooling**: Simple mean aggregation
  ```yaml
  pooling:
    _target_: profuse.models.pooling.base.MeanPooling
  ```

- **Max Pooling**: Maximum value aggregation
  ```yaml
  pooling:
    _target_: profuse.models.pooling.base.MaxPooling
  ```


### Available Prediction Heads

- **Function Prediction Head**: Standard classification head
  ```yaml
  heads:
    - _target_: profuse.models.prediction_heads.classifier.FunctionPredictionHead
      input_dim: 320
      output_dim: ${dataset.num_classes}
      hidden_dims: [100, 100]
      dropout: 0.1
      activation: relu
  ```


### Training Configuration

ProFuSE uses Hydra for configuration management. The main configuration files are located in `profuse/conf/`:

#### Model Configuration

```yaml
# profuse/conf/model/default_model.yaml
_target_: profuse.models.base_model.BaseModel

protein_encoder:
  _target_: profuse.models.encoders.sequence.esm.ESMProteinEncoder
  model: ESM-2-8M
  path: ~/.cache/profuse/esm
 
pooling:
  _target_: profuse.models.pooling.base.MeanPooling

heads:
  - _target_: profuse.models.prediction_heads.classifier.FunctionPredictionHead
    input_dim: 320
    output_dim: ${dataset.num_classes}
    hidden_dims: [100, 100]

go_encoder: null 
fusion: null
```

#### Dataset Configuration

```yaml
# profuse/conf/dataset/cafa5.yaml
path: data/cafa5
format: cafa5
aspect: MFO
dataset_type: sequence
batch_size: 16
num_workers: 4
report_stats: true
device: null
num_classes: null
```

#### Trainer Configuration

```yaml
# profuse/conf/trainer/default.yaml
default_root_dir: logs
min_epochs: 1 # prevents early stopping
max_epochs: 10
accelerator: cpu
check_val_every_n_epoch: 1
deterministic: False
num_sanity_val_steps: 2
```

#### Optimizer Configuration

```yaml
# profuse/conf/optimizer/adamw.yaml
_target_: torch.optim.AdamW
lr: 0.001
weight_decay: 0.01
betas: [0.9, 0.999]
```



### Training Examples

#### Example 1: Basic ESM Model Training

```bash
# Train a basic ESM model on CAFA5 MFO data
python -m profuse.train \
  model=default_model \
  dataset.path=data/cafa5 \
  dataset.aspect=MFO \
  trainer.max_epochs=20 \
  trainer.accelerator=gpu
```

#### Example 2: Multi-Modal Training with GO Encoder

```yaml
# Custom configuration for multi-modal training
model:
  _target_: profuse.models.base_model.BaseModel
  
  protein_encoder:
    _target_: profuse.models.encoders.sequence.esm.ESMProteinEncoder
    model: ESM-2-8M
    path: ~/.cache/profuse/esm
  
  pooling:
    _target_: profuse.models.pooling.base.MeanPooling
  
  go_encoder:
    _target_: profuse.models.encoders.go.ESMGOEncoder
    model: ESM-2-8M
    path: ~/.cache/profuse/esm
  
  fusion:
    crossmodal:
      _target_: profuse.models.fusion.cross_attention.CrossAttentionFusion
      hidden_dim: 320
      num_heads: 8
  
  heads:
    - _target_: profuse.models.prediction_heads.classifier.FunctionPredictionHead
      input_dim: 320
      output_dim: ${dataset.num_classes}
      hidden_dims: [100, 100]
```

```bash
# Train with custom configuration
python -m profuse.train --config-path custom_config.yaml
```


### Model Checkpointing and Loading

#### Saving Models

Models are automatically saved during training. You can also save models manually:

```python
from profuse.models.base_model import BaseModel

# Save model
model.save(config, "checkpoints/my_model/", "model.pt")
```

#### Loading Models

```python
from profuse.models.base_model import BaseModel

# Load model
model = BaseModel.load_from_dir("checkpoints/my_model/", "model.pt")
```

#### Loading for Inference

```python
from profuse.models.lightning_module import BaseLightningModule

# Load trained model
module = BaseLightningModule.load_from_dir("checkpoints/my_model/")

# Make predictions
predictions = module.predict_step(batch, batch_idx=0)
```

### Advanced Training Features

#### Learning Rate Scheduling

```yaml
# profuse/conf/scheduler/cosine.yaml
_target_: torch.optim.lr_scheduler.CosineAnnealingLR
T_max: ${trainer.max_epochs}
eta_min: 0.0001
```

```bash
python -m profuse.train scheduler=cosine
```

#### Multi-GPU Training

```bash
python -m profuse.train trainer.accelerator=gpu trainer.devices=4 trainer.strategy=ddp
```

#### Custom Callbacks

```yaml
# profuse/conf/callbacks/early_stopping.yaml
_target_: pytorch_lightning.callbacks.EarlyStopping
monitor: val_loss
patience: 5
mode: min
```

```bash
python -m profuse.train callbacks=early_stopping
```

### Model Evaluation

Note: This is not implemented yet. It will be implemented and revised accordingly. 
After training, you can evaluate your model:


```bash
# Evaluate on test set
python -m profuse.train trainer.test_only=true

# Generate predictions
python -m profuse.inference --model-path checkpoints/my_model/ --dataset-path data/test_dataset.json
```

### Custom Model Development

To create custom models, inherit from the base classes:

```python
from profuse.models.base_model import BaseModel
from profuse.models.encoders.base import BaseProteinEncoder

class CustomEncoder(BaseProteinEncoder):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
    
    def forward(self, batch_input):
        # Custom encoding logic
        return encoded_output

# Use in configuration
model:
  protein_encoder:
    _target_: my_module.CustomEncoder
    input_dim: 128
    hidden_dim: 256
```

This modular architecture allows you to easily experiment with different combinations of encoders, pooling methods, and prediction heads to find the best approach for your specific protein function prediction task.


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