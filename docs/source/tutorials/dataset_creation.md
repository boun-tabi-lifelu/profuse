# Dataset Creation Tutorial

This tutorial provides a comprehensive guide to creating high-quality datasets for protein function prediction tasks. Whether you need sequence-only datasets or multi-modal datasets combining sequence and structure information, the `profuse create-dataset` command offers flexible options to meet your research needs.

## Overview

Dataset creation is a foundational step in preparing data for protein function prediction. The `profuse create-dataset` command simplifies this process by enabling users to generate tailored datasets with advanced filtering options, such as evidence codes and sequence sources. This ensures datasets are optimized for specific research objectives, whether for benchmarking, training, or evaluation.

## Example Workflows

### 1. Sequence-Only Datasets
Create high-quality sequence-only datasets for function prediction tasks.

#### UniProt-based Sequence Dataset
```bash
# Create a sequence-only dataset with experimental evidence codes (JSON format)
profuse create-dataset \
  --name exp_seq_only \
  --uniprot-version 2024_04 \
  --go-version 2024-11-03 \
  --evidence-codes EXP,IDA,IPI
```

#### Save as Parquet for Large Datasets
```bash
# Same dataset saved as Parquet for efficiency
profuse create-dataset \
  --name exp_seq_only \
  --uniprot-version 2024_04 \
  --go-version 2024-11-03 \
  --evidence-codes EXP,IDA,IPI \
  --output-format parquet
```

### 2. Multi-Modal Datasets
Combine sequence and structure information for enhanced predictions.

#### PDB Datasets

```bash
# PDB-only dataset with structure downloads (JSON format)
profuse create-dataset \
  --name pdb_only \
  --uniprot-version 2024_04 \
  --structure-source pdb \
  --download-structures
```

Enhance your dataset by extracting PDB chains:
```bash
profuse create-dataset \
  --name pdb_chains \
  --uniprot-version 2024_04 \
  --structure-source pdb \
  --download-structures \
  --extract-pdb-chains
```

Specify the structure format (e.g., mmCIF) for PDB downloads:
```bash
profuse create-dataset \
  --name pdb_mmcif \
  --uniprot-version 2024_04 \
  --structure-source pdb \
  --download-structures \
  --structure-format mmcif
```

#### AlphaFold DB (AFDB) Datasets

```bash
# AlphaFold-only dataset with Parquet format
profuse create-dataset \
  --name afdb_only \
  --uniprot-version 2024_04 \
  --structure-source afdb \
  --download-structures \
  --output-format parquet
```

Specify the AlphaFold DB version:
```bash
profuse create-dataset \
  --name afdb_v4 \
  --afdb-version 4 \
  --uniprot-version 2024_04 \
  --structure-source afdb \
  --download-structures
```

### 3. GOA-Based Datasets with Sequence Sources

Use GOA annotations combined with sequence sources for flexible dataset creation.

#### SwissProt + Experimental Evidence
Filter datasets by sequence source to ensure data relevance:
```bash
profuse create-dataset \
  --name swissprot_exp \
  --goa-version 2016-06-08 \
  --evidence-codes EXP,IDA \
  --seq-sources current-swissprot
```

#### BlastKNN-Style Dataset (SwissProt + CAFA5)
Combine multiple sequence sources for comprehensive coverage:
```bash
profuse create-dataset \
  --name blastknn_t0 \
  --goa-version 2022-11-17 \
  --evidence-codes EXP,IDA,IPI,IMP,IGI,IEP,TAS,IC,HTP,HDA,HMP,HGI,HEP \
  --seq-sources current-swissprot,cafa5
```

#### CAFA5 Dataset with Filtering
Create CAFA5-compatible datasets with protein filtering:
```bash
profuse create-dataset \
  --name cafa5_t0_filtered \
  --goa-version 2022-11-17 \
  --evidence-codes EXP,IDA,IPI,IMP,IGI,IEP,HTP,HDA,HMP,HGI,HEP,TAS,IC \
  --seq-sources current-swissprot,cafa5 \
  --go-version 2023-01-01 \
  --filter-cafa5 \
  --max-workers 8
```

### 4. Advanced Filtering and Quality Control

#### Full Multi-Modal Dataset with GO Propagation
Combine structures, evidence codes, and GO mapping:
```bash
profuse create-dataset \
  --name full_set \
  --uniprot-version 2024_04 \
  --go-version 2024-11-03 \
  --evidence-codes EXP,IDA,IPI \
  --download-structures \
  --extract-pdb-chains \
  --output-format parquet
```

#### Disable GO Propagation
Create datasets without GO term propagation:
```bash
profuse create-dataset \
  --name no_propagation \
  --uniprot-version 2024_04 \
  --go-version 2024-11-03 \
  --evidence-codes EXP,IDA,IPI \
  --disable-propagation
```

#### Custom GO Strategy for Obsolete Terms
Control how obsolete GO terms are handled:
```bash
profuse create-dataset \
  --name keep_obsolete \
  --uniprot-version 2024_04 \
  --go-version 2024-11-03 \
  --evidence-codes EXP,IDA,IPI \
  --go-strategy keep
```

## 🔧 Command Parameters

The `profuse create-dataset` command supports the following parameters:

- `--name`: (required)
  Name for the output dataset. A folder with this name will be created under `<output-dir>/benchmarks/` (default: `./data/benchmarks/<name>/`).

- `--output-dir`: (default: `data/` or `$PROFUSE_DATA_DIR/`)
  Base directory to store all files.

- `--uniprot-version`: (optional)
  UniProt release version (e.g., `2024_04`). If provided, UniProt data will be downloaded and parsed.

- `--go-version`: (optional)
  Gene Ontology (GO) release date (e.g., `2024-11-03`). Used to map GO terms to ontology aspects (MFO/BPO/CCO).

- `--goa-version`: (optional)
  Gene Ontology Annotation (GOA) release version (e.g., `2024-01-01`).
  Downloads GOA annotation files providing functional annotations for UniProt proteins.

- `--seq-sources`: (optional)
  Comma-separated list of sequence sources to include when filtering GOA annotations (e.g., `swissprot,cafa5`).

- `--evidence-codes`: (optional)
  Comma-separated GO evidence codes to filter (e.g., `EXP,IDA,IPI`). Only annotations with these codes are retained.

- `--protein-ids-file`: (optional)
  Path to a file containing UniProt accessions:

    - TXT: one ID per line (#-prefixed lines ignored)

    - CSV: must contain a `uid` column

- `--structure-source`: (optional) [pdb|afdb]
  Restrict to structures from a specific source (pdb or afdb).
  Omit this option for sequence-only datasets.

- `--extract-pdb-chains`: (flag)
  Extract chain-level sequences for PDB entries (only applies if `--structure-source pdb`).

- `--download-structures`: (flag)
  Download PDB or AlphaFold DB structures referenced by the dataset.

- `--structure-format`: (default: `pdb`) [pdb|mmcif|cif|bcif]
  File format for downloaded PDB structures.

- `--max-workers`: (default: `8`)
  Number of parallel workers used for structure downloads.

- `--afdb-version`: (default: `4`)
  AlphaFold DB version hint (reserved for future use).

- `--output-format`: (default: `json`)
  Output format for the dataset file. Options: `json` (human-readable nested format) or `parquet` (efficient columnar format for large datasets).

- `--go-strategy`: (default: `remove`)
  Strategy for handling obsolete GO terms. Options:
  - `remove`: Remove obsolete terms from annotations (default)
  - `replace`: Replace with replaced_by term if available, else remove
  - `keep`: Keep obsolete terms as-is (aspect will be None)

- `--disable-propagation`: (flag)
  If set, disables GO annotation propagation. By default, GO annotations are propagated using the GO ontology.

- `--filter-cafa5`: (flag)
  If set, filters GOA annotations to only include proteins present in the CAFA5 training set and test super set. Useful for creating CAFA5-compatible datasets.

- `--support-threshold`: (optional)
  Minimum protein-level support for GO terms to be retained. Terms with support below this threshold will be pruned.

- `--structure-strategy`: (optional, default: `best_pdb`)
  Strategy for selecting structures when multiple are available. Currently only `best_pdb` is supported.

- `--sifts`: (flag)
  If set, downloads SIFTS mappings for UniProt to PDB structures. Used for mapping proteins to their structural data.

## Notes

- The command automatically handles downloading and parsing of UniProt, GO, GOA, and structure data.
- If `--structure-source` is omitted, only sequence-level datasets are generated.
- `--name` is the only required argument; all others are optional and provide additional filtering or download functionality.
- For GOA-based datasets, use `--seq-sources` to specify which sequence sources to include (e.g., `current-swissprot,cafa5`).
- The `--filter-cafa5` flag automatically downloads the CAFA5 dataset if not present and filters proteins accordingly.
- Use `--output-format parquet` for large datasets to improve storage efficiency and loading speed.
- The `--sifts` flag can be used with UniProt downloads to map proteins to PDB structures via SIFTS mappings.

## Troubleshooting

### Common Issues

1. **CD-HIT executable not found**: CD-HIT is required for sequence filtering. See the [Installation Guide - Installing CD-HIT](../installation.md) for installation instructions.

2. **Foldseek not found**: Required for structural datasets. See the [Installation Guide - Installing Foldseek](../installation.md) for installation instructions.

3. **Output directory already exists**: Delete or rename it before re-running:
     ```
     rm -rf data/benchmarks/<dataset>/
     ```
4. **Slow downloads**: Large UniProt/GOA datasets may result in slow downloads. To improve speed, increase the `--max-workers` parameter or ensure a faster network connection.

## Hydra Pipeline for Dataset Creation

For complex workflows involving multiple datasets or automated pipelines, ProFuSE provides **Hydra-based configuration management**. This approach enables reproducible dataset creation through declarative YAML configurations.

### What is Hydra?

[Hydra](https://hydra.cc/) is a configuration management framework that allows you to:
- Define dataset configurations declaratively in YAML files
- Override parameters from the command line without editing files
- Run parameter sweeps and multi-run experiments
- Maintain reproducible workflows with version-controlled configs

### Using Hydra for Dataset Creation

#### Basic Usage

Instead of using `profuse create-dataset` CLI with many flags, you can use the Hydra-based approach:

```bash
# Create dataset using CAFA5 configuration
python -m profuse.create_dataset dataset_creation=cafa5

# Create dataset using BlastKNN configuration
python -m profuse.create_dataset dataset_creation=blastknn

# Create dataset using custom configuration
python -m profuse.create_dataset dataset_creation=custom
```

#### Configuration Structure

Hydra configurations are stored in `profuse/conf/dataset_creation/`. Here's an example configuration (`cafa5.yaml`):

```yaml
# Dataset metadata
name: cafa5
description: "CAFA5 benchmark with three-way temporal split"
dataset_type: temporal_benchmark

# Data sources
sources:
  goa:
    enabled: true
    versions:
      - "2022-11-17"  # t0 (train)
      - "2023-07-12"  # t1 (val)
      - "2023-12-04"  # t2 (test)
  seq_sources:
    - current-swissprot
    - cafa5

# Filtering criteria
filtering:
  evidence_codes:
    - EXP
    - IDA
    - IPI
    # ... more codes

# Datasets to create
datasets:
  - name: cafa5_t0
    goa_version: "2022-11-17"
    description: "Training reference"
  - name: cafa5_t1
    goa_version: "2023-07-12"
    description: "Validation reference"
  - name: cafa5_t2
    goa_version: "2023-12-04"
    description: "Test reference"

# Processing settings
processing:
  max_workers: 8

# Output settings
output:
  data_dir: ${env.paths.data_dir}
  format: json
  save_statistics: true
```

#### Overriding Configuration Parameters

You can override any configuration parameter from the command line:

```bash
# Override max workers
python -m profuse.create_dataset dataset_creation=cafa5 \
  processing.max_workers=16

# Override evidence codes
python -m profuse.create_dataset dataset_creation=cafa5 \
  filtering.evidence_codes="[EXP,IDA,IPI]"

# Override output directory
python -m profuse.create_dataset dataset_creation=cafa5 \
  output.data_dir=/path/to/custom/dir

# Override output format
python -m profuse.create_dataset dataset_creation=cafa5 \
  output.format=parquet

# Multiple overrides
python -m profuse.create_dataset dataset_creation=cafa5 \
  processing.max_workers=16 \
  output.format=parquet \
  filtering.evidence_codes="[EXP,IDA]"
```

#### Creating Custom Configurations

You can create your own configuration file in `profuse/conf/dataset_creation/my_dataset.yaml`:

```yaml
name: my_custom_dataset
description: "My custom protein function dataset"
dataset_type: custom

sources:
  goa:
    enabled: true
    versions:
      - "2024-01-15"
  seq_sources:
    - current-swissprot

filtering:
  evidence_codes:
    - EXP
    - IDA
    - TAS

datasets:
  - name: my_dataset_v1
    goa_version: "2024-01-15"
    description: "Custom dataset with experimental evidence"

processing:
  max_workers: 8

output:
  data_dir: ${env.paths.data_dir}
  format: json
  save_statistics: true
```

Then use it:

```bash
python -m profuse.create_dataset dataset_creation=my_dataset
```

#### Parameter Sweeps with Multirun

Hydra supports running multiple configurations in parallel:

```bash
# Create datasets with different evidence codes
python -m profuse.create_dataset dataset_creation=cafa5 \
  --multirun \
  filtering.evidence_codes="[EXP,IDA],[EXP,IDA,IPI],[EXP,IDA,IPI,TAS]"

# Create datasets with different GOA versions
python -m profuse.create_dataset dataset_creation=blastknn \
  --multirun \
  'datasets[0].goa_version=2022-11-17,2023-01-01,2023-07-12'

# Sweep over max workers
python -m profuse.create_dataset dataset_creation=cafa5 \
  --multirun \
  processing.max_workers=4,8,16
```

#### Viewing Configuration

Before running, you can inspect the full configuration:

```bash
# Print configuration
python -m profuse.create_dataset dataset_creation=cafa5 --cfg job

# Print configuration with overrides
python -m profuse.create_dataset dataset_creation=cafa5 \
  processing.max_workers=16 \
  --cfg job
```

### Advantages of Hydra Approach

**Reproducibility**
- All parameters documented in version-controlled YAML files
- Easy to share and replicate experimental setups
- Automatic logging of configurations with each run

**Flexibility**
- Override any parameter without editing config files
- Combine multiple config groups (dataset_creation, env, etc.)
- Support for parameter sweeps and grid searches

**Maintainability**
- Clear separation between code and configuration
- Reusable configuration components
- Less error-prone than long command-line arguments

**Workflow Integration**
- Seamless integration with experiment tracking (W&B, MLflow)
- Output directories automatically organized by timestamp
- Easy integration with CI/CD pipelines

### Example: Complete CAFA5 Dataset Creation

```bash
# Create all three CAFA5 time points with custom settings
python -m profuse.create_dataset dataset_creation=cafa5 \
  processing.max_workers=16 \
  output.format=parquet \
  output.data_dir=/data/profuse
```

This single command:
1. Downloads GOA data for three time points (if not cached)
2. Downloads sequence data from SwissProt and CAFA5 (if not cached)
3. Creates three filtered datasets (cafa5_t0, cafa5_t1, cafa5_t2)
4. Applies evidence code filtering
5. Performs quality control checks
6. Saves datasets as Parquet files
7. Generates metadata and statistics
8. Logs all parameters to `outputs/data_pipeline/<timestamp>/`

**Next Steps:**  
Once your dataset is created, you can proceed to splitting and evaluation using the `profuse create-split` and `profuse evaluate` commands. For advanced options and parameter details, see the [Split Tutorial](split_creation.md) and [Evaluation Tutorial](evaluation.md).