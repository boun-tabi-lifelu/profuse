# Dataset Download Tutorial

This tutorial provides a comprehensive guide to downloading datasets for protein function prediction tasks using the `profuse download-dataset` command. The command supports downloading raw UniProt data, Gene Ontology (GO) annotations, and protein structure files from PDB or AlphaFold DB. Additionally, pre-configured datasets from specific benchmarking studies, such as CAFA5 and BlastKNN, can be downloaded directly for immediate use.

## Overview

The `profuse download-dataset` command simplifies the process of retrieving raw source files and benchmark assets. Curated filtering, including evidence-code filtering, belongs in `profuse create-dataset`. For benchmarking purposes, pre-configured datasets like CAFA5 and BlastKNN are readily available, enabling researchers to quickly access standardized datasets for model evaluation.

## Pre-Configured Benchmark Datasets

### 1. CAFA5 Dataset
The CAFA5 dataset is a widely used benchmark for protein function prediction. It includes curated protein sequences and annotations for evaluating model performance.
```bash
profuse download-dataset \
  --benchmark cafa5
```
- **Use Case**: Benchmarking models on the CAFA5 challenge dataset.
- **Output**: The dataset is stored in the specified `--output-dir`.

### 2. BlastKNN Dataset
The BlastKNN dataset provides protein sequences and annotations for evaluating models using sequence similarity-based approaches.
```bash
profuse download-dataset \
  --benchmark blast_knn
```
- **Use Case**: Evaluating models that rely on sequence similarity metrics.
- **Output**: The dataset is stored in the specified `--output-dir`.

### 3. Released profuse Benchmarks
The benchmarks of the ProFuSE paper are released as archives in the Hugging Face dataset repository
[lifelu/profuse-datasets](https://huggingface.co/datasets/lifelu/profuse-datasets): `profuse-cafa5` and its
label-space variants (`profuse-cafa5-l-min10`, `profuse-cafa5-l-min50`), the train/validation repartitions
(`..._random_tv`, `..._seqsim_s30_tv`), the `profuse-cafa3-l-min10` / `-l-min50` family, and `cafa5-official-nklk`.
The other benchmark archives (`cafa3`, `cafa4`, `cafa5`, `cafa6`, `blast_knn`, `profuse-blastknn`) are downloaded from
the same repository.
```bash
profuse download-dataset \
  --benchmark profuse-cafa5,profuse-cafa5-l-min10
```
- **Use Case**: Training and scoring on the benchmarks of the paper (`experiments/README.md`).
- **Output**: Each archive is unpacked into `data/benchmarks/<name>/`.

### 4. Multiple Benchmarks
You can download multiple benchmark datasets at once by providing a comma-separated list:
```bash
profuse download-dataset \
  --benchmark cafa5,blast_knn
```
- **Use Case**: Download multiple standardized datasets for comprehensive model evaluation.
- **Output**: All specified datasets are stored in the `--output-dir`.

These pre-configured datasets eliminate the need for manual data preparation, allowing researchers to focus on model development and evaluation.

## Example Workflows

### 1. Download UniProt Data
Retrieve protein sequence and annotation data from a specific UniProt release.
```bash
profuse download-dataset \
  --uniprot-version 2024_04
```

### 2. Download GO Annotations
Retrieve Gene Ontology (GO) structure and term definitions.
```bash
profuse download-dataset \
  --go-version 2024-11-03
```

### 3. Download GOA Data
Retrieve Gene Ontology Annotation (GOA) files for functional annotations.
```bash
profuse download-dataset \
  --goa-version 2023-12-04
```

### 3a. Download SIFTS Mappings
Retrieve SIFTS mappings that map UniProt entries to PDB structures.
```bash
profuse download-dataset \
  --sifts
```

### 4. Download Current UniProt FASTA Dataset
Retrieve the latest UniProt FASTA sequences.
```bash
profuse download-dataset \
  --current-fasta
```

### 5. Download Structures for an Existing Dataset
Retrieve PDB or AlphaFold structures for proteins in an existing dataset.
```bash
profuse download-dataset \
  --dataset-file data/benchmarks/datasets/dataset.json
```

### 5a. Download UniProt Data with Structure Filtering
Retrieve UniProt data and filter by structure source (PDB or AlphaFold) using SIFTS mappings.
```bash
profuse download-dataset \
  --uniprot-version 2024_04 \
  --sifts \
  --structure-source pdb \
  --structure-strategy best_pdb
```

### 6. Build a Curated Dataset with Evidence Filtering
Download raw files first, then create a filtered dataset in the dataset-creation step.
```bash
profuse download-dataset --goa-version 2023-12-04
profuse create-dataset --name exp_goa --goa-version 2023-12-04 --evidence-codes "EXP,IDA"
```

## 🔧 Command Parameters

The `profuse download-dataset` command supports the following parameters:

- `--uniprot-version`: (optional)
  UniProt release version (e.g., `2024_04`). Downloads SwissProt `.dat` files containing protein sequence and annotation data.

- `--go-version`: (optional)
  Gene Ontology release version (e.g., `2024-11-03`). Downloads ontology structure and term definitions used to classify protein function.

- `--goa-version`: (optional)
  Gene Ontology Annotation release version (e.g., `2023-12-04`). Downloads GOA files providing functional annotations for proteins.

- `--sifts`: (flag)
  If set, downloads SIFTS mappings for UniProt to PDB structures. Useful for mapping proteins to their structural data.

- `--current-fasta`: (flag)
  Downloads the current UniProt FASTA dataset. Useful for obtaining the latest sequences.

- `--benchmark`: (optional)
  Download benchmark dataset(s). Accepts a comma-separated list (e.g., `cafa5`, `blast_knn`, or `cafa5,blast_knn`). Available benchmarks can be listed with `profuse benchmark list`.

- `--dataset-file`: (optional)
  Path to an existing protein dataset (JSON or pickle format) containing protein records. Structures will be downloaded for the proteins in this dataset if provided.

- `--output-dir`: (optional, default: `data/raw` or `$PROFUSE_DATA_DIR/raw`)
  Directory to store downloaded data.

- `--structure-format`: (optional, default: `pdb`)
  Format to use when downloading PDB structures. Options: `pdb`, `mmcif`, `cif`, `bcif`.

- `--max-workers`: (optional, default: `8`)
  Number of parallel workers for downloading structures.

- `--afdb-version`: (optional, default: `4`)
  Version of AlphaFold DB to use.

- `--structure-source`: (optional)
  If set, keep only structures from the chosen source when filtering datasets. Options: `pdb`, `afdb`. Omit for mixed sources or sequence-only mode. Requires `--sifts` flag when used with UniProt downloads.

- `--structure-strategy`: (optional, default: `best_pdb`)
  Strategy for selecting structures when multiple are available. Currently only `best_pdb` is supported, which selects the best quality PDB structure.

## Notes

- The command downloads raw source files and benchmark assets. Use `profuse create-dataset` for curated filtering.
- If `--dataset-file` is provided, structures will be downloaded for the proteins in the dataset.
- `--uniprot-version`, `--go-version`, and `--goa-version` are optional but provide version control for reproducibility.

## Troubleshooting

### Common Issues

1. **FileNotFoundError: dataset.json not found**: Ensure the `--dataset-file` path is correct and the file exists.

2. **Need evidence-code filtering**: Use `profuse create-dataset --evidence-codes ...` after downloading the raw files.

3. **Slow downloads**: Increase the `--max-workers` parameter or ensure a faster network connection.

4. **Output directory already exists**: Delete or rename the directory before re-running:
     ```bash
     rm -rf data/raw/<subdir>/
     ```

## Hydra-Based Data Downloads

While ProFuSE primarily uses CLI commands for downloading data, the downloaded data is automatically integrated with Hydra-based pipelines for dataset creation and splitting.

### Integration with Hydra Pipelines

When you use Hydra pipelines (e.g., `python -m profuse.data_pipeline pipeline=cafa5`), the pipeline automatically handles data downloads if files are not cached:

**Automatic Download Workflow:**

```bash
# This command automatically:
# 1. Checks if GOA data exists for specified versions
# 2. Downloads missing GOA releases
# 3. Downloads sequence data (SwissProt, CAFA5)
# 4. Creates datasets with downloaded data
# 5. Creates splits
python -m profuse.data_pipeline pipeline=cafa5
```

**What Gets Downloaded:**

For CAFA5 pipeline:
- GOA releases: 2022-11-17, 2023-07-12, 2023-12-04
- Sequence sources: current-swissprot, cafa5
- GO ontology (if needed for validation)

For BlastKNN pipeline:
- GOA releases: 2022-11-17, 2023-07-12
- Sequence sources: current-swissprot, cafa5

### Manual Pre-Download for Pipelines

If you want to pre-download data before running pipelines (useful for offline work or slow networks):

```bash
# Pre-download GOA data for CAFA5
profuse download-dataset --goa-version 2022-11-17
profuse download-dataset --goa-version 2023-07-12
profuse download-dataset --goa-version 2023-12-04

# Pre-download current SwissProt FASTA
profuse download-dataset --current-fasta

# Pre-download CAFA5 benchmark
profuse download-dataset --benchmark cafa5

# Now run pipeline (will use cached data)
python -m profuse.data_pipeline pipeline=cafa5
```

### Caching and Data Management

**Data Location:**
- Downloaded data is cached in `$PROFUSE_DATA_DIR/raw/` (default: `data/raw/`)
- Hydra pipelines check cache before downloading
- Cache is shared across all commands and pipelines

**Cache Structure:**
```
data/raw/
├── goa/
│   ├── release_2022-11-17/
│   │   └── goa_uniprot_all.gaf.gz
│   ├── release_2023-07-12/
│   │   └── goa_uniprot_all.gaf.gz
│   └── release_2023-12-04/
│       └── goa_uniprot_all.gaf.gz
├── uniprot/
│   └── current/
│       └── uniprot_sprot.fasta.gz
└── go/
    └── 2024-11-03/
        └── go-basic.obo
```

**Clearing Cache:**
```bash
# Remove specific GOA version
rm -rf $PROFUSE_DATA_DIR/raw/goa/release_2022-11-17/

# Remove all cached data (forces fresh download)
rm -rf $PROFUSE_DATA_DIR/raw/

# Remove specific benchmark
rm -rf $PROFUSE_DATA_DIR/benchmarks/cafa5/
```

### Environment Configuration

Set custom data directory for all downloads and pipelines:

```bash
# Set environment variable
export PROFUSE_DATA_DIR=/data/profuse

# Or use in config (profuse/conf/env/default.yaml)
paths:
  data_dir: /data/profuse
  output_dir: ./outputs
```

All download commands and Hydra pipelines will respect this setting.

### Example: Complete Workflow with Pre-Downloads

```bash
# Step 1: Set data directory
export PROFUSE_DATA_DIR=/data/profuse

# Step 2: Pre-download all required data
profuse download-dataset --goa-version 2022-11-17
profuse download-dataset --goa-version 2023-07-12
profuse download-dataset --goa-version 2023-12-04
profuse download-dataset --current-fasta
profuse download-dataset --benchmark cafa5

# Step 3: Run pipeline (uses cached data)
python -m profuse.data_pipeline pipeline=cafa5 \
  dataset_creation.processing.max_workers=16

# Step 4: Train model
python -m profuse.train model=esm_mlp_preset dataset=profuse-cafa5
```

This approach is recommended for:
- Offline or air-gapped environments
- Slow network connections
- Reproducible research pipelines
- CI/CD workflows

## Next Steps

After downloading your dataset, you can proceed with the following steps:

1. **Dataset Creation**:
   Use the downloaded data to create curated datasets with the `profuse create-dataset` command. Refer to the [Dataset Creation Tutorial](dataset_creation.md) for detailed instructions.

2. **Dataset Splitting**:
   Split the curated datasets into train/validation/test subsets using the `profuse create-split` command. Refer to the [Split Tutorial](split_creation.md) for advanced options.

3. **Model Training and Evaluation**:
   Train and evaluate your models using the curated and split datasets. Refer to the [Evaluation Tutorial](evaluation.md) for performance benchmarking.
