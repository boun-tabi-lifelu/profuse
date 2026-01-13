# Dataset Download Tutorial

This tutorial provides a comprehensive guide to downloading datasets for protein function prediction tasks using the `profuse download-dataset` command. The command supports downloading UniProt data, Gene Ontology (GO) annotations, and protein structure files from PDB or AlphaFold DB. Additionally, pre-configured datasets from specific benchmarking studies, such as CAFA5 and BlastKNN, can be downloaded directly for immediate use.

## Overview

The `profuse download-dataset` command simplifies the process of retrieving protein sequence, annotation, and structure data. It supports filtering by evidence codes, downloading specific dataset versions, and storing data in a structured format for downstream analysis. For benchmarking purposes, pre-configured datasets like CAFA5 and BlastKNN are readily available, enabling researchers to quickly access standardized datasets for model evaluation.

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

### 3. Multiple Benchmarks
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
  --structure-strategy best_pdb \
  --dataset-name my_pdb_dataset
```

### 6. Filter UniProt Data by Evidence Codes
Retrieve UniProt data and filter annotations by specific evidence codes.
```bash
profuse download-dataset \
  --uniprot-version 2024_04 \
  --evidence-codes "EXP,IDA" \
  --dataset-name my_dataset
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

- `--dataset-name`: (optional)
  Name for the dataset (used to store filtered annotations for `profuse create-dataset`).

- `--structure-format`: (optional, default: `pdb`)
  Format to use when downloading PDB structures. Options: `pdb`, `mmcif`, `cif`, `bcif`.

- `--max-workers`: (optional, default: `8`)
  Number of parallel workers for downloading structures.

- `--evidence-codes`: (optional)
  Comma-separated GO evidence codes to filter (e.g., `EXP,IDA,IPI`). Only annotations with these codes are retained.

- `--afdb-version`: (optional, default: `4`)
  Version of AlphaFold DB to use.

- `--structure-source`: (optional)
  If set, keep only structures from the chosen source when filtering datasets. Options: `pdb`, `afdb`. Omit for mixed sources or sequence-only mode. Requires `--sifts` flag when used with UniProt downloads.

- `--structure-strategy`: (optional, default: `best_pdb`)
  Strategy for selecting structures when multiple are available. Currently only `best_pdb` is supported, which selects the best quality PDB structure.

## Notes

- The command automatically handles downloading and parsing of UniProt, GO, GOA, and structure data.
- If `--dataset-file` is provided, structures will be downloaded for the proteins in the dataset.
- `--uniprot-version`, `--go-version`, and `--goa-version` are optional but provide version control for reproducibility.

## Troubleshooting

### Common Issues

1. **FileNotFoundError: dataset.json not found**: Ensure the `--dataset-file` path is correct and the file exists.

2. **Invalid evidence codes**: Verify that the evidence codes provided in `--evidence-codes` are valid (e.g., `EXP,IDA,IPI`).

3. **Slow downloads**: Increase the `--max-workers` parameter or ensure a faster network connection.

4. **Output directory already exists**: Delete or rename the directory before re-running:
     ```bash
     rm -rf data/raw/<dataset_name>/
     ```

## Next Steps

After downloading your dataset, you can proceed with the following steps:

1. **Dataset Creation**:
   Use the downloaded data to create curated datasets with the `profuse create-dataset` command. Refer to the [Dataset Creation Tutorial](dataset_creation.md) for detailed instructions.

2. **Dataset Splitting**:
   Split the curated datasets into train/validation/test subsets using the `profuse create-split` command. Refer to the [Split Tutorial](split_creation.md) for advanced options.

3. **Model Training and Evaluation**:
   Train and evaluate your models using the curated and split datasets. Refer to the [Evaluation Tutorial](evaluation.md) for performance benchmarking.