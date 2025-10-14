# Dataset Creation Tutorial

This tutorial provides a comprehensive guide to creating high-quality datasets for protein function prediction tasks. Whether you need sequence-only datasets or multi-modal datasets combining sequence and structure information, the `profuse create-dataset` command offers flexible options to meet your research needs.

## Overview

Dataset creation is a foundational step in preparing data for protein function prediction. The `profuse create-dataset` command simplifies this process by enabling users to generate tailored datasets with advanced filtering options, such as evidence codes and sequence sources. This ensures datasets are optimized for specific research objectives, whether for benchmarking, training, or evaluation.

## Example Workflows

### 1. Sequence-Only Datasets
Create high-quality sequence-only datasets for function prediction tasks.
```bash
# Create a basic sequence-only dataset
profuse create-dataset \
  --name basic_seq_only \
  --uniprot-version 2023_01 \
  --go-version 2024-11-03
```

### 2. Multi-Modal Datasets
Combine sequence and structure information for enhanced predictions.

#### PDB Datasets

```bash
# PDB-only dataset with structure downloads
profuse create-dataset \
  --name pdb_structures \
  --uniprot-version 2023_01 \
  --structure-source pdb \
  --download-structures
```

Enhance your dataset by extracting PDB chains:
```bash
profuse create-dataset \
  --name pdb_structures \
  --uniprot-version 2023_01 \
  --structure-source pdb \
  --download-structures \
  --extract-pdb-chains
```

Specify the structure format for PDB downloads:
```bash
profuse create-dataset \
  --name pdb_structures \
  --uniprot-version 2023_01 \
  --structure-source pdb \
  --download-structures \
  --structure-format mmcif
```

#### AlphaFold DB (AFDB) Datasets

```bash
# AlphaFold-only dataset
profuse create-dataset \
  --name afdb_structures \
  --uniprot-version 2024_04 \
  --structure-source afdb \
  --download-structures
```

Specify the AlphaFold DB version:
```bash
profuse create-dataset \
  --name afdb_structures \
  --afdb-version 4 \
  --uniprot-version 2024_04 \
  --structure-source afdb \
  --download-structures
```

### 3. Filtering and Quality Control

#### Sequence Source Filtering
Filter datasets by sequence source to ensure data relevance:
```bash
profuse create-dataset \
  --name swissprot_exp \
  --goa-version 2016-06-08 \
  --evidence-codes EXP,IDA \
  --seq-sources current-swissprot
```

#### Evidence Code Filtering
Apply GO evidence codes to enhance data quality:
```bash
profuse create-dataset \
  --name full_set \
  --uniprot-version 2024_04 \
  --go-version 2024-11-03 \
  --goa-version 2023-12-04 \
  --evidence-codes EXP,IDA,IPI \
  --download-structures \
  --extract-pdb-chains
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

## Notes

- The command automatically handles downloading and parsing of UniProt, GO, GOA, and structure data.
- If `--structure-source` is omitted, only sequence-level datasets are generated.
- `--name` is the only required argument; all others are optional and provide additional filtering or download functionality.

## Troubleshooting

### Common Issues

1. **CD-HIT executable not found**: CD-HIT is required for sequence filtering. Install it with:
     ```
     conda install -c bioconda cd-hit
     ```

2. **Foldseek not found**: Required for structural datasets. Install it with:
     ```
     conda install -c conda-forge foldseek
     ```

3. **Output directory already exists**: Delete or rename it before re-running:
     ```
     rm -rf data/benchmarks/<dataset>/
     ```
4. **Slow downloads**: Large UniProt/GOA datasets may result in slow downloads. To improve speed, increase the `--max-workers` parameter or ensure a faster network connection.

**Next Steps:**  
Once your dataset is created, you can proceed to splitting and evaluation using the `profuse create-split` and `profuse evaluate` commands. For advanced options and parameter details, see the [Split Tutorial](tutorials/split_creation.md) and [Evaluation Tutorial](tutorials/evaluation.md).