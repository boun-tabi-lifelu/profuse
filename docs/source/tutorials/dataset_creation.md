# Dataset Creation Tutorial

This tutorial covers advanced dataset creation workflows and best practices.

## Creating Custom Datasets

### Sequence-Only Datasets
Learn how to create high-quality sequence-only datasets for function prediction.
```bash
# Create a basic sequence-only dataset
profuse create-dataset \
  --name basic_seq_only \
  --uniprot-version 2023_01 \
  --go-version 2024-11-03 \
```

### Multi-Modal Datasets
Combining sequence and structure information for enhanced predictions.
#### PDB

```bash
# PDB-only dataset with structure downloads
profuse create-dataset \
  --name pdb_structures \
  --uniprot-version 2023_01 \
  --structure-source pdb \
  --download-structures 
```
You can also extract pdb chains
```bash
# PDB-only dataset with structure downloads and chain extraction
profuse create-dataset \
  --name pdb_structures \
  --uniprot-version 2023_01 \
  --structure-source pdb \
  --download-structures \
  --extract-pdb-chains
```
You can also specify the structure format for PDB downloads
```bash
# PDB-only dataset with structure downloads
profuse create-dataset \
  --name pdb_structures \
  --uniprot-version 2023_01 \
  --structure-source pdb \
  --download-structures \
  --structure-format mmcif
```
#### AFDB

```bash
# AlphaFold-only dataset
profuse create-dataset \
  --name afdb_structures \
  --uniprot-version 2024_04 \
  --structure-source afdb \
  --download-structures
```
You can specify the afdb version
```bash
# AlphaFold-only dataset
profuse create-dataset \
  --name afdb_structures \
  --afdb-version 4 \
  --uniprot-version 2024_04 \
  --structure-source afdb \
  --download-structures
```

## Filtering and Quality Control

### Sequence Source Filtering
You can specify the source of the protein sequences
```bash
# Create a dataset from current SwissProt with specific evidence codes
        profuse create-dataset --name swissprot_exp \
        --goa-version 2016-06-08 \
        --evidence-codes EXP,IDA \
        --seq-sources current-swissprot
```

### Evidence Code Filtering
Understanding and applying GO evidence codes for data quality.
```bash
# Full dataset with GO mapping, structure download, chain extraction
        profuse create-dataset \
         --name full_set \
         --uniprot-version 2024_04 \
         --go-version 2024-11-03 \
         --goa-version 2023-12-04
         --evidence-codes EXP,IDA,IPI \
         --download-structures \
         --extract-pdb-chains

```

### Create Dataset Command Parameters

The `profuse create-dataset` command supports all evaluation parameters:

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
Extract chain-level sequences for PDB entries (only applies if - `--structure-source pdb).

- `--download-structures`: (flag)
Download PDB or AlphaFold DB structures referenced by the dataset.

- `--structure-format`: (default: pdb) [pdb|mmcif|cif|bcif]
File format for downloaded PDB structures.

- `--max-workers`: (default: 8)
Number of parallel workers used for structure downloads.

- `--afdb-version`: (default: 4)
AlphaFold DB version hint (reserved for future use).

### Notes

- The command automatically handles downloading and parsing of UniProt, GO, GOA, and structure data.

- If `--structure-source` is omitted, only sequence-level datasets are generated.

- `--name` is the only required argument; all others are optional and provide additional filtering or download functionality.