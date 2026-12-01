# Dataset Download Tutorial

`profuse download-dataset` downloads raw source files (UniProt, Gene Ontology (GO), GOA annotations, SIFTS mappings, and protein structures from PDB or AlphaFold DB) and pre-built benchmark datasets such as CAFA5 and BlastKNN. Filtering, including evidence-code filtering, is done afterwards with `profuse create-dataset`.

## Benchmark Datasets

### CAFA5

Protein sequences and annotations of the CAFA5 challenge.

```bash
profuse download-dataset \
  --benchmark cafa5
```

### BlastKNN

Protein sequences and annotations of the BlastKNN benchmark.

```bash
profuse download-dataset \
  --benchmark blast_knn
```

Both are stored in the specified `--output-dir`.

### Released profuse Benchmarks

The benchmarks of the profuse paper are released as archives in the Hugging Face dataset repository
[lifelu/profuse-datasets](https://huggingface.co/datasets/lifelu/profuse-datasets): `profuse-cafa5` and its
label-space variants (`profuse-cafa5-l-min10`, `profuse-cafa5-l-min50`), the train/validation repartitions
(`..._random_tv`, `..._seqsim_s30_tv`), the `profuse-cafa3-l-min10` / `-l-min50` family, and `cafa5-official-nklk`.
The other benchmark archives (`cafa3`, `cafa4`, `cafa5`, `cafa6`, `blast_knn`, `profuse-blastknn`) are downloaded from
the same repository.

```bash
profuse download-dataset \
  --benchmark profuse-cafa5,profuse-cafa5-l-min10
```

These are the benchmarks used for training and scoring in `experiments/README.md`. Each archive is unpacked into `data/benchmarks/<name>/`.

### Multiple Benchmarks

`--benchmark` takes a comma-separated list:

```bash
profuse download-dataset \
  --benchmark cafa5,blast_knn
```

## Raw Source Files

### UniProt Data

Protein sequence and annotation data from a UniProt release:

```bash
profuse download-dataset \
  --uniprot-version 2024_04
```

### GO Ontology

GO structure and term definitions:

```bash
profuse download-dataset \
  --go-version 2024-11-03
```

### GOA Data

Gene Ontology Annotation (GOA) files:

```bash
profuse download-dataset \
  --goa-version 2023-12-04
```

### SIFTS Mappings

Mappings from UniProt entries to PDB structures:

```bash
profuse download-dataset \
  --sifts
```

### Current UniProt FASTA

Sequences of the current UniProt release:

```bash
profuse download-dataset \
  --current-fasta
```

### Structures for an Existing Dataset

PDB or AlphaFold structures for the proteins of an existing dataset:

```bash
profuse download-dataset \
  --dataset-file data/benchmarks/datasets/dataset.json \
  --download-structures --structure-source afdb
```

### UniProt Data with Structure Filtering

UniProt data filtered by structure source (PDB or AlphaFold) using SIFTS mappings:

```bash
profuse download-dataset \
  --uniprot-version 2024_04 \
  --sifts \
  --structure-source pdb \
  --structure-strategy best_pdb
```

### Evidence-Code Filtering

Download the raw files, then filter in the dataset-creation step:

```bash
profuse download-dataset --goa-version 2023-12-04
profuse create-dataset --name exp_goa --goa-version 2023-12-04 --evidence-codes "EXP,IDA"
```

## Command Parameters

- `--uniprot-version`: (optional)
  UniProt release version (e.g., `2024_04`). Downloads SwissProt `.dat` files containing protein sequence and annotation data.

- `--go-version`: (optional)
  Gene Ontology release version (e.g., `2024-11-03`). Downloads the ontology structure and term definitions.

- `--goa-version`: (optional)
  Gene Ontology Annotation release version (e.g., `2023-12-04`). Downloads GOA files with functional annotations for proteins.

- `--sifts`: (flag)
  Downloads SIFTS mappings from UniProt to PDB structures.

- `--current-fasta`: (flag)
  Downloads the current UniProt FASTA dataset.

- `--benchmark`: (optional)
  Download benchmark dataset(s). Accepts a comma-separated list (e.g., `cafa5`, `blast_knn`, or `cafa5,blast_knn`). Available benchmarks are listed with `profuse benchmark list`.

- `--dataset-file`: (optional)
  Path to an existing protein dataset (JSON or pickle format) containing protein records. Structures are downloaded for the proteins in this dataset if provided.

- `--output-dir`: (optional, default: `data/raw` or `$PROFUSE_DATA_DIR/raw`)
  Directory to store downloaded data.

- `--structure-format`: (optional, default: `cif`)
  Format of the downloaded structure files. Options: `pdb`, `mmcif`, `cif`, `bcif`; Foldseek reads `cif` and `mmcif`.

- `--max-workers`: (optional, default: `8`)
  Number of parallel workers for downloading structures.

- `--afdb-version`: (optional, default: `6`)
  Version of AlphaFold DB to use.

- `--structure-source`: (optional)
  Structure source, `pdb` or `afdb`. Required with `--download-structures`; with UniProt downloads it keeps only
  proteins with structures from that source and requires `--sifts`.

- `--download-structures`: (flag)
  Downloads structures for the proteins in `--dataset-file`.

- `--structure-strategy`: (optional, default: `best_pdb`)
  Strategy for selecting structures when multiple are available. Only `best_pdb` is supported; it selects the best-quality PDB structure.

With `--dataset-file` and `--download-structures`, structures are downloaded for the proteins in the dataset.

## Downloads in Hydra Pipelines

The Hydra pipelines (e.g., `python -m profuse.data_pipeline pipeline=cafa5`) download the files that are not in the cache:

```bash
# This command:
# 1. Checks if GOA data exists for specified versions
# 2. Downloads missing GOA releases
# 3. Downloads sequence data (SwissProt, CAFA5)
# 4. Creates datasets with downloaded data
# 5. Creates splits
python -m profuse.data_pipeline pipeline=cafa5
```

Files used by each pipeline:

- CAFA5 pipeline:
  - GOA releases: 2022-11-17, 2023-07-12, 2023-12-04
  - Sequence sources: current-swissprot, cafa5
  - GO ontology (if needed for validation)
- BlastKNN pipeline:
  - GOA releases: 2022-11-17, 2023-07-12
  - Sequence sources: current-swissprot, cafa5

### Pre-Downloading for a Pipeline

To download the files before running a pipeline (for offline work or slow networks):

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
  pipeline.dataset_creation.processing.max_workers=16

# Step 4: Train model
profuse train model=deepgoplus dataset=profuse-cafa5
```

### Cache

Downloaded data is cached in `$PROFUSE_DATA_DIR/raw/` (default: `data/raw/`). The cache is shared by all commands and pipelines; pipelines check it before downloading.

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

To clear it:

```bash
# Remove specific GOA version
rm -rf $PROFUSE_DATA_DIR/raw/goa/release_2022-11-17/

# Remove all cached data (forces fresh download)
rm -rf $PROFUSE_DATA_DIR/raw/

# Remove specific benchmark
rm -rf $PROFUSE_DATA_DIR/benchmarks/cafa5/
```

### Data Directory

The data directory for all downloads and pipelines is set with an environment variable or in the config:

```bash
# Set environment variable
export PROFUSE_DATA_DIR=/data/profuse

# Or use in config (profuse/conf/env/default.yaml)
paths:
  data_dir: /data/profuse
  output_dir: ./outputs
```

Next: [Dataset Creation](dataset_creation.md), [Split Creation](split_creation.md), [Evaluation](evaluation.md).
