# Quick Start

This guide will help you get started with ProFuSE CLI for protein function prediction benchmarking and dataset management.

## Overview

ProFuSE provides a command-line interface (CLI) for:
- Downloading protein datasets and annotations
- Creating custom protein datasets
- Splitting datasets for machine learning
- Evaluating protein function predictions
- Running benchmark evaluations

## Installation

For installation instructions, please see the [Installation Guide](installation.md).

## Basic Usage

Get help for any command:
```bash
profuse --help
profuse <command> --help
```

## Main Commands

### 1. Download Dataset (`download-dataset`)

Download protein data from various sources including UniProt, GO, PDB, and benchmark datasets.

#### Download UniProt Data
```bash
# Download UniProt release data
profuse download-dataset --uniprot-version 2024_04

# Filter by evidence codes
profuse download-dataset --uniprot-version 2024_04 --evidence-codes "EXP,IDA,IPI"
```

#### Download GO Ontology Data
```bash
# Download Gene Ontology data
profuse download-dataset --go-version 2024-11-03

# Download GOA annotations
profuse download-dataset --goa-version 2023-12-04
```

#### Download Benchmark Datasets
```bash
# Download CAFA5 benchmark
profuse download-dataset --cafa5

# Download BlastKNN dataset  
profuse download-dataset --blast-knn
```

#### Download Structures for Existing Dataset
```bash
# Download structures for proteins in a dataset
profuse download-dataset --dataset-file data/benchmarks/dataset.json --structure-format pdb
```

#### Combined Downloads
```bash
# Download everything together
profuse download-dataset \
  --uniprot-version 2024_04 \
  --go-version 2024-11-03 \
  --dataset-file data/benchmarks/dataset.json \
  --evidence-codes "EXP,IDA" \
  --max-workers 16
```

### 2. Create Dataset (`create-dataset`)

Create custom protein datasets with sequences and/or structures.

#### Sequence-Only Dataset
```bash
# Create a sequence-only dataset filtered by evidence codes
profuse create-dataset \
  --name exp_seq_only \
  --uniprot-version 2024_04 \
  --go-version 2024-11-03 \
  --evidence-codes "EXP,IDA,IPI"
```

#### Structure-Based Datasets
```bash
# PDB-only dataset with structure downloads
profuse create-dataset \
  --name pdb_structures \
  --uniprot-version 2024_04 \
  --structure-source pdb \
  --download-structures

# AlphaFold-only dataset
profuse create-dataset \
  --name afdb_structures \
  --uniprot-version 2024_04 \
  --structure-source afdb \
  --download-structures
```

#### Full Dataset with All Features
```bash
# Complete dataset with GO mapping, structures, and chain extraction
profuse create-dataset \
  --name complete_dataset \
  --uniprot-version 2024_04 \
  --go-version 2024-11-03 \
  --evidence-codes "EXP,IDA,IPI" \
  --download-structures \
  --extract-pdb-chains \
  --structure-format mmcif \
  --max-workers 16
```

#### Dataset from Protein ID File
```bash
# Create dataset from a list of UniProt IDs
profuse create-dataset \
  --name custom_proteins \
  --uniprot-version 2024_04 \
  --protein-ids-file protein_list.txt
```

For advanced dataset options and parameter details, see the [Dataset Tutorial](tutorials/dataset_creation.md).

### 3. Create Dataset Splits (`create-split`)

Split datasets for machine learning evaluation.

#### Sequence Similarity Split
```bash
# Split by sequence similarity at multiple thresholds
profuse create-split sequence_similarity \
  --dataset exp_seq_only \
  --thresholds "0.4,0.5,0.7,0.95"
```

#### Structural Similarity Split
```bash
# Split by structural similarity (requires Foldseek)
profuse create-split structural_similarity \
  --dataset pdb_structures \
  --thresholds "0.6,0.8,0.9"
```

#### Temporal Split
```bash
# Split between two dataset releases
profuse create-split temporal \
  --dataset dataset_v1 \
  --dataset-2 dataset_v2
```

#### Custom Split Parameters
```bash
# Custom test/validation ratios and random seed
profuse create-split sequence_similarity \
  --dataset exp_seq_only \
  --test-ratio 0.15 \
  --val-ratio 0.15 \
  --seed 123 \
  --output custom_split_dir/
```
For advanced splitting options and parameter details, see the [Split Tutorial](tutorials/split_creation.md).

### 4. Evaluate Predictions (`evaluate`)

Evaluate protein function predictions against ground truth.

#### Basic Evaluation
```bash
# Evaluate predictions against ground truth
profuse evaluate ground_truth.tsv predictions.tsv

# Evaluate with visualization plots
profuse evaluate ground_truth.tsv predictions.tsv --plot
```

#### Custom GO Ontology
```bash
# Use specific GO version
profuse evaluate ground_truth.tsv predictions.tsv \
  --go-obo-version 2024-01-01

# Use custom GO file
profuse evaluate ground_truth.tsv predictions.tsv \
  --go-obo custom-go.obo
```

For advanced evaluation options, parameter details, and performance tuning, see the [Evaluation Tutorial](tutorials/evaluation.md).

### 5. Benchmark Commands (`benchmark`)

Work with registered benchmark datasets.

#### List Available Benchmarks
```bash
# Show all available benchmark datasets
profuse benchmark list
```

#### Show Benchmark Details
```bash
# Get detailed information about a benchmark
profuse benchmark show cafa5
profuse benchmark show blast_knn
```

#### Run Benchmark Evaluation
```bash
# Evaluate predictions on CAFA5 benchmark
profuse benchmark run cafa5 predictions.tsv \
  --go-obo-version 2024-01-01 \
  --save-dir cafa5_results/

# Evaluate with visualization plots
profuse benchmark run cafa5 predictions.tsv \
  --go-obo-version 2024-01-01 \
  --save-dir cafa5_results/ \
  --plot

# Advanced benchmark evaluation
profuse benchmark run cafa5 predictions.tsv \
  --ia-file information_accretion.txt \
  --valid-rel "is_a,part_of" \
  --propagate-mode fill \
  --th-step 0.001 \
  --n-cpu 8
```

## File Formats

### Ground Truth Format (TSV/CSV)
```
protein_id	go_term_id
P12345	GO:0008150
P12345	GO:0003674
P67890	GO:0005575
```

### Predictions Format (TSV)
```
protein_id	go_term_id	confidence_score
P12345	GO:0008150	0.95
P12345	GO:0003674	0.87
P67890	GO:0005575	0.72
```

### Protein IDs File (TXT)
```
P12345
P67890
Q99999
```

### Protein IDs File (CSV)
```text
uid,species,length
P12345,human,350
P67890,mouse,420
```

## Environment Variables

Set the data directory (optional):
```bash
export PROFUSE_DATA_DIR=/path/to/your/data
```

Default data location: `./data/` in current directory

## Common Workflows

### 1. Create and Evaluate a Custom Dataset
```bash
# Step 1: Create dataset
profuse create-dataset \
  --name my_benchmark \
  --uniprot-version 2024_04 \
  --evidence-codes "EXP,IDA" \
  --download-structures

# Step 2: Create splits
profuse create-split sequence_similarity \
  --dataset my_benchmark \
  --thresholds "0.7,0.95"

# Step 3: Evaluate predictions
profuse evaluate \
  data/benchmarks/my_benchmark/sequence_similarity_split/test.tsv \
  my_predictions.tsv \
  --save-dir my_results/
```

### 2. Work with CAFA5 Benchmark
```bash
# Download CAFA5 data
profuse download-dataset --cafa5

# Run evaluation
profuse benchmark run cafa5 predictions.tsv \
  --go-obo-version 2024-01-01 \
  --save-dir cafa5_evaluation/
```

### 3. Structure-Based Pipeline
```bash
# Create structure dataset
profuse create-dataset \
  --name structure_benchmark \
  --uniprot-version 2024_04 \
  --structure-source pdb \
  --download-structures \
  --extract-pdb-chains

# Split by structural similarity
profuse create-split structural_similarity \
  --dataset structure_benchmark \
  --thresholds "0.6,0.8"
```

## Tips and Best Practices

1. **Start Small**: Begin with a small dataset to test your pipeline
2. **Use Evidence Codes**: Filter annotations by evidence codes (EXP, IDA, IPI) for high-quality data
3. **Parallel Downloads**: Use `--max-workers` to speed up structure downloads
4. **Version Control**: Always specify versions for reproducibility
5. **Save Results**: Use `--save-dir` to organize evaluation outputs
6. **Check Disk Space**: Structure downloads can be large; monitor disk usage

## Troubleshooting

### Common Issues

1. **Missing Foldseek**: Install Foldseek for structural similarity splits
2. **Network Timeouts**: Reduce `--max-workers` for unstable connections
3. **Disk Space**: Ensure sufficient space for structure downloads
4. **Memory Usage**: Large datasets may require substantial RAM

### Getting Help

```bash
# Get command-specific help
profuse download-dataset --help
profuse create-dataset --help
profuse create-split --help
profuse evaluate --help
profuse benchmark --help
```

For more detailed information, see the full documentation and tutorials.
