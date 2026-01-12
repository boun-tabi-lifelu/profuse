# Quick Start

This guide will help you get started with ProFuSE CLI for protein function prediction benchmarking and dataset management.

## Overview

ProFuSE provides a comprehensive command-line interface (CLI) for:
- **Downloading datasets**: UniProt, GO, GOA, SIFTS, PDB structures, and registered benchmarks (CAFA5, BlastKNN, etc.)
- **Creating custom datasets**: Build sequence-only or structure-based protein datasets with filtering options
- **Dataset splitting**: Create train/val/test splits using sequence similarity, structural similarity, temporal, or random strategies
- **Training baselines**: Train and evaluate alignment-based baselines (BLAST, DIAMOND, MMseqs2, Naive)
- **Training Neural Models**: Build advanced neural architectures with CNNs, Transformers, PLMs (ESM, ProtBERT), GNNs, multimodal fusion, and ensemble methods
- **Evaluating predictions**: Comprehensive evaluation with CAFA metrics, precision-recall curves, and Fmax scoring
- **Benchmark management**: List, view details, and run evaluations on registered benchmark datasets
- **Collecting predictions**: Combine multi-aspect predictions into submission-ready files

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
profuse download-dataset --benchmark cafa5

# Download BlastKNN dataset  
profuse download-dataset --benchmark blast_knn

# Download multiple benchmarks at once
profuse download-dataset --benchmark cafa5,blast_knn
```

#### Download SIFTS Mappings
```bash
# Download SIFTS mappings for UniProt-PDB structure mapping
profuse download-dataset --sifts

# Combine with UniProt download for structure-aware datasets
profuse download-dataset --uniprot-version 2024_04 --sifts
```

#### Download Current UniProt FASTA
```bash
# Download the latest UniProt SwissProt FASTA file
profuse download-dataset --current-fasta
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

#### Dataset from GOA Annotations
```bash
# Create dataset from current SwissProt with GOA annotations
profuse create-dataset \
  --name swissprot_exp \
  --goa-version 2023-12-04 \
  --evidence-codes "EXP,IDA" \
  --seq-sources current-swissprot

# Create dataset from CAFA5 sequences with GOA annotations
profuse create-dataset \
  --name cafa5_goa \
  --goa-version 2023-12-04 \
  --seq-sources cafa5 \
  --evidence-codes "EXP,IDA,IPI"

# Filter GOA to CAFA5 proteins only
profuse create-dataset \
  --name cafa5_filtered \
  --goa-version 2023-12-04 \
  --filter-cafa5
```

#### Advanced Dataset Options
```bash
# Control GO term propagation
profuse create-dataset \
  --name no_propagation \
  --uniprot-version 2024_04 \
  --go-version 2024-11-03 \
  --disable-propagation

# Handle obsolete GO terms
profuse create-dataset \
  --name with_replacements \
  --uniprot-version 2024_04 \
  --go-version 2024-11-03 \
  --go-strategy replace  # Options: remove (default), replace, keep

# Prune low-support GO terms
profuse create-dataset \
  --name high_support \
  --uniprot-version 2024_04 \
  --go-version 2024-11-03 \
  --support-threshold 10

# Save as Parquet format for large datasets
profuse create-dataset \
  --name large_dataset \
  --uniprot-version 2024_04 \
  --output-format parquet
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

#### Three-Way Temporal Split
```bash
# Split using three dataset releases (t0, t1, t2)
profuse create-split temporal \
  --dataset dataset_t0 \
  --dataset-2 dataset_t1 \
  --dataset-3 dataset_t2
```

For advanced splitting options and parameter details, see the [Split Tutorial](tutorials/split_creation.md).

### 4. Train Baseline Models (`train-baseline`)

Train and evaluate alignment-based baseline models.

#### Available Baselines
- `naive`: Naive baseline (most frequent terms)
- `blast`: BLAST-based k-NN prediction
- `diamond`: DIAMOND-based k-NN prediction (faster than BLAST)
- `mmseqs2`: MMseqs2-based k-NN prediction (fastest)

#### Train BLAST Baseline
```bash
# Train BLAST baseline on CAFA5 dataset
profuse train-baseline blast \
  --dataset data/benchmarks/cafa5 \
  --output models/blast/ \
  --aspect MFO \
  --k 10 \
  --e-value 1e-5
```

#### Train DIAMOND Baseline
```bash
# Train DIAMOND baseline with high sensitivity
profuse train-baseline diamond \
  --dataset data/benchmarks/cafa5/dataset.json \
  --output models/diamond/ \
  --aspect BPO \
  --sensitivity very-sensitive \
  --k 25
```

#### Train MMseqs2 Baseline
```bash
# Train MMseqs2 baseline (fastest option)
profuse train-baseline mmseqs2 \
  --dataset data/benchmarks/cafa5 \
  --output models/mmseqs2/ \
  --aspect CCO \
  --sensitivity sensitive \
  --k 300
```

#### Scoring Schemes
```bash
# Use different scoring schemes
profuse train-baseline blast \
  --dataset data/benchmarks/cafa5 \
  --output models/blast_scored/ \
  --scoring-scheme s1_bitscore  # Options: best_hit, s1_bitscore, s2_bitscore_identity
```

#### Auto-download Datasets
```bash
# Download benchmark if missing
profuse train-baseline diamond \
  --dataset-name cafa5 \
  --download-if-missing \
  --output models/diamond/ \
  --aspect MFO
```

### 5. Evaluate Predictions (`evaluate`)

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

# Provide custom IA (Information Accretion) file
profuse evaluate ground_truth.tsv predictions.tsv \
  --go-obo-version 2024-01-01 \
  --ia-file custom_ia.txt
```

#### Advanced Evaluation Options
```bash
# Custom propagation and filtering
profuse evaluate ground_truth.tsv predictions.tsv \
  --valid-rel "is_a,part_of,regulates" \
  --propagate-mode max \
  --exclude-generic

# High-precision evaluation with fine threshold steps
profuse evaluate ground_truth.tsv predictions.tsv \
  --th-step 0.0001 \
  --n-cpu 8

# Memory-efficient evaluation (filters ground truth to predictions)
profuse evaluate ground_truth.tsv predictions.tsv \
  --filter-by-predictions \
  --save-dir results/
```

#### Evaluate with Dataset as Ground Truth
```bash
# Use dataset.json file as ground truth
profuse evaluate data/benchmarks/cafa5/dataset.json predictions.tsv \
  --go-obo-version 2024-01-01 \
  --save-dir evaluation_results/
```

For advanced evaluation options, parameter details, and performance tuning, see the [Evaluation Tutorial](tutorials/evaluation.md).

### 6. Benchmark Commands (`benchmark`)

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
# Evaluate predictions on CAFA5 benchmark (uses bundled GO and IA files)
profuse benchmark run cafa5 predictions.tsv \
  --save-dir cafa5_results/

# Specify dataset split (train/val/test)
profuse benchmark run cafa5 predictions.tsv \
  --split test \
  --save-dir cafa5_results/

# Override with custom GO version
profuse benchmark run cafa5 predictions.tsv \
  --go-obo-version 2024-01-01 \
  --save-dir cafa5_results/

# Evaluate with visualization plots
profuse benchmark run cafa5 predictions.tsv \
  --save-dir cafa5_results/ \
  --plot

# Advanced benchmark evaluation with custom parameters
profuse benchmark run cafa5 predictions.tsv \
  --ia-file information_accretion.txt \
  --valid-rel "is_a,part_of" \
  --propagate-mode fill \
  --th-step 0.001 \
  --n-cpu 8 \
  --save-dir advanced_results/
```

### 7. Collect Predictions (`collect-predictions`)

Combine prediction files for multiple GO aspects into a single submission file.

#### Combine Multi-Aspect Predictions
```bash
# Collect predictions for all three aspects
profuse collect-predictions \
  --aspects MFO,BPO,CCO \
  --predictions-dir models/mmseqs2/ \
  --baseline-type mmseqs2

# Specify custom output
profuse collect-predictions \
  --aspects MFO,BPO,CCO \
  --predictions-dir models/diamond/ \
  --baseline-type diamond \
  --output my_submission.csv \
  --output-dir submissions/
```

This command searches for files matching the pattern:
- `predictions_{aspect}_{baseline_type}.csv` or
- `predictions_{aspect}_{baseline_type}_{counter}.csv`

If multiple files exist, it selects the one with the highest counter.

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
# Step 1: Create dataset with experimental evidence
profuse create-dataset \
  --name my_benchmark \
  --uniprot-version 2024_04 \
  --go-version 2024-11-03 \
  --evidence-codes "EXP,IDA,IPI"

# Step 2: Create sequence similarity splits
profuse create-split sequence_similarity \
  --dataset my_benchmark \
  --thresholds "0.7,0.95"

# Step 3: Train baseline model
profuse train-baseline diamond \
  --dataset data/benchmarks/my_benchmark \
  --output models/my_benchmark_diamond/ \
  --aspect MFO \
  --sensitivity very-sensitive

# Step 4: Evaluate predictions
profuse evaluate \
  data/benchmarks/my_benchmark/test.tsv \
  models/my_benchmark_diamond/diamond_predictions.csv \
  --go-obo-version 2024-11-03 \
  --save-dir my_results/ \
  --plot
```

### 2. Work with CAFA5 Benchmark
```bash
# Download CAFA5 data (if not already downloaded)
profuse download-dataset --benchmark cafa5

# Train baseline on CAFA5
profuse train-baseline mmseqs2 \
  --dataset-name cafa5 \
  --download-if-missing \
  --output models/cafa5_mmseqs2/ \
  --aspect MFO \
  --k 300

# Run benchmark evaluation (uses bundled GO and IA)
profuse benchmark run cafa5 \
  models/cafa5_mmseqs2/mmseqs2_predictions.csv \
  --save-dir cafa5_evaluation/ \
  --plot
```

### 3. Structure-Based Pipeline
```bash
# Step 1: Create structure dataset with PDB chains
profuse create-dataset \
  --name structure_benchmark \
  --uniprot-version 2024_04 \
  --go-version 2024-11-03 \
  --structure-source pdb \
  --download-structures \
  --extract-pdb-chains \
  --evidence-codes "EXP,IDA"

# Step 2: Split by structural similarity (requires Foldseek)
profuse create-split structural_similarity \
  --dataset structure_benchmark \
  --thresholds "0.6,0.8"

# Step 3: Train and evaluate
profuse train-baseline blast \
  --dataset data/benchmarks/structure_benchmark \
  --output models/structure_blast/ \
  --aspect MFO
```

### 4. Temporal Split Workflow (Time-Based Evaluation)
```bash
# Step 1: Create datasets from two time points
profuse create-dataset \
  --name dataset_2023 \
  --uniprot-version 2023_04 \
  --go-version 2023-07-01 \
  --evidence-codes "EXP,IDA,IPI"

profuse create-dataset \
  --name dataset_2024 \
  --uniprot-version 2024_04 \
  --go-version 2024-11-03 \
  --evidence-codes "EXP,IDA,IPI"

# Step 2: Create temporal split
profuse create-split temporal \
  --dataset dataset_2023 \
  --dataset-2 dataset_2024

# Step 3: Train on old data, test on new annotations
profuse train-baseline diamond \
  --dataset data/benchmarks/dataset_2023 \
  --output models/temporal_diamond/ \
  --aspect MFO
```

### 5. Multi-Aspect Prediction Workflow
```bash
# Train models for each aspect
for aspect in MFO BPO CCO; do
  profuse train-baseline diamond \
    --dataset data/benchmarks/cafa5 \
    --output models/cafa5_${aspect}/ \
    --aspect ${aspect} \
    --sensitivity very-sensitive
done

# Collect all predictions into one file
profuse collect-predictions \
  --aspects MFO,BPO,CCO \
  --predictions-dir models/ \
  --baseline-type diamond \
  --output final_submission.csv
```

### 6. GOA-Based Dataset Creation
```bash
# Create dataset from current SwissProt using GOA annotations
profuse create-dataset \
  --name current_swissprot \
  --goa-version 2023-12-04 \
  --go-version 2024-11-03 \
  --seq-sources current-swissprot \
  --evidence-codes "EXP,IDA,IPI" \
  --propagate-go

# Or use CAFA5 sequences with GOA
profuse create-dataset \
  --name cafa5_goa \
  --goa-version 2023-12-04 \
  --go-version 2024-11-03 \
  --seq-sources cafa5 \
  --filter-cafa5
```

## Tips and Best Practices

### Dataset Creation
1. **Start Small**: Begin with a subset of proteins to test your pipeline before scaling up
2. **Use Evidence Codes**: Filter by experimental evidence codes (EXP, IDA, IPI, IMP, IGI, IEP) for high-quality annotations
3. **Version Consistency**: Always specify and document versions (UniProt, GO, GOA) for reproducibility
4. **GO Propagation**: Enable propagation (default) to include ancestor terms in annotations
5. **Handle Obsolete Terms**: Use `--go-strategy replace` to handle obsolete GO terms automatically
6. **Parquet Format**: Use `--output-format parquet` for large datasets (>100K proteins) for better performance

### Structure Downloads
1. **Parallel Downloads**: Use `--max-workers 16` or higher for faster downloads (adjust based on network)
2. **Check Disk Space**: PDB structures can require significant disk space (plan for ~1-2 GB per 1000 proteins)
3. **Structure Source**: Choose `pdb` for experimental structures or `afdb` for AlphaFold predictions
4. **Format Selection**: Use `mmcif` format for better metadata, `pdb` for compatibility

### Dataset Splitting
1. **Similarity Thresholds**: Use 0.3-0.4 for highly dissimilar splits, 0.7-0.95 for moderate similarity
2. **Test Size**: Reserve 10-20% for testing (adjust `--test-ratio` based on dataset size)
3. **Temporal Splits**: Most realistic for simulating real-world deployment scenarios
4. **Structural Splits**: Require Foldseek installation and pre-downloaded structures

### Baseline Training
1. **Algorithm Selection**: 
   - Use `mmseqs2` for fastest results (good for large datasets)
   - Use `diamond` for balanced speed/sensitivity
   - Use `blast` for maximum sensitivity (slowest)
2. **Sensitivity Settings**: Higher sensitivity = slower but potentially better results
3. **k Parameter**: Increase k (25-500) for MMseqs2, keep smaller (5-25) for BLAST/DIAMOND
4. **E-value Threshold**: Use 1e-3 for MMseqs2/DIAMOND, 1e-5 or stricter for BLAST

### Evaluation
1. **Save Results**: Always use `--save-dir` to organize and preserve evaluation outputs
2. **Visualization**: Add `--plot` flag to generate precision-recall curves and other plots
3. **IA Files**: Provide custom IA files for benchmark-specific weighted metrics
4. **CPU Usage**: Set `--n-cpu 0` for auto-detection or specify cores for parallel processing
5. **Memory Management**: Use `--filter-by-predictions` to reduce memory usage on large datasets

### Benchmark Evaluations
1. **Bundled Files**: Registered benchmarks include bundled GO ontology and IA files
2. **Override Options**: Use `--go-obo-version` or `--ia-file` to override defaults if needed
3. **Split Selection**: Use `--split test` explicitly to ensure correct evaluation split
4. **Consistency**: Use the same GO version for training and evaluation

## Troubleshooting

### Common Issues

**Missing Foldseek**
```bash
# Install Foldseek for structural similarity splits
# macOS
brew install foldseek

# Linux
wget https://mmseqs.com/foldseek/foldseek-linux-avx2.tar.gz
tar xvzf foldseek-linux-avx2.tar.gz
export PATH=$(pwd)/foldseek/bin/:$PATH
```

**Missing BLAST/DIAMOND/MMseqs2**
```bash
# macOS
brew install blast diamond mmseqs2

# Ubuntu/Debian
sudo apt-get install ncbi-blast+ diamond mmseqs2

# Or use conda
conda install -c bioconda blast diamond mmseqs2
```

**Network Timeouts During Downloads**
- Reduce `--max-workers` to 4 or lower for unstable connections
- Use a stable network connection for large downloads
- Consider downloading in stages (UniProt first, then structures)

**Disk Space Issues**
- Check available space before structure downloads: `df -h`
- Use `--structure-source pdb` to limit to experimental structures only
- Consider downloading structures incrementally or for subsets

**Memory Usage**
- Large datasets (>100K proteins) may require 16+ GB RAM
- Use `--output-format parquet` for better memory efficiency
- Use `--filter-by-predictions` during evaluation to reduce memory
- Process splits separately or use a machine with more RAM

**GO Ontology Version Mismatches**
- Always use the same GO version for dataset creation and evaluation
- Specify explicit versions: `--go-version 2024-11-03` and `--go-obo-version 2024-11-03`
- Check compatibility between UniProt release and GO version dates

**CAFA5 Filtering Issues**
- Ensure CAFA5 benchmark is downloaded: `profuse download-dataset --benchmark cafa5`
- Check that CAFA5 train and test FASTA files exist in `data/benchmarks/cafa5/`

**Permission Errors**
- Ensure write permissions in output directories
- Check `PROFUSE_DATA_DIR` environment variable is writable
- Use absolute paths to avoid permission issues

### Performance Optimization

**Faster Downloads**
```bash
# Use maximum workers for good connections
profuse download-dataset --dataset-file dataset.json --max-workers 32

# Download structures separately after dataset creation
profuse create-dataset --name dataset --uniprot-version 2024_04  # Fast
# Then download structures later
profuse download-dataset --dataset-file data/benchmarks/dataset/dataset.json
```

**Faster Baseline Training**
```bash
# Use MMseqs2 with moderate sensitivity for speed
profuse train-baseline mmseqs2 \
  --dataset data/benchmarks/cafa5 \
  --output models/fast/ \
  --sensitivity sensitive \
  --k 300

# Or use DIAMOND with balanced settings
profuse train-baseline diamond \
  --dataset data/benchmarks/cafa5 \
  --output models/balanced/ \
  --sensitivity mid-sensitive \
  --k 25
```

**Faster Evaluation**
```bash
# Use larger threshold steps and fewer CPUs for memory-bound systems
profuse evaluate ground_truth.tsv predictions.tsv \
  --th-step 0.01 \
  --n-cpu 4 \
  --filter-by-predictions
```

### Getting Help

```bash
# Get command-specific help
profuse --help
profuse download-dataset --help
profuse create-dataset --help
profuse create-split --help
profuse train-baseline --help
profuse evaluate --help
profuse benchmark --help
profuse collect-predictions --help

# Get help for benchmark subcommands
profuse benchmark list --help
profuse benchmark run --help
profuse benchmark show --help
```

### Additional Resources

- **Tutorials**: Detailed guides in the [Tutorials](tutorials/index.md) section
- **API Documentation**: Full module documentation in the [Modules](modules/data.rst) section
- **Dataset Creation**: See [Dataset Creation Tutorial](tutorials/dataset_creation.md)
- **Evaluation Guide**: See [Evaluation Tutorial](tutorials/evaluation.md)
- **Split Strategies**: See [Split Creation Tutorial](tutorials/split_creation.md)

For more detailed information, see the full documentation and tutorials.
