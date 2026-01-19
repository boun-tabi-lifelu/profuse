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

### 4. Train Baseline Models

Train and evaluate alignment-based baseline models using the baseline training script.

#### Available Baselines
- `naive`: Naive baseline (most frequent terms)
- `blast`: BLAST-based k-NN prediction
- `diamond`: DIAMOND-based k-NN prediction (faster than BLAST)
- `mmseqs2`: MMseqs2-based k-NN prediction (fastest, recommended)

#### Train and Evaluate MMseqs2 Baseline
```bash
# Train and evaluate on the same dataset (train_eval mode)
python profuse/baseline.py \
    dataset.dataset_name=cafa5 \
    dataset.aspect=MFO \
    mode=train_eval \
    exp_name=mmseqs2_bitscore_identity \
    baseline.baseline_type=mmseqs2 \
    baseline.scoring_scheme=bitscore_identity \
    baseline.work_dir=models/cafa5/MFO/mmseqs2_bitscore_identity \
    baseline.num_workers=20 \
    output_dir=predictions/mmseqs2/cafa5
```

#### Inference on New Sequences
```bash
# Run inference on external FASTA file (inference mode)
python profuse/baseline.py \
    dataset.dataset_name=cafa5 \
    dataset.aspect=MFO \
    mode=inference \
    dataset.fasta_path="$PROFUSE_DATA_DIR/benchmarks/testsuperset.fasta" \
    exp_name=mmseqs2_bitscore_identity \
    baseline.baseline_type=mmseqs2 \
    baseline.scoring_scheme=bitscore_identity \
    baseline.work_dir=models/cafa5/MFO/mmseqs2_bitscore_identity \
    baseline.num_workers=20 \
    output_dir=predictions/mmseqs2/inference
```

#### Key Parameters
- `mode`: `train_eval` (train and evaluate) or `inference` (predict on new data)
- `baseline.baseline_type`: `mmseqs2`, `diamond`, `blast`, or `naive`
- `baseline.scoring_scheme`: `bitscore_identity`, `bitscore`, or `best_hit`
- `baseline.work_dir`: Directory for database files and intermediate outputs
- `baseline.num_workers`: Number of parallel workers for alignment
- `output_dir`: Directory for prediction outputs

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
profuse benchmark run cafa5 predictions/cafa5_predictions.tsv \
  --split test \
  --save-dir results/cafa5_evaluation

# Override with custom GO version from another benchmark
profuse benchmark run profuse-cafa5 predictions/mmseqs2/predictions.csv \
  --split test \
  --go-obo data/benchmarks/cafa5/go-basic.obo \
  --n-cpu 8 \
  --th-step 0.001 \
  --save-dir results/mmseqs2_evaluation

# Evaluate with visualization plots
profuse benchmark run cafa5 predictions/baseline_predictions.tsv \
  --split test \
  --save-dir results/cafa5_with_plots \
  --plot

# Advanced benchmark evaluation with custom parameters
profuse benchmark run cafa5 predictions/model_predictions.tsv \
  --split test \
  --ia-file data/benchmarks/cafa5/IA.txt \
  --valid-rel "is_a,part_of" \
  --propagate-mode fill \
  --th-step 0.001 \
  --n-cpu 8 \
  --save-dir results/advanced_evaluation
```

### 7. Collect Predictions (`collect-predictions`)

Combine prediction files for multiple GO aspects into a single submission file.

#### Combine Multi-Aspect Predictions
```bash
# Collect predictions for all three aspects
profuse collect-predictions \
  --aspects MFO,BPO,CCO \
  --predictions-dir predictions/mmseqs2/tcafa5_icafa5 \
  --baseline-type mmseqs2 \
  --output tcafa5-icafa5.csv \
  --output-dir predictions/mmseqs2/tcafa5_icafa5

# Specify custom output for DIAMOND predictions
profuse collect-predictions \
  --aspects MFO,BPO,CCO \
  --predictions-dir predictions/diamond/cafa5 \
  --baseline-type diamond \
  --output cafa5_submission.csv \
  --output-dir submissions/
```

This command searches for files matching the pattern:
- `predictions_{aspect}_{baseline_type}.csv` or
- `predictions_{aspect}_{baseline_type}_{counter}.csv`

If multiple files exist, it selects the one with the highest counter.

## Environment Variables

Set the data directory (optional):
```bash
export PROFUSE_DATA_DIR=/path/to/your/data
```

Default data location: `./data/` in current directory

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
   - **BLAST**: Gold standard seed-and-extend with Smith-Waterman gapped alignment for maximum sensitivity
   - **DIAMOND**: Double-indexed search with reduced amino acid alphabet for balanced speed/sensitivity trade-offs
   - **MMseqs2**: Cascaded ungapped alignment with iterative profile searches optimized for large-scale database searches
   - **Naive**: Frequency-based baseline using most common GO terms from training data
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
# Use MMseqs2 for fast training and evaluation
python profuse/baseline.py \
    dataset.dataset_name=cafa5 \
    dataset.aspect=MFO \
    mode=train_eval \
    baseline.baseline_type=mmseqs2 \
    baseline.scoring_scheme=bitscore \
    baseline.work_dir=models/cafa5/MFO/mmseqs2_fast \
    baseline.num_workers=32 \
    output_dir=predictions/mmseqs2/fast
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
