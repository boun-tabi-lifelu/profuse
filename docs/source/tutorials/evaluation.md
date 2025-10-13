# Evaluation Tutorial

This tutorial covers advanced evaluation options and parameter details for protein function prediction evaluation.

## Advanced Evaluation Parameters

### Basic Evaluation
```bash
# Simple evaluation with default settings
profuse evaluate ground_truth.tsv predictions.tsv
```

### Advanced Evaluation Options
```bash
# Custom evaluation parameters with detailed explanations
profuse evaluate ground_truth.tsv predictions.tsv \
  --valid-rel "is_a,part_of" \              # GO relations: is_a, part_of
  --propagate-mode max \                     # Propagation mode: max, fill
  --th-step 0.01 \                          # Threshold step: 0.001-0.1 (smaller = more precise)
  --exclude-generic \                       # Flag: exclude generic GO terms (no value needed)
  --n-cpu 8 \                               # CPU cores: 0=auto, 1-N=specific number
  --save-dir results/                       # Output directory path
```

## Parameter Details

### --valid-rel (Valid Relations)
Specifies which GO ontology relations to use for hierarchical propagation:
- `"is_a"`: Only parent-child relationships
- `"is_a,part_of"`: Include part-whole relationships (recommended, default)

### --propagate-mode (Propagation Mode)
Controls how prediction scores are propagated up the GO hierarchy:
- `fill`: Fill missing parent predictions with child scores
- `max`: Use maximum score among children for parent terms

### --th-step (Threshold Step)
Step size for threshold evaluation in CAFA metrics:
- `0.001`: High precision, slower computation
- `0.01`: Balanced precision and speed (recommended)
- `0.1`: Fast computation, lower precision

### --exclude-generic
Boolean flag to exclude generic GO terms from evaluation:
- Include flag: Exclude generic terms (recommended for most cases)
- Omit flag: Include all terms

### --n-cpu (CPU Cores)
Number of CPU cores for parallel processing:
- `0`: Automatic detection and use of all available cores
- `1-N`: Use specific number of cores

## Performance Optimization

### For Large Datasets
```bash
# Optimized settings for large-scale evaluation
profuse evaluate ground_truth.tsv predictions.tsv \
  --th-step 0.01 \
  --n-cpu 0 \
  --save-dir results/
```

### For High Precision
```bash
# High precision evaluation (slower but more accurate)
profuse evaluate ground_truth.tsv predictions.tsv \
  --th-step 0.001 \
  --propagate-mode fill \
  --exclude-generic
```

## Output Formats

The evaluation results are saved in the specified directory with:
- `metrics.json`: Detailed metrics in JSON format
- `precision_recall.tsv`: Precision-recall curves
- `summary.txt`: Human-readable summary

## Benchmark Evaluation

### Using the Benchmark Commands

#### List Available Benchmarks
```bash
# List all registered benchmark datasets
profuse benchmark list
```

#### Show Benchmark Information
```bash
# Get detailed information about a specific benchmark
profuse benchmark show cafa5
profuse benchmark show blast_knn
```

#### Run Benchmark Evaluation
```bash
# Run evaluation on a registered benchmark dataset
profuse benchmark run cafa5 your_predictions.tsv \
  --go-obo-version 2024-01-01 \
  --valid-rel "is_a,part_of" \
  --propagate-mode fill \
  --th-step 0.001 \
  --n-cpu 8 \
  --exclude-generic \
  --save-dir results/cafa5/

# Run evaluation on BlastKNN benchmark
profuse benchmark run blast_knn your_predictions.tsv \
  --save-dir results/blast_knn/
```

### Manual Benchmark Setup (Alternative)

#### CAFA5 Benchmark
Evaluate your model on the standard CAFA5 benchmark dataset:

```bash
# First, download the CAFA5 benchmark dataset
profuse download-dataset --cafa5 --output-dir data/

# Evaluate on CAFA5 with standard settings
profuse evaluate data/benchmarks/cafa5/ground_truth.tsv your_predictions.tsv \
  --valid-rel "is_a,part_of" \
  --propagate-mode max \
  --exclude-generic \
  --save-dir results/cafa5/
```

#### BlastKNN Benchmark
Evaluate against the BlastKNN baseline:

```bash
# Download BlastKNN benchmark dataset
profuse download-dataset --blast-knn --output-dir data/

# Evaluate on BlastKNN benchmark
profuse evaluate data/benchmarks/blast_knn/ground_truth.tsv your_predictions.tsv \
  --valid-rel "is_a,part_of" \
  --save-dir results/blast_knn/
```

### Custom Benchmark Creation
Create your own benchmark from existing datasets:

```bash
# Create a custom dataset
profuse create-dataset \
  --dataset-file data/datasets/dataset.json \
  --name custom_benchmark \
  --output-dir data/

# Create splits for benchmarking
profuse create-split \
  --dataset-file data/benchmarks/custom_benchmark/dataset.json \
  --split-type sequence_similarity \
  --similarity-threshold 0.3 \
  --output-dir data/benchmarks/custom_benchmark/
```

### Benchmark Command Parameters

The `profuse benchmark run` command supports all evaluation parameters:

- `--go-obo`: Path to custom GO OBO file
- `--go-obo-version`: GO OBO version (e.g., 2024-01-01)
- `--ia-file`: Path to Information Accretion file
- `--valid-rel`: Valid relations for propagation (default: "is_a, part_of")
- `--allow-orphans`: Allow orphan terms (default: True)
- `--max-terms`: Maximum number of terms to evaluate
- `--propagate-mode`: Propagation mode (default: fill)
- `--th-step`: Threshold step for CAFA metrics (default: 0.001)
- `--norm`: Normalization method (default: cafa)
- `--n-cpu`: Number of CPU cores (default: 0 for auto)
- `--exclude-generic`: Exclude generic terms (default: False)
- `--save-dir`: Directory to save evaluation results

## Troubleshooting

### Common Issues
1. **Memory errors**: Reduce `--n-cpu` or use `--th-step 0.1`
2. **Slow evaluation**: Increase `--th-step` or reduce `--n-cpu`
3. **Missing GO terms**: Check your GO ontology version compatibility
4. **Benchmark download fails**: Check internet connection and disk space
5. **Split creation errors**: Verify dataset format and file paths