# Evaluation Tutorial

Learn how to evaluate your protein function prediction models using ProFuSE's evaluation framework. This tutorial covers running benchmarks, customizing evaluation metrics, and understanding your model's performance.

## Benchmark Evaluation


### Using the Benchmark Commands
This section describes commands and conventions for running registered benchmarks.

#### List Available Benchmarks
```bash
profuse benchmark list
```

#### Show Benchmark Information
```bash
profuse benchmark show cafa5
```

#### Run Benchmark Evaluation
```bash
# Run evaluation on a registered benchmark dataset (uses bundled OBO/IA)
profuse benchmark run cafa5 your_predictions.tsv \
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

Note: the `predictions` argument may be either a single TSV or CSV prediction file, or a directory containing multiple `*.tsv` and/or `*.csv` prediction files. When a directory is provided, ProFuSE will evaluate all matching `*.tsv` and `*.csv` files inside it.

### Benchmark file layout and ontology / IA convention

Benchmarks shipped with ProFuSE include canonical ontology and IA files alongside the ground truth. The convention we use is to place ontology and IA files at the top level of the benchmark directory so code can find them reliably. Example layout for a benchmark named `cafa5`:

```
$PROFUSE_DATA_DIR/benchmarks/cafa5/
├── go-basic.obo        # GO ontology used for this benchmark
├── IA.txt              # Information Accretion / Information Content values (GO -> float)
└── Train/
    ├── train_sequences.fasta
    ├── train_terms.tsv
    └── train_taxonomy.tsv
```

Where `$PROFUSE_DATA_DIR` defaults to `~/.profuse/data/` unless configured via environment variable.

Notes:
- The CLI `profuse benchmark run <name>` will by default use `$PROFUSE_DATA_DIR/benchmarks/<name>/go-basic.obo` and `$PROFUSE_DATA_DIR/benchmarks/<name>/IA.txt` when present as part of the registered benchmark.
- You can override the GO OBO used for evaluation with `--go-obo <path>` and the IA file with `--ia-file <path>`
- When adding a new registered benchmark, include any optional `go-basic.obo` / `IA.txt` files under `$PROFUSE_DATA_DIR/benchmarks/<name>/` so `profuse benchmark run` can use them automatically.

### Advanced options for benchmark runs

`profuse benchmark run` supports the same advanced flags documented in the "Advanced Evaluation Options" section (see later in this tutorial). Examples include `--ia-file`, `--valid-rel`, `--propagate-mode`, `--th-step`, `--n-cpu`, `--exclude-generic`, etc. These flags behave the same as when passed to `profuse evaluate` and can be used to customize metric computation for benchmark runs.

### Benchmark Command Parameters

The `profuse benchmark run` command supports all evaluation parameters:

- `NAME` (positional): Registered benchmark dataset name (e.g., `cafa5`, `blast_knn`)
- `PREDICTIONS` (positional): Path to a prediction file or directory (TSV/CSV or directory of `*.tsv`/`*.csv` files)

- `--go-obo`: Path to custom GO OBO file (overrides bundled benchmark OBO)
- `--go-obo-version`: (advanced) Download and use a specific GO OBO version instead of the bundled benchmark OBO (e.g., 2024-01-01)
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
- `--term-filters`: Filter terms by property ranges for stratified evaluation (see "Term Filtering" section below)
- `--plot`: Generate visualization plots and PDF report (default: False)

## Evaluate vs Benchmark Commands

ProFuSE provides two evaluation entry points: `profuse benchmark` for running registered, standardized benchmarks, and `profuse evaluate` for flexible, path-based evaluations.

Important: `profuse evaluate` requires a filesystem path and does not accept registry names. That path may be either a dataset directory (for example a local dataset or the filesystem directory of a registered benchmark, e.g. `$PROFUSE_DATA_DIR/benchmarks/cafa5/`) or an explicit ground-truth file (TSV/CSV). Crucially, unlike `profuse benchmark run`, `profuse evaluate` does not assume or automatically load bundled ontology (`go-basic.obo`) or IA (`IA.txt`) files — you must explicitly provide `--go-obo` and/or `--ia-file` when running `profuse evaluate` if those inputs are required. If you want the convenience of resolving a benchmark name and using its bundled files, use `profuse benchmark run <name>`, which resolves registry names to dataset paths and supplies bundled files as part of the benchmark flow.

### Quick comparison

- `profuse benchmark run <name>` — Registry-driven. Uses the benchmark's registered dataset (via the dataset manager) and will use bundled ontology/IA values if the benchmark supplies them. Ideal for packaged, standardized benchmark runs with fewer arguments.
- `profuse evaluate <dataset_path_or_file> <predictions>` — Path-based. The first positional argument must be either a dataset directory path (local dataset or a filesystem path to a registered benchmark) or an explicit ground-truth file (TSV/CSV). `profuse evaluate` does not accept registry names and will not automatically use any `go-basic.obo` or `IA.txt` files that happen to be next to the dataset — pass `--go-obo` and `--ia-file` to point to the exact ontology and IA files you want used.

## Evaluate (flexible, path-based input)

Use `profuse evaluate` with a filesystem path: either a dataset directory/path or an explicit ground-truth file. The command accepts two kinds of inputs for the ground truth (first positional argument):

- A dataset directory/path — ProFuSE will read the dataset files and derive ground truth; this path may point to a local/unregistered dataset or to the filesystem directory of a registered benchmark (for example `$PROFUSE_DATA_DIR/benchmarks/cafa5/`).
- An explicit ground-truth file (TSV/CSV) — use this when you only have a single ground-truth file.

Example (dataset directory path — local or path to registered benchmark):
```bash
profuse evaluate /path/to/local_dataset_dir your_predictions.tsv \
  --valid-rel "is_a,part_of" \
  --propagate-mode fill \
  --th-step 0.001 \
  --go-obo /path/to/go-basic.obo \
  --ia-file /path/to/IA.txt \
  --save-dir results/local_dataset/
```

Example (explicit files):
```bash
profuse evaluate path/to/ground_truth.tsv path/to/predictions.tsv \
  --go-obo $PROFUSE_DATA_DIR/go-basic.obo \
  --ia-file $PROFUSE_DATA_DIR/IA.txt \
  --save-dir results/
```

Note: the `predictions` argument to `profuse evaluate` accepts either a single TSV/CSV file or a directory of TSV/CSV prediction files (the directory is scanned for `*.tsv` and `*.csv`). When you pass a dataset directory path, `profuse evaluate` will derive ground truth from that dataset layout and evaluate the supplied prediction file(s) against it.

### Quick notes on GO OBO and IA

- `--go-obo` / GO OBO (`go-basic.obo`): the Gene Ontology OBO file defines GO terms and relations. When you run `profuse evaluate` you must provide the GO OBO you want used (via `--go-obo`) unless your workflow explicitly ensures the environment provides a suitable ontology.
- `--ia-file` / IA (Information Accretion / IC): a simple GO->float mapping (tab-separated) with informativeness weights for terms. Weighted CAFA metrics use these values; you must provide an `--ia-file` if you want weighted CAFA metrics to be computed.

For full parameter descriptions see the "Advanced Evaluation Options" section below.
- "is_a": Only parent-child relationships
- "is_a,part_of": Include part-whole relationships (recommended, default)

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

### Information Accretion (IA) / --ia-file

Information Accretion (IA) is a numeric weight assigned to GO terms (higher = more informative) used by weighted CAFA metrics. If you want weighted metrics you must supply an IA file via `--ia-file`; the evaluator will not automatically discover or assume an IA file.

IA files are simple tab-separated files mapping GO IDs to numeric IA values, one term per line, for example:

```
GO:0008150	0.0000
GO:0003674	1.2345
```

Benchmarks that include a precomputed IA typically place it at `$PROFUSE_DATA_DIR/benchmarks/<name>/IA.txt`. If you don't need weighted metrics, you can omit `--ia-file`.

For more information about IA computation and its role in CAFA evaluation, see the [CAFA5 evaluation discussion on Kaggle](https://www.kaggle.com/competitions/cafa-5-protein-function-prediction/discussion/405237).

#### Computing IA Values

For benchmark datasets, IA values can be computed automatically from training annotations using `IACalculator`:

```python
from profuse.evaluation.goaontology import IACalculator

# Automatically loads training data via ProteinDatasetManager and saves to IA.txt
ia_map = IACalculator.from_benchmark(
    benchmark_path="$PROFUSE_DATA_DIR/benchmarks/cafa5",
    dataset_name="cafa5",  # Uses ProteinDatasetManager to load training split
    propagate=True
)
```

The IA file will be saved in the benchmark directory and reused in future evaluations.

## Performance Optimization

### For Large Datasets
```bash
# Optimized settings for large-scale evaluation (dataset or ground-truth file accepted)
profuse evaluate <dataset_or_ground_truth> predictions.tsv \
  --th-step 0.01 \
  --n-cpu 0 \
  --save-dir results/
```

### For High Precision
```bash
# High precision evaluation (slower but more accurate)
profuse evaluate <dataset_or_ground_truth> predictions.tsv \
  --th-step 0.001 \
  --propagate-mode fill \
  --exclude-generic
```

## Term Filtering for Stratified Evaluation

ProFuSE supports filtering GO terms by their properties (Information Content, depth, or frequency) to evaluate performance separately across different term difficulty strata. This allows you to analyze how well your model performs on easy vs. hard terms.

### Using --term-filters

The `--term-filters` parameter accepts a semicolon-separated list of filter specifications in the format `property:min-max`:

- **property**: One of `ic` (Information Content), `depth` (GO DAG depth), or `frequency` (annotation count)
- **min**: Minimum value (inclusive)
- **max**: Maximum value (exclusive), or use `max` for no upper bound (infinity)

Each filter creates a separate evaluation with only terms matching the criteria.

### Examples

#### Filter by Information Content (IC)
```bash
# Evaluate separately for low IC (easy, 0-5) and high IC (hard, 5+) terms
profuse benchmark run cafa5 predictions.tsv \
  --term-filters "ic:0-5;ic:5-max" \
  --save-dir results/ic_stratified/

# More granular IC stratification
profuse benchmark run cafa5 predictions.tsv \
  --term-filters "ic:0-3;ic:3-5;ic:5-7;ic:7-max" \
  --save-dir results/ic_fine/
```

#### Filter by GO DAG Depth
```bash
# Evaluate by depth levels: shallow (0-3), medium (3-6), deep (6+)
profuse benchmark run cafa5 predictions.tsv \
  --term-filters "depth:0-3;depth:3-6;depth:6-max" \
  --save-dir results/depth_stratified/
```

#### Filter by Term Frequency
```bash
# Evaluate rare (0-100) vs common (100+) terms
profuse benchmark run cafa5 predictions.tsv \
  --term-filters "frequency:0-100;frequency:100-max" \
  --save-dir results/frequency_stratified/
```

### Output Structure

When using term filters, results are organized in subdirectories:

```
results/
└── term_filtered/
    ├── All/                    # Full evaluation (no filtering)
    │   ├── metrics_full.csv
    │   ├── metrics_best.csv
    │   ├── metrics_terms_best.csv
    │   └── plots/              # Generated when --plot is used
    │       ├── pr_curves_MFO.png
    │       ├── pr_curves_BPO.png
    │       ├── pr_curves_CCO.png
    │       ├── fmax_comparison.png
    │       ├── fmax_distribution.png
    │       ├── fmax_aupr_bar_plot.png
    │       ├── pr_curves_combined.png
    │       └── report.pdf
    ├── ic_0.0-5.0/            # Low IC terms (0-5) - same structure as All/
    ├── ic_5.0-10.0/           # Medium IC terms (5-10) - same structure as All/
    └── ic_10.0-max/           # High IC terms (10+) - same structure as All/
```

Each IC/depth/frequency bin has the same structure with metrics CSVs and plots/ subdirectory.

#### Multiple Model Comparison

When evaluating multiple models (by passing a directory of prediction files), each model's results are saved with model-specific prefixes. In this example evaluation with ic specification and two models (`model1.tsv` and `model2.tsv`) is given as an example. For other properties (depth, frequency), and more bins the structure is analogous: 

```
results/
└── term_filtered/
    ├── All/
    │   ├── model1_metrics_full.csv
    │   ├── model1_metrics_best.csv
    │   ├── model1_metrics_terms_best.csv
    │   ├── model2_metrics_full.csv
    │   ├── model2_metrics_best.csv
    │   ├── model2_metrics_terms_best.csv
    │   └── plots/              # Comparison plots for all models
    │       └── report.pdf
    ├── ic_0.0-5.0/            # Same structure with prefixed files
    └── ic_5.0-max/            # Same structure with prefixed files
```

The plotting system automatically detects multiple models and creates comparison plots within each IC/depth/frequency bin.

### How It Works

1. **Full evaluation**: First runs complete evaluation to generate per-term metrics
2. **Filtering**: Applies each filter to select relevant GO terms
3. **Re-evaluation**: Re-computes metrics for each filtered subset
4. **Results**: Each filter gets its own directory with complete metrics

This approach ensures that metrics are properly computed for each subset while maintaining consistency with the overall evaluation.

## Automatic Visualization and Plotting

ProFuSE includes an automatic plotting system that generates comprehensive visualizations and PDF reports from evaluation results. This feature is particularly useful for comparing models across different term stratification levels.

### Enabling Plots

Add the `--plot` flag to any evaluation command:

```bash
# Generate plots for a single evaluation
profuse benchmark run cafa5 predictions.tsv \
  --save-dir results/ \
  --plot

# Generate plots for term-filtered evaluation
profuse benchmark run cafa5 predictions.tsv \
  --term-filters "ic:0-5;ic:5-10;ic:10-max" \
  --save-dir results/ \
  --plot
```

By default, `--plot` is **enabled** (equivalent to `--plot`). To disable plotting, use `--no-plot`:

```bash
profuse benchmark run cafa5 predictions.tsv \
  --save-dir results/ \
  --no-plot
```

### Generated Visualizations

For each evaluation (or term-filtered bin), the following plots are generated:

1. **Precision-Recall Curves** (`pr_curves_{MFO,BPO,CCO}.png`)
   - Separate curves for each ontology aspect
   - F-score isolines for reference
   - Comparison of multiple models if available

2. **F-max Comparison** (`fmax_comparison.png`)
   - Bar chart comparing F-max scores across models
   - Averaged across ontology aspects

3. **F-max Distribution** (`fmax_distribution.png`)
   - Violin/box plots showing F-score distributions
   - Reveals model stability across thresholds

4. **F-max and AUPR Bar Plot** (`fmax_aupr_bar_plot.png`)
   - Side-by-side comparison of F-max and AUPR metrics
   - Grouped by ontology aspect

5. **Combined PR Curves** (`pr_curves_combined.png`)
   - All ontology aspects on one plot with F-score isolines
   - Useful for overall performance assessment

6. **PDF Report** (`report.pdf`)
   - Multi-page PDF combining all generated plots
   - Ordered for easy review and sharing

### Term-Filtered Plot Organization

When using `--term-filters`, plots are organized by bin:

```
results/
└── term_filtered/
    ├── All/
    │   └── plots/
    ├── ic_0.0-5.0/
    │   └── plots/
    └── ic_5.0-max/
        └── plots/
```

Each bin's `plots/` directory contains the same set of visualizations (PR curves, F-max comparisons, distributions, combined plots, and PDF report).

Each bin contains its own complete set of visualizations, allowing you to compare model performance across term difficulty levels.

### Multiple Model Visualization

The plotting system automatically detects when multiple models are being compared (from a directory of prediction files) and creates comparative visualizations:

- **PR curves**: Multiple colored lines, one per model
- **Bar charts**: Side-by-side bars for each model
- **Distributions**: Separate violins/boxes per model

Example with multiple models:

```bash
# Evaluate all models in a directory
profuse benchmark run cafa5 ./predictions_dir/ \
  --term-filters "ic:0-5;ic:5-max" \
  --save-dir results/ \
  --plot
```

This creates comparison plots within each IC bin (`All/`, `ic_0.0-5.0/`, `ic_5.0-max/`), showing how different models perform on easy vs. hard terms.

### Customizing Plot Output

The plotting system uses sensible defaults but can be customized through the Python API:

```python
from profuse.evaluation.plotting import generate_all_plots

# Generate plots manually
generate_all_plots(
    results_dir="results/",
    output_dir="custom_plots/"  # Optional custom output directory
)
```

## Output Formats

The evaluation results are saved in the specified directory with:
- `metrics_full.csv`: All metrics across all thresholds for each aspect/namespace
- `metrics_best.csv`: Best-performing threshold for each metric and aspect
- `metrics_terms_best.csv`: Per-term metrics (TP, FP, FN, precision, recall, F1) at best thresholds

If `--plot` is enabled:
- `plots/`: Directory containing generated plots (PR curves, F-max bars, etc.)
- `report.pdf`: Comprehensive PDF report summarizing the evaluation

### Troubleshooting

#### Common Issues
1. **Memory errors**: Reduce `--n-cpu` or use `--th-step 0.1`
2. **Slow evaluation**: Increase `--th-step` or reduce `--n-cpu`
3. **Missing GO terms**: Check your GO ontology version compatibility
4. **Benchmark download fails**: Check internet connection and disk space
5. **Split creation errors**: Verify dataset format and file paths