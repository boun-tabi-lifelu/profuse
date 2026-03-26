# Training Alignment-Based Baselines

This tutorial provides a comprehensive guide to training alignment-based baseline methods (BLAST, Diamond, MMseqs2) for protein function prediction using ProFuSE. These methods transfer GO term annotations from similar proteins found through sequence alignment.

## Overview

Alignment-based methods work by:
1. Building a database of proteins with known GO annotations
2. Aligning query proteins against this database
3. Transferring GO annotations from matched proteins based on scoring schemes

ProFuSE supports three popular alignment tools:
- **BLAST**: BLAST-based k-NN prediction
- **Diamond**: DIAMOND-based k-NN prediction
- **MMseqs2**: MMseqs2-based k-NN prediction

## HF Hub artifact workflow (baselines)

Train/evaluate and push baseline artifacts:

```bash
python -m profuse.baseline \
    mode=train_eval \
    baseline=mmseqs2 \
    dataset.dataset_name=cafa5 \
    dataset.aspect=MFO \
    exp_name=mmseqs2_cafa5_mfo \
    baseline.push_to_hub=true \
    baseline.hub_repo_id=your-org/profuse-cafa5-mfo-mmseqs2 \
    baseline.hub_private=true \
    baseline.hub_token=${HF_TOKEN}
```

Inference by loading artifacts from HF Hub:

```bash
python -m profuse.baseline \
    mode=inference \
    baseline=mmseqs2 \
    baseline.load_from_hub=true \
    baseline.hub_repo_id=your-org/profuse-cafa5-mfo-mmseqs2 \
    dataset.fasta_path=data/queries.fasta \
    output_dir=predictions/mmseqs2_hf
```

Notes:
- `baseline.hub_repo_id` is the direct repo selector.
- If unset, ProFuSE falls back to `baseline.hub_repo_prefix` + `${dataset.dataset_name}_${baseline.baseline_type}`.
- `baseline.hub_revision`, `baseline.hub_cache_dir`, and `baseline.hub_local_files_only` are available for pinned/offline loading.

## Architecture and Pipeline

### The Baseline Pipeline Flow

```
┌─────────────────┐
│ Dataset Loading │ → Loads benchmark dataset (e.g., CAFA3, CAFA5)
└────────┬────────┘   Splits into train/test sets
         │
         ↓
┌─────────────────┐
│ Database Build  │ → Creates searchable database from training sequences
└────────┬────────┘   with associated GO annotations
         │
         ↓
┌─────────────────┐
│ Alignment Search│ → Aligns test sequences against database
└────────┬────────┘   Returns top-k hits with alignment scores
         │
         ↓
┌─────────────────┐
│ Score & Transfer│ → Applies scoring scheme to compute GO term scores
└────────┬────────┘   from alignment results
         │
         ↓
┌─────────────────┐
│ Save Predictions│ → Outputs CSV with (protein_id, go_term, score)
└─────────────────┘

```

### Key Components

**1. Baseline.py** (`profuse/baseline.py`)
- Main entry point for running alignment-based baselines
- Orchestrates the entire pipeline from data loading to prediction saving
- Handles both training (database creation + inference) and inference-only modes

**2. BaselineDataModule** (`profuse/data/modules/`)
- Manages data loading for baseline methods
- Creates train/test splits from benchmark datasets
- Provides protein sequences and GO annotations

**3. Baseline Models** (`profuse/models/baselines/`)
- **`blast.py`**: BLAST wrapper with configurable parameters
- **`diamond.py`**: Diamond alignment with sensitivity modes
- **`mmseqs2.py`**: MMseqs2 with cascaded clustering options
- **`factory.py`**: Factory for instantiating baseline models

**4. Scoring Schemes**
- **`best_hit`**: Use only the top alignment hit
- **`bitscore`**: Weight by alignment bitscore
- **`bitscore_identity`**: Combine bitscore and sequence identity

## Example 1: Diamond on CAFA3

### Complete Script Walkthrough

Let's examine a production script for running Diamond baseline on CAFA3:

```bash
#!/bin/bash

# 1. Stop on errors - ensures script fails immediately on any error
set -euo pipefail

# 2. Navigate to project directory
cd ~/profuse

# 3. Install/Update dependencies
python -m pip install -U pip
pip install -e .

# 4. Set Data Directory - where benchmarks and raw data are stored
export PROFUSE_DATA_DIR=~/profuse/profuse_data/

# 5. Set Temporary Directory - for intermediate alignment files
export TMPDIR=/tmp/profuse_tmp_$$
export TEMP=$TMPDIR
export TMP=$TMPDIR
mkdir -p $TMPDIR
chmod 755 $TMPDIR

# 6. Cleanup trap - removes temporary files on exit
trap "rm -rf $TMPDIR" EXIT

echo "========================================"
echo "Running Diamond baseline - MFO"
echo "========================================"

# Main baseline command for Molecular Function Ontology (MFO)
python profuse/baseline.py \
    baseline.baseline_type=diamond \
    baseline.scoring_scheme=bitscore \
    dataset.aspect=MFO \
    baseline.num_workers=20 \
    dataset.dataset_name=cafa3 \
    dataset.go_obo_path=go.obo \
    exp_name=diamond \
    mode=train_eval \
    baseline.work_dir=models/cafa3/MFO/diamond \
    output_dir=predictions/cafa3/diamond

# Benchmark the predictions
profuse benchmark run cafa3 \
    predictions/cafa3/diamond/predictions_MFO_diamond.csv \
    --n-cpu 8 \
    --go-obo $PROFUSE_DATA_DIR/benchmarks/cafa3/go.obo \
    --save-dir results/cafa3/diamond/mfo/
```

### Command Line Parameters Explained

#### Baseline Configuration

```yaml
baseline.baseline_type=diamond
```
- Specifies which alignment tool to use (blast/diamond/mmseqs2)
- Diamond is chosen for its speed-accuracy tradeoff

```yaml
baseline.scoring_scheme=bitscore
```
- How to compute GO term scores from alignment hits
- **Options**:
  - `best_hit`: Transfer only from top hit
  - `bitscore`: Weight by alignment bitscore
  - `bitscore_identity`: Combine bitscore and sequence identity (default)

```yaml
baseline.num_workers=20
```
- Number of parallel threads for alignment search
- Higher values speed up database search
- Should match or be less than available CPU cores

```yaml
baseline.work_dir=models/cafa3/MFO/diamond
```
- Directory where Diamond database files are stored
- Structure: `{work_dir}/database.dmnd` (Diamond database)
- Allows reusing databases across multiple runs

#### Dataset Configuration

```yaml
dataset.aspect=MFO
```
- GO aspect to predict: MFO (Molecular Function), BPO (Biological Process), or CCO (Cellular Component)
- Filters dataset to proteins with annotations in this aspect

```yaml
dataset.dataset_name=cafa3
```
- Which benchmark dataset to use
- Must exist in `$PROFUSE_DATA_DIR/benchmarks/cafa3/`

```yaml
dataset.go_obo_path=go.obo
```
- Path to GO ontology file for annotation propagation
- Relative to dataset directory or absolute path

#### Pipeline Configuration

```yaml
mode=train_eval
```
- **Modes**:
  - `train_eval`: Build database from training set, evaluate on test set
  - `inference`: Use existing database, only run inference
  - `train_only`: Only build database, don't evaluate

```yaml
exp_name=diamond
```
- Experiment identifier for organizing outputs
- Used in prediction filenames: `predictions_{ASPECT}_{exp_name}.csv`

```yaml
output_dir=predictions/cafa3/diamond
```
- Where to save prediction CSV files
- Format: `{output_dir}/predictions_{ASPECT}_{exp_name}.csv`

### Configuration Files

#### Diamond Configuration (`profuse/conf/baseline/diamond.yaml`)

```yaml
_target_: profuse.models.baselines.factory.BaselineConfig

baseline_type: diamond
scoring_scheme: bitscore_identity
k: 25                      # Number of top hits to consider
e_value: 0.001             # E-value threshold for alignment significance
coverage_threshold: null   # Minimum coverage (null = no filtering)
sensitivity: sensitive     # Diamond sensitivity mode
diamond_exe: diamond       # Diamond executable name/path
work_dir: models/${dataset.dataset_name}/${dataset.aspect}/${exp_name}/
db_basename: database      # Database file prefix
hub_repo_prefix: ${env.HF_HUB_REPO_PREFIX}
num_workers: 20
```

**Key Parameters**:

- **`k: 25`**: Consider top 25 alignment hits per query
  - Higher k captures more distant homologs
  - Lower k focuses on closest matches
  - Tradeoff: recall vs. precision

- **`e_value: 0.001`**: E-value cutoff for statistical significance
  - Lower values = more stringent (fewer false positives)
  - Typical range: 1e-3 to 1e-10
  - Diamond default: 0.001

- **`sensitivity`**: Diamond search sensitivity
  - `fast`: Fastest, least sensitive
  - `mid-sensitive`, `sensitive`: Balanced (recommended)
  - `more-sensitive`, `very-sensitive`, `ultra-sensitive`: Slower but more thorough

#### Dataset Configuration Override

When running baselines, you can override dataset parameters:

```yaml
dataset:
  dataset_name: cafa3
  aspect: MFO
  batch_size: 16
  num_workers: 4
  go_obo_path: go.obo
  download_if_missing: true
  report_stats: true
```

### Understanding the Data Flow

#### 1. Data Loading Phase

```python
# In baseline.py
datamodule = BaselineProteinDataModule(
    source=cfg.dataset.source,
    format=cfg.dataset.format,
    dataset_name=cfg.dataset.dataset_name,
    aspect=cfg.dataset.aspect,
    # ...
)
datamodule.setup(stage="fit")
```

**What happens**:
- Loads CAFA3 dataset from `$PROFUSE_DATA_DIR/benchmarks/cafa3/`
- Reads train/test splits from benchmark
- Filters proteins by aspect (MFO/BPO/CCO)
- Extracts protein sequences and GO annotations

#### 2. Database Building Phase

```python
# In diamond.py
baseline_model.build_database(
    proteins=train_proteins,
    output_db_path=work_dir / "database"
)
```

**What happens**:
- Creates FASTA file from training protein sequences
- Runs `diamond makedb` to create binary database
- Stores database at `models/cafa3/MFO/diamond/database.dmnd`
- This database can be reused for future inference

**Diamond command executed**:
```bash
diamond makedb \
    --in train_sequences.fasta \
    --db models/cafa3/MFO/diamond/database.dmnd \
    --threads 20
```

#### 3. Alignment Search Phase

```python
# In diamond.py
hits = baseline_model.search(
    queries=test_proteins,
    database=database_path,
    top_k=25,
    e_value=0.001
)
```

**What happens**:
- Aligns each test protein against the database
- Returns top-k hits with alignment scores
- Uses Diamond's sensitivity mode (sensitive/very-sensitive)

**Diamond command executed**:
```bash
diamond blastp \
    --query test_sequences.fasta \
    --db models/cafa3/MFO/diamond/database.dmnd \
    --out results.tsv \
    --outfmt 6 \           # Tabular output
    --max-target-seqs 25 \ # Top 25 hits
    --evalue 0.001 \       # E-value threshold
    --sensitive \           # Sensitivity mode
    --threads 20
```

#### 4. GO Term Scoring Phase

```python
# In baseline.py
predictions = baseline_model.score_and_predict(
    hits=alignment_hits,
    train_annotations=train_go_annotations,
    scoring_scheme="bitscore"
)
```

**Scoring schemes explained**:

**Bitscore weighting**:
```text
score(protein_i, go_term) = Σ (bitscore_ij / max_bitscore) * present(protein_j, go_term)
                            j∈hits
```
- Weights each hit by normalized bitscore
- Sums contributions from all hits having the GO term
- Higher bitscore = more confident transfer

**Bitscore-Identity weighting**:
```text
score(protein_i, go_term) = Σ (bitscore_ij * identity_ij) * present(protein_j, go_term)
                            j∈hits
```
- Combines alignment bitscore with sequence identity percentage
- More conservative: requires both good alignment and high similarity

#### 5. Prediction Output Phase

```python
# In baseline.py
save_predictions_to_csv(
    predictions=predictions,
    output_path=output_dir / f"predictions_{aspect}_{exp_name}.csv"
)
```

**Output format** (`predictions_MFO_diamond.csv`):
```text
protein_id,go_term,score
T99990000043,GO:0003677,0.95
T99990000043,GO:0003824,0.87
T99990000043,GO:0016787,0.78
...
```

Each row represents a predicted GO term for a protein with confidence score.

### Benchmarking Results

After generating predictions, evaluate against ground truth:

```bash
profuse benchmark run cafa3 \
    predictions/cafa3/diamond/predictions_MFO_diamond.csv \
    --n-cpu 8 \
    --go-obo $PROFUSE_DATA_DIR/benchmarks/cafa3/go.obo \
    --save-dir results/cafa3/diamond/mfo/
```

**This command**:
1. Loads ground truth annotations from CAFA3 test set
2. Propagates GO terms using ontology hierarchy
3. Computes CAFA metrics (Fmax, Smin, AUPR)
4. Saves detailed results to `results/cafa3/diamond/mfo/`

**Output files**:
- `metrics_best.csv`: Best threshold metrics (Fmax, Smin, AUPR with optimal thresholds)
- `metrics_full.csv`: Full metrics across all thresholds (precision, recall, F-measure curves)

## Example 2: MMseqs2 on CAFA5
### Script Example

```bash
#!/bin/bash

set -euo pipefail
cd ~/profuse

export PROFUSE_DATA_DIR=~/profuse/profuse_data/
export TMPDIR=/tmp/profuse_tmp_$$
mkdir -p $TMPDIR
trap "rm -rf $TMPDIR" EXIT

echo "Running MMseqs2 baseline on CAFA5"

# Train on CAFA5, inference on CAFA5 test set
python profuse/baseline.py \
    baseline.baseline_type=mmseqs2 \
    baseline.scoring_scheme=bitscore_identity \
    dataset.aspect=MFO \
    baseline.num_workers=32 \
    dataset.dataset_name=cafa5 \
    dataset.go_obo_path=go.obo \
    exp_name=mmseqs2 \
    mode=train_eval \
    baseline.work_dir=models/cafa5/MFO/mmseqs2 \
    baseline.sensitivity=sensitive \
    baseline.k=50 \
    output_dir=predictions/cafa5/mmseqs2

# Evaluate
profuse benchmark run cafa5 \
    predictions/cafa5/mmseqs2/predictions_MFO_mmseqs2.csv \
    --n-cpu 16 \
    --go-obo $PROFUSE_DATA_DIR/benchmarks/cafa5/go.obo \
    --save-dir results/cafa5/mmseqs2/mfo/
```

### MMseqs2-Specific Configuration

#### MMseqs2 Configuration (`profuse/conf/baseline/mmseqs2.yaml`)

```yaml
_target_: profuse.models.baselines.factory.BaselineConfig

baseline_type: mmseqs2
scoring_scheme: bitscore_identity
k: 50                      # MMseqs2 can handle more hits efficiently
e_value: 0.001
coverage_threshold: 0.3    # Minimum alignment coverage
sensitivity: sensitive     # MMseqs2 sensitivity preset
mmseqs_exe: mmseqs        # MMseqs2 executable
work_dir: models/${dataset.dataset_name}/${dataset.aspect}/${exp_name}/
db_basename: database
num_workers: 32           # MMseqs2 benefits from high parallelism
```

**Key differences from Diamond**:

- **Higher k**: MMseqs2 can efficiently retrieve more hits (k=50 vs k=25)
- **Coverage threshold**: Filters alignments by query/target coverage
- **Parallel efficiency**: Better multi-threading scaling

### MMseqs2 Sensitivity Modes

```yaml
sensitivity: sensitive
```

**MMseqs2 presets**:
- `fast`: k-mer based, very fast
- `sensitive`: Default, good balance
- `more-sensitive`: Two-pass search
- `very-sensitive`: Three-pass with realignment
- `ultra-sensitive`: Most thorough, slower

### Understanding MMseqs2 Pipeline

#### Database Creation

```bash
mmseqs createdb train_sequences.fasta targetDB
mmseqs createindex targetDB tmp --threads 32
```

**What it does**:
- Creates k-mer indexed database for fast searching
- Builds sequence profiles for sensitive alignment
- Stores in binary format for efficient access

#### Search Execution

```bash
mmseqs search \
    queryDB targetDB resultDB tmp \
    --threads 32 \
    -e 0.001 \           # E-value threshold
    -k 50 \              # Top k hits
    --cov-mode 0 \       # Coverage mode
    --sensitivity 5.7    # Sensitivity (sensitive preset)
```

**MMseqs2 workflow**:
1. **K-mer matching**: Fast pre-filtering using k-mers
2. **Ungapped extension**: Extends promising k-mer matches
3. **Gapped alignment**: Smith-Waterman for top candidates
4. **Result aggregation**: Combines hits and computes scores

#### Converting Results

```bash
mmseqs convertalis \
    queryDB targetDB resultDB result.tsv \
    --format-output "query,target,pident,alnlen,mismatch,gapopen,qstart,qend,tstart,tend,evalue,bits"
```

Produces tab-separated output compatible with BLAST format.

## Running Multi-Aspect Experiments

For comprehensive benchmarking, run all three GO aspects:

```bash
#!/bin/bash

set -euo pipefail

# Array of aspects
ASPECTS=("MFO" "BPO" "CCO")
BASELINE="diamond"  # or mmseqs2, blast
DATASET="cafa3"

for ASPECT in "${ASPECTS[@]}"; do
    echo "========================================"
    echo "Running $BASELINE - $ASPECT"
    echo "========================================"
    
    python profuse/baseline.py \
        baseline.baseline_type=$BASELINE \
        baseline.scoring_scheme=bitscore_identity \
        dataset.aspect=$ASPECT \
        baseline.num_workers=20 \
        dataset.dataset_name=$DATASET \
        dataset.go_obo_path=go.obo \
        exp_name=$BASELINE \
        mode=train_eval \
        baseline.work_dir=models/$DATASET/$ASPECT/$BASELINE \
        output_dir=predictions/$DATASET/$BASELINE
    
    # Benchmark
    profuse benchmark run $DATASET \
        predictions/$DATASET/$BASELINE/predictions_${ASPECT}_${BASELINE}.csv \
        --n-cpu 8 \
        --go-obo $PROFUSE_DATA_DIR/benchmarks/$DATASET/go.obo \
        --save-dir results/$DATASET/$BASELINE/${ASPECT,,}/
done
```

## Performance Optimization Tips

### 1. Database Reuse

Once built, databases can be reused for multiple inference runs:

```bash
# First run: Build database and evaluate
python profuse/baseline.py mode=train_eval baseline.work_dir=models/cafa3/MFO/diamond ...

# Subsequent runs: Reuse database
python profuse/baseline.py mode=inference baseline.work_dir=models/cafa3/MFO/diamond ...
```

### 2. Batch Processing

For large test sets, process in batches to manage memory:

```yaml
dataset:
  batch_size: 100  # Process 100 proteins at a time
  num_workers: 4   # Parallel data loading
```

### 3. Sensitivity vs Speed Tradeoff

Choose sensitivity based on your needs:

**For speed** (exploratory analysis):
```yaml
baseline:
  sensitivity: fast
  k: 10
```

**For accuracy** (final benchmarks):
```yaml
baseline:
  sensitivity: very-sensitive
  k: 50
```

### 4. Parallel Execution

Maximize CPU utilization:

```yaml
baseline:
  num_workers: ${os.cpu_count()}  # Use all available cores
```

## Troubleshooting

### Common Issues

**1. Database not found**
```
Error: Database file not found at models/cafa3/MFO/diamond/database.dmnd
```
**Solution**: Run with `mode=train_eval` to build database first.

**2. Out of memory**
```
MemoryError: Unable to allocate array
```
**Solution**: Reduce `baseline.k` or `dataset.batch_size`.

**3. Diamond/MMseqs2 not found**
```
FileNotFoundError: diamond executable not found
```
**Solution**: Install alignment tool or specify full path:
```yaml
baseline:
  diamond_exe: /usr/local/bin/diamond
```

**4. Slow alignment search**
```
Search taking > 1 hour for 1000 proteins
```
**Solution**: 
- Increase `num_workers`
- Use faster sensitivity mode

## Summary

This tutorial covered:
- Architecture of alignment-based baselines in ProFuSE
- Detailed walkthrough of Diamond and MMseqs2 pipelines
- Configuration options and their effects
- Understanding data flow from loading to prediction
- Performance optimization strategies

**Key takeaways**:
1. Alignment-based baselines provide interpretable predictions by transferring annotations from homologous proteins
2. Scoring schemes (best_hit, bitscore, bitscore_identity) determine how alignment evidence is weighted
3. Database reuse enables efficient inference without rebuilding for each experiment
4. Sensitivity modes control the thoroughness of alignment search (higher sensitivity finds more distant homologs)
5. Configuration parameters (k, e_value, coverage_threshold) allow fine-tuning precision-recall tradeoffs

**Next steps**:
- Experiment with different scoring schemes
- Compare baseline performance across aspects
- Use baseline predictions in ensemble models (see Ensemble Tutorial)
