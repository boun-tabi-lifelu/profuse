# Generating the BlastKNN Dataset with profuse

This tutorial builds a BlastKNN-style temporal benchmark with the profuse pipeline: one dataset per UniProt-GOA release at two time points (t₀, t₁) and a two-way temporal split between them. Models are trained on the annotations at t₀ and tested on the proteins that gain new annotations by t₁. The time points, evidence codes and filtering criteria can be changed. The pre-built BlastKNN dataset is available with `profuse download-dataset --benchmark blast_knn`.

The benchmark can be built step by step with the CLI or in one run with the Hydra pipeline.

## CLI

### Step 1: Set the data directory

```bash
# Set data directory
export PROFUSE_DATA_DIR=~/profuse/profuse_data
mkdir -p "$PROFUSE_DATA_DIR"
```

### Step 2: Create the datasets

Create one dataset per time point with the same filtering criteria:

```bash
# Time Point 0 (Training reference)
profuse create-dataset \
  --name blast_knn_t0 \
  --goa-version 2022-11-17 \
  --evidence-codes "EXP,IDA,IPI,IMP,IGI,IEP,TAS,IC,HTP,HDA,HMP,HGI,HEP" \
  --go-version 2023-01-01 \
  --seq-sources current-swissprot,cafa5

# Time Point 1 (Test reference)
profuse create-dataset \
  --name blast_knn_t1 \
  --goa-version 2023-07-12 \
  --evidence-codes "EXP,IDA,IPI,IMP,IGI,IEP,TAS,IC,HTP,HDA,HMP,HGI,HEP" \
  --go-version 2023-01-01 \
  --seq-sources current-swissprot,cafa5
```

Evidence codes:
- Experimental: `EXP,IDA,IPI,IMP,IGI,IEP`
- Traceable author statement: `TAS`
- Inferred by curator: `IC`
- High-throughput: `HTP,HDA,HMP,HGI,HEP`

GOA `2022-11-17` is the training time point (t₀) and GOA `2023-07-12` the test time point (t₁), about eight months later.

### Step 3: Create the temporal split

```bash
profuse create-split temporal \
  --dataset blast_knn_t0 \
  --dataset-2 blast_knn_t1
```

The split is written to `$PROFUSE_DATA_DIR/benchmarks/blast_knn_t0/temporal_split/` (`--output` sets another directory). `--exp-codes` lists the evidence codes that count as experimental (see The temporal split below); `--val-ratio` and `--seed` set the validation set.

## Hydra pipeline

```bash
# Set environment
export PROFUSE_DATA_DIR=~/profuse/profuse_data
mkdir -p "$PROFUSE_DATA_DIR"

# Run complete BlastKNN pipeline
python -m profuse.data_pipeline pipeline=blastknn
```

The pipeline:
1. creates the `blast_knn_t0` dataset (GOA 2022-11-17);
2. creates the `blast_knn_t1` dataset (GOA 2023-07-12);
3. creates the temporal split with NK/LK test sets;
4. saves the split as `profuse-blastknn` in the benchmarks directory.

Overrides:

```bash
# Custom evidence codes
python -m profuse.data_pipeline pipeline=blastknn \
  pipeline.dataset_creation.filtering.evidence_codes="[EXP,IDA,IPI]"

# Custom data directory (datasets and split)
PROFUSE_DATA_DIR=/path/to/custom/dir python -m profuse.data_pipeline pipeline=blastknn

# Skip dataset creation (use existing datasets)
python -m profuse.data_pipeline pipeline=blastknn \
  pipeline.run_dataset_creation=false
```

When dataset creation is skipped, the split reads the datasets listed in `pipeline.split_creation.datasets.paths` (default: `data/benchmarks/blast_knn_t0/dataset.json` and `data/benchmarks/blast_knn_t1/dataset.json`, relative to the working directory); override it when the datasets are elsewhere.

The pipeline configuration is `experiments/configs/pipeline/blastknn.yaml`; the dataset and split settings are in `experiments/configs/dataset_creation/blastknn.yaml` and `experiments/configs/split_creation/blastknn_split.yaml`. The pipeline downloads GOA releases that are not present, applies the same filtering at both time points, and writes metadata and statistics.

## The temporal split

The two-way temporal split (`TemporalSplit` in `profuse/data/split.py`) compares the t₀ and t₁ datasets per GO aspect (MFO, BPO, CCO). An annotation counts as **experimental** when its evidence code is in `--exp-codes` (Hydra: `+pipeline.split_creation.split.exp_codes=[...]`). The default is the CAFA 5 rule, the 13 codes of Step 2.

### Test proteins and aspects

A protein is a test target in an aspect when it has experimental terms in that aspect at t₁ that it did not have at t₀, and:

- **No-Knowledge (NK)**: it had no experimental annotation in any aspect at t₀. This includes proteins that are not in the t₀ dataset.
- **Limited-Knowledge (LK)**: it had experimental annotations in another aspect, but none in this aspect, at t₀.

A protein that already had experimental annotations in an aspect at t₀ is not a target in that aspect. A protein is either NK or LK, never both, and can be a target in more than one aspect.

### Training, validation and test sets

- **Training set**: the t₀ proteins that are not test targets, with their t₀ annotations.
- **Validation set**: a random fraction of the training proteins, with their t₀ annotations, removed from the training set and used for hyperparameter tuning and model selection. Its size is set with `--val-ratio` (default: 0.1) and the draw with `--seed` (default: 42).
- **Test set**: the NK and LK targets, also saved as the subsets `test_NK` and `test_LK`.

The test annotations hold only each protein's **new experimental terms in its target aspects**. They don't hold the protein's other aspects, the terms it already had at t₀, or non-experimental terms. The files list the terms annotated directly (not propagated to their ancestors).

`test.txt` records the assignment per protein: `temporal_is_nk`, `temporal_is_lk`, `temporal_interval` (`t0_t1`), and the per-aspect flags `temporal_nk_aspects_<ASPECT>` / `temporal_lk_aspects_<ASPECT>`. `test.csv` marks the membership of each test protein in the `NK` and `LK` subsets.

## Output structure

```
data/
├── raw/
│   ├── goa/
│   │   ├── release_2022-11-17/
│   │   └── release_2023-07-12/
│   └── go/
│       └── 2023-01-01/
│           └── go-basic.obo
├── benchmarks/
│   ├── blast_knn_t0/
│   │   ├── dataset.json
│   │   ├── metadata.json
│   │   ├── statistics.txt
│   │   └── temporal_split/
│   │       ├── train.txt             # Training protein IDs (with split metadata)
│   │       ├── train_annotations.tsv # Training annotations at t₀ (CAFA5 format)
│   │       ├── train_sequences.fasta # Training sequences
│   │       ├── val.txt               # Validation protein IDs (with split metadata)
│   │       ├── val_annotations.tsv   # Validation annotations at t₀ (CAFA5 format)
│   │       ├── val_sequences.fasta   # Validation sequences
│   │       ├── test.txt              # Test protein IDs with NK/LK flags
│   │       ├── test_annotations.tsv  # Test ground truth: new experimental terms (CAFA5 format)
│   │       ├── test_sequences.fasta  # Test sequences
│   │       ├── test.csv              # NK/LK subset membership of the test proteins
│   │       ├── test_NK*              # NK test subset (.txt, _annotations.tsv, _sequences.fasta)
│   │       └── test_LK*              # LK test subset (.txt, _annotations.tsv, _sequences.fasta)
│   └── blast_knn_t1/
│       ├── dataset.json
│       ├── metadata.json
│       └── statistics.txt
```

The Hydra pipeline writes the split to `benchmarks/<split.output_name>/` (`benchmarks/profuse-blastknn/`) instead of `temporal_split/`.

## Evaluation

```bash
# Evaluate predictions on the temporal test set (NK and LK proteins)
profuse evaluate \
  "$PROFUSE_DATA_DIR/benchmarks/blast_knn_t0/temporal_split/test_annotations.tsv" \
  my_predictions.tsv \
  --go-obo-version 2024-01-01 \
  --save-dir results/temporal_evaluation/
```

`test_NK_annotations.tsv` and `test_LK_annotations.tsv` in the same directory evaluate the NK and LK subsets.

Other `create-dataset` options (output formats, obsolete-term handling, propagation, support threshold, structures) are described in [Dataset Creation](dataset_creation.md), and other split types in [Split Creation](split_creation.md).
