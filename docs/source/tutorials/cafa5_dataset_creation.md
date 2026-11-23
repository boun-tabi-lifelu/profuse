# Generating the CAFA5 Dataset with profuse

This tutorial builds a CAFA5-style temporal benchmark with the profuse pipeline: one dataset per UniProt-GOA release at three time points (t₀, t₁, t₂) and a three-way temporal split. Models are trained on the annotations at t₀, validated on the proteins that gain annotations between t₀ and t₁, and tested on the proteins that gain annotations between t₁ and t₂. The GOA releases, evidence codes and filtering criteria can be changed. The pre-built CAFA5 dataset is available with `profuse download-dataset --benchmark cafa5`.

In CAFA5, participants receive a training set and a held-out protein set for blind inference; the ground truth is released after the challenge. The temporal benchmarks built here have test sets with ground truth, so they can be evaluated during model development, alongside the official CAFA evaluation.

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
# Time Point 0 (Training reference - GOA 2022-11-17)
profuse create-dataset \
  --name cafa5_t0 \
  --goa-version 2022-11-17 \
  --evidence-codes "EXP,IDA,IPI,IMP,IGI,IEP,HTP,HDA,HMP,HGI,HEP,TAS,IC" \
  --seq-sources current-swissprot,cafa5 \
  --go-version 2023-01-01 \
  --filter-cafa5 \
  --max-workers 8

# Time Point 1 (Validation reference - GOA 2023-07-12)
profuse create-dataset \
  --name cafa5_t1 \
  --goa-version 2023-07-12 \
  --evidence-codes "EXP,IDA,IPI,IMP,IGI,IEP,HTP,HDA,HMP,HGI,HEP,TAS,IC" \
  --seq-sources current-swissprot,cafa5 \
  --go-version 2023-01-01 \
  --filter-cafa5 \
  --max-workers 8

# Time Point 2 (Test reference - GOA 2023-12-04)
profuse create-dataset \
  --name cafa5_t2 \
  --goa-version 2023-12-04 \
  --evidence-codes "EXP,IDA,IPI,IMP,IGI,IEP,HTP,HDA,HMP,HGI,HEP,TAS,IC" \
  --seq-sources current-swissprot,cafa5 \
  --go-version 2023-01-01 \
  --filter-cafa5 \
  --max-workers 8
```

Evidence codes:
- Experimental: `EXP,IDA,IPI,IMP,IGI,IEP`
- High-throughput: `HTP,HDA,HMP,HGI,HEP`
- Traceable author statement: `TAS`
- Inferred by curator: `IC`

These are the 13 codes CAFA 5 counts, both for the annotations known before the challenge and for the new ground truth. The temporal split in Step 3 uses the same 13 codes by default.

Time points:
- `2022-11-17` (GOA 212): t₀, training annotations
- `2023-07-12` (GOA 216): t₁, validation and hyperparameter tuning
- `2023-12-04` (GOA 218): t₂, final evaluation

Parameters:
- `--go-version 2023-01-01`: GO ontology version used for term mapping and aspect classification at all time points.
- `--filter-cafa5`: keeps only the proteins in the official CAFA5 training set and test superset.
- `--max-workers 8`: parallel workers for data processing and sequence retrieval.

### Step 3: Create the three-way temporal split

```bash
profuse create-split temporal \
  --dataset cafa5_t0 \
  --dataset-2 cafa5_t1 \
  --dataset-3 cafa5_t2 \
  --exp-codes "EXP,IDA,IPI,IMP,IGI,IEP,TAS,IC,HTP,HDA,HMP,HGI,HEP"
```

`--exp-codes` lists the evidence codes that count as experimental when the split decides NK/LK and builds the validation and test annotations (see The Three-Way Temporal Split below). The value above is the default, the CAFA 5 rule. `--exp-codes "EXP,IDA,IPI,IMP,IGI,IEP,TAS,IC"` leaves out the high-throughput codes.

## Hydra pipeline

```bash
# Set environment
export PROFUSE_DATA_DIR=~/profuse/profuse_data
mkdir -p "$PROFUSE_DATA_DIR"

# Run complete CAFA5 pipeline
python -m profuse.data_pipeline pipeline=cafa5
```

The pipeline:
1. creates the `cafa5_t0` dataset (GOA 2022-11-17);
2. creates the `cafa5_t1` dataset (GOA 2023-07-12);
3. creates the `cafa5_t2` dataset (GOA 2023-12-04);
4. creates the three-way temporal split with NK/LK test sets;
5. saves the split as `profuse-cafa5` in the benchmarks directory.

The dataset settings (`experiments/configs/dataset_creation/cafa5.yaml`) use the GOA releases, evidence codes, sequence sources and worker count of the CLI steps, but set no GO release and no CAFA5 protein filter: without a GO release the annotations are not propagated or checked against the ontology, and the proteins are not restricted to the CAFA5 training set and test superset. The equivalent of `--go-version 2023-01-01 --filter-cafa5` is:

```bash
python -m profuse.data_pipeline pipeline=cafa5 \
  "+pipeline.dataset_creation.sources.go.versions=[2023-01-01]" \
  +pipeline.dataset_creation.datasets.0.filter_cafa5=true \
  +pipeline.dataset_creation.datasets.1.filter_cafa5=true \
  +pipeline.dataset_creation.datasets.2.filter_cafa5=true
```

Overrides:

```bash
# Custom evidence codes
python -m profuse.data_pipeline pipeline=cafa5 \
  pipeline.dataset_creation.filtering.evidence_codes="[EXP,IDA,IPI]"

# Custom data directory (datasets and split)
PROFUSE_DATA_DIR=/path/to/custom/dir python -m profuse.data_pipeline pipeline=cafa5

# Skip dataset creation (use existing datasets)
python -m profuse.data_pipeline pipeline=cafa5 \
  pipeline.run_dataset_creation=false

# Only create datasets, skip splitting
python -m profuse.data_pipeline pipeline=cafa5 \
  pipeline.run_split_creation=false
```

When dataset creation is skipped, the split reads the datasets listed in `pipeline.split_creation.datasets.paths` (default: `data/benchmarks/cafa5_t<i>/dataset.json`, relative to the working directory); override it when the datasets are elsewhere.

The pipeline configuration is `experiments/configs/pipeline/cafa5.yaml`; the split settings, including `split.exp_codes`, are in `experiments/configs/split_creation/cafa5_split.yaml`. The pipeline downloads GOA releases that are not present, applies the same filtering at the three time points, and writes metadata and statistics.

## The Three-Way Temporal Split

The three-way temporal split follows the CAFA 5 no-knowledge / limited-knowledge protocol, applied twice: t₀ → t₁ gives the validation set and t₁ → t₂ gives the test set. Proteins are assigned per GO aspect (MFO, BPO, CCO).

An annotation counts as **experimental** when its evidence code is in `--exp-codes` (config: `split.exp_codes`). The default is the CAFA 5 rule: `EXP, IDA, IPI, IMP, IGI, IEP, TAS, IC, HTP, HDA, HMP, HGI, HEP`.

### Target Proteins and Aspects

For an interval (earlier snapshot → later snapshot), a protein is a target in an aspect when it gains at least one new experimental term in that aspect, and:

- **No-Knowledge (NK)**: it had no experimental annotation in any aspect at the earlier snapshot. This includes proteins that are not in the earlier snapshot.
- **Limited-Knowledge (LK)**: it had experimental annotations in another aspect, but none in this aspect, at the earlier snapshot.

A protein that already had experimental annotations in an aspect is not a target in that aspect (CAFA 5's partial-knowledge setting, which is not built here). A protein is either NK or LK in an interval, never both.

### Training, Validation and Test Sets

- **Training set**: the t₀ proteins that are not validation or test targets, with their t₀ annotations.
- **Validation set**: the NK and LK targets of t₀ → t₁.
- **Test set**: the NK and LK targets of t₁ → t₂, also saved as the subsets `test_NK` and `test_LK`.

The validation and test annotations hold only each protein's **new experimental terms in its target aspects**. They don't hold the protein's other aspects, the terms it already had, or non-experimental terms. The files list the terms annotated directly (not propagated to their ancestors). The dataset loader and the evaluator propagate them with the GO ontology.

A protein can be in both the validation and the test set, for example NK in BPO for t₀ → t₁ and LK in MFO for t₁ → t₂. Each set then holds only its own interval's terms.

`<split>.txt` records the assignment per protein: `three_way_temporal_is_nk`, `three_way_temporal_is_lk`, `three_way_temporal_interval`, and the per-aspect flags `three_way_temporal_nk_aspects_<ASPECT>` / `three_way_temporal_lk_aspects_<ASPECT>`.

## Output Structure

```
data/
├── raw/
│   ├── goa/
│   │   ├── release_2022-11-17/
│   │   ├── release_2023-07-12/
│   │   └── release_2023-12-04/
│   └── go/
│       └── 2023-01-01/
│           └── go-basic.obo
├── benchmarks/
│   ├── cafa5_t0/
│   │   ├── dataset.json
│   │   ├── metadata.json
│   │   ├── statistics.txt
│   │   └── temporal_split/
│   │       ├── train.txt             # Training protein IDs (with split metadata)
│   │       ├── train_annotations.tsv # Training annotations (protein_id, go_term, aspect)
│   │       ├── train_sequences.fasta # Training sequences
│   │       ├── val.txt               # Validation protein IDs with NK/LK flags
│   │       ├── val_annotations.tsv   # Validation targets: new experimental terms (CAFA5 format)
│   │       ├── val_sequences.fasta   # Validation sequences
│   │       ├── test.txt              # Test protein IDs with NK/LK flags
│   │       ├── test_annotations.tsv  # Test ground truth: new experimental terms (CAFA5 format)
│   │       ├── test_sequences.fasta  # Test sequences
│   │       ├── test.csv              # NK/LK subset membership of the test proteins
│   │       ├── test_NK*              # NK test subset (.txt, _annotations.tsv, _sequences.fasta)
│   │       └── test_LK*              # LK test subset (.txt, _annotations.tsv, _sequences.fasta)
│   ├── cafa5_t1/
│   │   ├── dataset.json
│   │   ├── metadata.json
│   │   └── statistics.txt
│   └── cafa5_t2/
│       ├── dataset.json
│       ├── metadata.json
│       └── statistics.txt
```

The Hydra pipeline writes the split to `benchmarks/<split.output_name>/` (`benchmarks/profuse-cafa5/`) instead of `temporal_split/`.
