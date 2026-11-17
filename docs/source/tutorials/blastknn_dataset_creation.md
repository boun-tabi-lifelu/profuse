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
  --name blastknn_t0 \
  --goa-version 2022-11-17 \
  --evidence-codes "EXP,IDA,IPI,IMP,IGI,IEP,TAS,IC,HTP,HDA,HMP,HGI,HEP" \
  --go-version 2023-01-01 \
  --seq-sources current-swissprot,cafa5

# Time Point 1 (Test reference)
profuse create-dataset \
  --name blastknn_t1 \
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
  --dataset blastknn_t0 \
  --dataset-2 blastknn_t1
```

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
  dataset_creation.filtering.evidence_codes="[EXP,IDA,IPI]"

# Custom output directory
python -m profuse.data_pipeline pipeline=blastknn \
  output.data_dir=/path/to/custom/dir

# Skip dataset creation (use existing datasets)
python -m profuse.data_pipeline pipeline=blastknn \
  run_dataset_creation=false
```

The pipeline configuration is `profuse/conf/pipeline/blastknn.yaml`. The pipeline downloads GOA releases that are not present, applies the same filtering at both time points, and writes metadata and statistics.

## The temporal split

The split follows the CAFA time-aware protocol.

**Training set**: proteins of the t₀ dataset that do not gain new experimental annotations by t₁.

**Validation set**: a random subset of the training proteins, with their t₀ annotations, used for hyperparameter tuning and model selection. Its size is set with `--val-ratio` (default: 10% of the training set).

**Test sets**:

1. **No-Knowledge (NK)**: UniProt IDs that are in the t₁ dataset but not in the t₀ dataset and have at least one experimental annotation at t₁. Per aspect:
   - `test_datasets['nk']['MFO']`: NK proteins with new Molecular Function annotations
   - `test_datasets['nk']['BPO']`: NK proteins with new Biological Process annotations
   - `test_datasets['nk']['CCO']`: NK proteins with new Cellular Component annotations
2. **Limited-Knowledge (LK)**: proteins in both datasets that had experimental evidence in one or two ontologies at t₀, had none in the evaluated ontology at t₀, and gain at least one new experimental annotation in it by t₁. Per aspect:
   - `test_datasets['lk']['MFO']`: LK proteins gaining new MF annotations
   - `test_datasets['lk']['BPO']`: LK proteins gaining new BP annotations
   - `test_datasets['lk']['CCO']`: LK proteins gaining new CC annotations
3. **Combined**: `test_datasets['nk_lk']`, the union of the NK and LK proteins across all aspects, without duplicates, used for the overall evaluation.

## Output structure

```
data/
├── raw/
│   ├── goa/
│   │   ├── release_2022-11-17/
│   │   └── release_2023-07-12/
├── benchmarks/
│   ├── exp_seq_t0/
│   │   ├── dataset.json
│   │   ├── metadata.json
│   │   ├── statistics.txt
│   │   └── temporal_split/
│           ├── train.tsv             
│           ├── val.tsv               
│           ├── test.tsv            
│   ├── exp_seq_t1/
│   │   ├── dataset.json
│   │   ├── metadata.json
│   │   └── statistics.txt
```

## Evaluation

```bash
# Evaluate predictions on the temporal test set
profuse evaluate \
  data/benchmarks/exp_seq_t0/temporal_split/nk_lk.txt \
  my_predictions.tsv \
  --go-obo-version 2024-01-01 \
  --save-dir results/temporal_evaluation/
```

Other `create-dataset` options (output formats, obsolete-term handling, propagation, support threshold, structures) are described in [Dataset Creation](dataset_creation.md), and other split types in [Split Creation](split_creation.md).
