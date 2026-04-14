# Sequence Baselines, Temporal Robustness, and GO Semantic Drift

This guide covers:

- `mmseqs2`
- `diamond`
- `blast`
- `naive`

It is the command reference for:

- sequence novelty experiments
- information-content, ontology-depth, and term-frequency slices
- support-threshold dataset variants for baselines
- temporal robustness on `profuse-cafa5`
- GO semantic drift re-evaluation without retraining
- final result assembly inputs

Use the shared conventions in
[experiments_overview.md](experiments_overview.md) first.

## Shared setup

```bash
export ROOT=$PWD
export ASPECT=MFO
export THRESHOLDS=0.4,0.5,0.7,0.95

export HF_ORG=boun-tabi-lifelu
export HF_TOKEN=...

export IC_FILTERS='ic:0-5;ic:5-10;ic:10-max'
export DEPTH_FILTERS='depth:0-3;depth:4-7;depth:8-max'
export FREQ_FILTERS='frequency:0-10;frequency:10-100;frequency:100-max'
```

Choose one source dataset at a time for the sequence baseline runs.

CAFA3:

```bash
export DATASET_ID=cafa3
export SOURCE_DATASET_DIR=$ROOT/data/benchmarks/$DATASET_ID
export GO_OBO=$SOURCE_DATASET_DIR/go.obo
```

ProFuSE-CAFA5:

```bash
export DATASET_ID=profuse-cafa5
export SOURCE_DATASET_DIR=$ROOT/data/benchmarks/$DATASET_ID
export GO_OBO=$ROOT/data/benchmarks/cafa5/Train/go-basic.obo
```

BLAST-kNN:

```bash
export DATASET_ID=blast_knn
export SOURCE_DATASET_DIR=$ROOT/data/benchmarks/$DATASET_ID
export GO_OBO=$SOURCE_DATASET_DIR/go.obo
```

## Sequence-similarity split

```bash
export EXPERIMENT_DATASET_ID=${DATASET_ID}_seqsim_40_50_70_95
export EXPERIMENT_DATASET_DIR=$ROOT/data/benchmarks/$EXPERIMENT_DATASET_ID

profuse create-split sequence_similarity \
  --dataset $SOURCE_DATASET_DIR \
  --thresholds $THRESHOLDS \
  --seed 42 \
  --output $EXPERIMENT_DATASET_DIR
```

## Train and evaluate a baseline

Use one of:

- `export BASELINE_CFG=mmseqs2`
- `export BASELINE_CFG=diamond`
- `export BASELINE_CFG=blast`
- `export BASELINE_CFG=default` together with
  `export BASELINE_TYPE=naive`

For the alignment baselines, keep:

```bash
export BASELINE_TYPE=$BASELINE_CFG
```

For the naive baseline:

```bash
export BASELINE_CFG=default
export BASELINE_TYPE=naive
```

Run training plus prediction export:

```bash
export RUN=${BASELINE_TYPE}_${EXPERIMENT_DATASET_ID}_${ASPECT,,}
export PRED_DIR=$ROOT/predictions/$EXPERIMENT_DATASET_ID/$RUN/test
export PRED_CSV=$PRED_DIR/predictions_${ASPECT}_${BASELINE_TYPE}.csv

python -m profuse.baseline \
  mode=train_eval \
  baseline=$BASELINE_CFG \
  baseline.baseline_type=$BASELINE_TYPE \
  dataset.source=$EXPERIMENT_DATASET_DIR \
  dataset.format=null \
  dataset.dataset_name=$EXPERIMENT_DATASET_ID \
  dataset.download_if_missing=false \
  dataset.go_obo_path=$GO_OBO \
  dataset.aspect=$ASPECT \
  exp_name=$RUN \
  output_dir=$PRED_DIR \
  baseline.work_dir=$ROOT/models/$EXPERIMENT_DATASET_ID/$ASPECT/$RUN \
  baseline.push_to_hub=true \
  baseline.hub_repo_id=$HF_ORG/$RUN \
  baseline.hub_private=true \
  baseline.hub_token=$HF_TOKEN
```

## Overall evaluation

```bash
export RESULTS_DIR=$ROOT/results/$EXPERIMENT_DATASET_ID/$RUN/$ASPECT

profuse benchmark run \
  $EXPERIMENT_DATASET_DIR \
  $PRED_CSV \
  --split test \
  --go-obo $GO_OBO \
  --save-dir $RESULTS_DIR/overall
```

## Sequence novelty subsets

```bash
export SUBSET=70
export IDS_TXT=$EXPERIMENT_DATASET_DIR/test_lt_${SUBSET}.txt
export PRED_SUBSET_CSV=$ROOT/tmp/${RUN}_${ASPECT,,}_lt_${SUBSET}.csv

awk -F, 'NR==FNR{keep[$1]=1; next} FNR==1 || ($1 in keep)' \
  $IDS_TXT \
  $PRED_CSV \
  > $PRED_SUBSET_CSV
```

```bash
profuse benchmark run \
  $EXPERIMENT_DATASET_DIR \
  $PRED_SUBSET_CSV \
  --split test \
  --go-obo $GO_OBO \
  --filter-by-predictions true \
  --save-dir $RESULTS_DIR/lt_${SUBSET}
```

## Information-content, depth, and frequency slices

```bash
profuse benchmark run \
  $EXPERIMENT_DATASET_DIR \
  $PRED_CSV \
  --split test \
  --go-obo $GO_OBO \
  --term-filters "$IC_FILTERS" \
  --save-dir $RESULTS_DIR/information_content
```

```bash
profuse benchmark run \
  $EXPERIMENT_DATASET_DIR \
  $PRED_CSV \
  --split test \
  --go-obo $GO_OBO \
  --term-filters "$DEPTH_FILTERS" \
  --save-dir $RESULTS_DIR/ontology_depth
```

```bash
profuse benchmark run \
  $EXPERIMENT_DATASET_DIR \
  $PRED_CSV \
  --split test \
  --go-obo $GO_OBO \
  --term-filters "$FREQ_FILTERS" \
  --save-dir $RESULTS_DIR/term_frequency
```

## Support-threshold dataset variants

Create the filtered dataset first:

```bash
export BASE_DATASET_ID=$DATASET_ID
export FILTERED_DATASET_ID=${BASE_DATASET_ID}_terms_gt_50

profuse create-dataset \
  --benchmark $BASE_DATASET_ID \
  --name $FILTERED_DATASET_ID \
  --support-threshold 50 \
  --output-dir $ROOT/data \
  --output-format hdf5
```

Then create the sequence-similarity split from the filtered dataset directory:

```bash
export SOURCE_DATASET_DIR=$ROOT/data/benchmarks/$FILTERED_DATASET_ID
export EXPERIMENT_DATASET_ID=${FILTERED_DATASET_ID}_seqsim_40_50_70_95
export EXPERIMENT_DATASET_DIR=$ROOT/data/benchmarks/$EXPERIMENT_DATASET_ID

profuse create-split sequence_similarity \
  --dataset $SOURCE_DATASET_DIR \
  --thresholds $THRESHOLDS \
  --seed 42 \
  --output $EXPERIMENT_DATASET_DIR
```

Run the same baseline command as above after updating:

```bash
export DATASET_ID=$FILTERED_DATASET_ID
export GO_OBO=$ROOT/data/benchmarks/$FILTERED_DATASET_ID/go.obo
```

Use the same pattern for `${BASE_DATASET_ID}_terms_gt_10` when running the
support-threshold-10 variant.

## Temporal robustness on `profuse-cafa5`

Use the default `profuse-cafa5` split for temporal evaluation. This section is
for the best sequence-model checkpoints plus the baseline lines.

```bash
export TEMPORAL_DATASET_ID=profuse-cafa5
export TEMPORAL_DATASET_DIR=$ROOT/data/benchmarks/$TEMPORAL_DATASET_ID
export TEMPORAL_GO_OBO=$ROOT/data/benchmarks/cafa5/Train/go-basic.obo
export TEMPORAL_RESULTS_DIR=$ROOT/results/temporal/$RUN/$ASPECT
```

If you need a baseline prediction file on the default temporal split, generate
it directly from `profuse-cafa5`:

```bash
export RUN=${BASELINE_TYPE}_${TEMPORAL_DATASET_ID}_${ASPECT,,}
export PRED_DIR=$ROOT/predictions/$TEMPORAL_DATASET_ID/$RUN/test
export PRED_CSV=$PRED_DIR/predictions_${ASPECT}_${BASELINE_TYPE}.csv

python -m profuse.baseline \
  mode=train_eval \
  baseline=$BASELINE_CFG \
  baseline.baseline_type=$BASELINE_TYPE \
  dataset.source=$TEMPORAL_DATASET_DIR \
  dataset.format=profuse-cafa5 \
  dataset.dataset_name=$TEMPORAL_DATASET_ID \
  dataset.download_if_missing=false \
  dataset.go_obo_path=$TEMPORAL_GO_OBO \
  dataset.aspect=$ASPECT \
  exp_name=$RUN \
  output_dir=$PRED_DIR \
  baseline.work_dir=$ROOT/models/$TEMPORAL_DATASET_ID/$ASPECT/$RUN \
  baseline.push_to_hub=true \
  baseline.hub_repo_id=$HF_ORG/$RUN \
  baseline.hub_private=true \
  baseline.hub_token=$HF_TOKEN
```

For sequence-model comparisons, set `PRED_CSV` to the prediction file produced
from the default `profuse-cafa5` split for that checkpoint before running the
evaluations below.

Overall temporal evaluation:

```bash
profuse benchmark run \
  $TEMPORAL_DATASET_DIR \
  $PRED_CSV \
  --split test \
  --go-obo $TEMPORAL_GO_OBO \
  --save-dir $TEMPORAL_RESULTS_DIR/overall
```

Novel-known subset:

```bash
export IDS_TXT=$TEMPORAL_DATASET_DIR/test_NK.txt
export PRED_SUBSET_CSV=$ROOT/tmp/${RUN}_${ASPECT,,}_nk.csv

awk -F, 'NR==FNR{keep[$1]=1; next} FNR==1 || ($1 in keep)' \
  $IDS_TXT \
  $PRED_CSV \
  > $PRED_SUBSET_CSV
```

```bash
profuse benchmark run \
  $TEMPORAL_DATASET_DIR \
  $PRED_SUBSET_CSV \
  --split test \
  --go-obo $TEMPORAL_GO_OBO \
  --filter-by-predictions true \
  --save-dir $TEMPORAL_RESULTS_DIR/novel_known
```

Limited-known subset:

```bash
export IDS_TXT=$TEMPORAL_DATASET_DIR/test_LK.txt
export PRED_SUBSET_CSV=$ROOT/tmp/${RUN}_${ASPECT,,}_lk.csv

awk -F, 'NR==FNR{keep[$1]=1; next} FNR==1 || ($1 in keep)' \
  $IDS_TXT \
  $PRED_CSV \
  > $PRED_SUBSET_CSV
```

```bash
profuse benchmark run \
  $TEMPORAL_DATASET_DIR \
  $PRED_SUBSET_CSV \
  --split test \
  --go-obo $TEMPORAL_GO_OBO \
  --filter-by-predictions true \
  --save-dir $TEMPORAL_RESULTS_DIR/limited_known
```

## GO semantic drift without retraining

Re-evaluate the same prediction file against different GO versions.

Older GO snapshot:

```bash
profuse benchmark run \
  $TEMPORAL_DATASET_DIR \
  $PRED_CSV \
  --split test \
  --go-obo-version 2020-06-01 \
  --save-dir $ROOT/results/semantic_drift/$RUN/$ASPECT/go_2020_06_01
```

Newer GO snapshot:

```bash
profuse benchmark run \
  $TEMPORAL_DATASET_DIR \
  $PRED_CSV \
  --split test \
  --go-obo-version 2024-11-03 \
  --save-dir $ROOT/results/semantic_drift/$RUN/$ASPECT/go_2024_11_03
```
