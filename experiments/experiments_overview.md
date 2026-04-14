# Shared Experiment Guide

This note collects the shared setup used by the experiment-family guides in
this directory. It assumes you are on the split-enabled branch where:

- `sequence_similarity` creates `train` / `val` / `test`
- `structural_similarity` creates `train` / `val` / `test`
- threshold-based test subset membership is written for reporting at
  `< 0.95`, `< 0.7`, `< 0.5`, and `< 0.4`

Related guides:

- [README.md](README.md): experiment-guide index for this directory
- [esm1b_mlp.md](esm1b_mlp.md): pooled ESM1b plus MLP runs
- [deepgoplus_family.md](deepgoplus_family.md): sequence models based on
  `deepgoplus`
- [po2go_precomputed.md](po2go_precomputed.md): `po2go_precomputed`
- [deepfri_family.md](deepfri_family.md): structure-based models
- [baselines_temporal_semantic_drift.md](baselines_temporal_semantic_drift.md):
  alignment baselines, temporal robustness, and GO semantic drift
- [foldseek_pdbch.md](foldseek_pdbch.md): Foldseek train/eval and inference on
  `pdbch`

## Shared scope

Run each experiment family across:

- ontologies: `MFO`, `BPO`, `CCO`
- datasets:
  - sequence-focused families: `cafa3`, `profuse-cafa5`, `blast_knn`
  - structure-focused family: `pdbch`
- metrics:
  - `Fmax`, `Smin`, `AUPR`, `F_micro`
  - weighted variants
  - `go_coherence`
  - `hierarchy_violation`
  - `tp`, `fp`, `fn`

Expected outputs per run:

- prediction CSV
- metric summaries
- threshold-subset results for sequence or structure novelty
- term-bin results for information content, ontology depth, and term frequency
- `metrics_terms_best.csv`

## Shared setup

Run everything from the repo root.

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

Install the project and the training extras once:

```bash
pip install -e .
pip install -e ".[training,hf]"
```

## Dataset preparation

Download the registered benchmarks you need:

```bash
profuse download-dataset --benchmark cafa3
profuse download-dataset --benchmark cafa5
profuse download-dataset --benchmark blast_knn
profuse download-dataset --benchmark pdbch
```

Create the processed temporal dataset:

```bash
python -m profuse.data_pipeline pipeline=cafa5
```

Optional:

```bash
python -m profuse.data_pipeline pipeline=cafa6
```

## Support-threshold dataset variants

Create the filtered dataset variants before running the support-threshold
experiments. Replace `DATASET_ID` with `cafa3`, `profuse-cafa5`, or
`blast_knn`.

```bash
export DATASET_ID=cafa3

profuse create-dataset \
  --benchmark $DATASET_ID \
  --name ${DATASET_ID}_terms_gt_10 \
  --support-threshold 10 \
  --output-dir $ROOT/data \
  --output-format hdf5
```

```bash
profuse create-dataset \
  --benchmark $DATASET_ID \
  --name ${DATASET_ID}_terms_gt_50 \
  --support-threshold 50 \
  --output-dir $ROOT/data \
  --output-format hdf5
```

These filtered dataset directories keep only GO terms whose support is at
least the requested threshold. 

## Sequence-similarity splits

Create the split dataset once per source dataset. Use the source benchmark
directory, not the filtered split directory, as the `--dataset` input.

```bash
export DATASET_ID=cafa3
export SOURCE_DATASET_DIR=$ROOT/data/benchmarks/$DATASET_ID
export EXPERIMENT_DATASET_ID=${DATASET_ID}_seqsim_40_50_70_95
export EXPERIMENT_DATASET_DIR=$ROOT/data/benchmarks/$EXPERIMENT_DATASET_ID

profuse create-split sequence_similarity \
  --dataset $SOURCE_DATASET_DIR \
  --thresholds $THRESHOLDS \
  --seed 42 \
  --output $EXPERIMENT_DATASET_DIR
```

To create a split from a filtered dataset, point `--dataset` at the filtered
dataset directory:

```bash
export DATASET_ID=cafa3_terms_gt_50
export SOURCE_DATASET_DIR=$ROOT/data/benchmarks/$DATASET_ID
export EXPERIMENT_DATASET_ID=${DATASET_ID}_seqsim_40_50_70_95
export EXPERIMENT_DATASET_DIR=$ROOT/data/benchmarks/$EXPERIMENT_DATASET_ID

profuse create-split sequence_similarity \
  --dataset $SOURCE_DATASET_DIR \
  --thresholds $THRESHOLDS \
  --seed 42 \
  --output $EXPERIMENT_DATASET_DIR
```

## Structural-similarity splits

```bash
export DATASET_ID=pdbch
export SOURCE_DATASET_DIR=$ROOT/data/benchmarks/PDBch
export STRUCTURES_DIR=$SOURCE_DATASET_DIR/pdb
export EXPERIMENT_DATASET_ID=${DATASET_ID}_structsim_40_50_70_95
export EXPERIMENT_DATASET_DIR=$ROOT/data/benchmarks/$EXPERIMENT_DATASET_ID

profuse create-split structural_similarity \
  --dataset $SOURCE_DATASET_DIR \
  --structures-dir $STRUCTURES_DIR \
  --thresholds $THRESHOLDS \
  --seed 42 \
  --output $EXPERIMENT_DATASET_DIR
```

## Threshold-subset evaluation

Sequence and structural split outputs write subset membership files such as:

- `test_lt_95.txt`
- `test_lt_70.txt`
- `test_lt_50.txt`
- `test_lt_40.txt`

Filter predictions to one subset and evaluate only those proteins:

```bash
export SUBSET=70
export IDS_TXT=$EXPERIMENT_DATASET_DIR/test_lt_${SUBSET}.txt
export PRED_SUBSET_CSV=$ROOT/tmp/predictions_${ASPECT}_lt_${SUBSET}.csv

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

The split directory also writes `test.csv`, which contains the per-protein
subset membership columns used for reporting.

## Term-bin evaluation

Information content:

```bash
profuse benchmark run \
  $EXPERIMENT_DATASET_DIR \
  $PRED_CSV \
  --split test \
  --go-obo $GO_OBO \
  --term-filters "$IC_FILTERS" \
  --save-dir $RESULTS_DIR/information_content
```

Ontology depth:

```bash
profuse benchmark run \
  $EXPERIMENT_DATASET_DIR \
  $PRED_CSV \
  --split test \
  --go-obo $GO_OBO \
  --term-filters "$DEPTH_FILTERS" \
  --save-dir $RESULTS_DIR/ontology_depth
```

Term frequency:

```bash
profuse benchmark run \
  $EXPERIMENT_DATASET_DIR \
  $PRED_CSV \
  --split test \
  --go-obo $GO_OBO \
  --term-filters "$FREQ_FILTERS" \
  --save-dir $RESULTS_DIR/term_frequency
```

## Ownership and outputs

- `deepgoplus` and `deepgoplus_w_esm1b`: sequence novelty, label-distribution,
  and support-threshold work
- `po2go_precomputed`: sequence novelty, label-distribution, and
  support-threshold work
- `deepfri` and `deepfri_esm`: structural novelty work
- `mmseqs2`, `diamond`, `blast`, `naive`: baseline lines, temporal
  robustness, GO semantic drift, and final figure/table assembly

## QA checklist

- use one frozen split-enabled branch for every run
- keep ontology, GO OBO version, and label space consistent within each run
- save the exact config, commit hash, seed, checkpoint path, and prediction CSV
- verify the subset files used for thresholded reporting match the split output
- verify temporal and GO-version reevaluations reuse the same predictions
