# DeepGOPlus Family Experiments

This guide covers:

- `deepgoplus`
- `deepgoplus_w_esm1b`

It is the command reference for:

- sequence novelty experiments
- information-content slices
- ontology-depth slices
- term-frequency slices
- support-threshold dataset variants

Use the shared conventions in [experiments_overview.md](experiments_overview.md)
first.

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

Choose one source dataset at a time.

CAFA3:

```bash
export DATASET_CFG=cafa3
export DATASET_ID=cafa3
export SOURCE_DATASET_DIR=$ROOT/data/benchmarks/$DATASET_ID
export GO_OBO=$SOURCE_DATASET_DIR/go.obo
```

ProFuSE-CAFA5:

```bash
export DATASET_CFG=profuse-cafa5
export DATASET_ID=profuse-cafa5
export SOURCE_DATASET_DIR=$ROOT/data/benchmarks/$DATASET_ID
export GO_OBO=$ROOT/data/benchmarks/cafa5/Train/go-basic.obo
```

BLAST-kNN:

```bash
export DATASET_CFG=blast_knn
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

## Residue-level ESM1b embeddings for `deepgoplus_w_esm1b`

Create residue embeddings once per source dataset.

Keep the exported shards for storage/distribution and let training build a local
memmap cache in `$RES_EMBED_DIR/cache`.

For sequence datasets:

```bash
export RES_EMBED_DIR=$ROOT/data/embeddings/${DATASET_ID}-esm1b-residue-all

python -m profuse.embed_protein \
  dataset=$DATASET_CFG \
  encoder=esm1b \
  pooling=none \
  embedding.level=residue \
  embedding.output_dir=$RES_EMBED_DIR \
  embedding.model_name=ESM-1b \
  embedding.embedding_dim=1280 \
  embedding.write_shards=true \
  embedding.write_manifest=true \
  embedding.write_index=true \
  embedding.write_parquet=false
```

## Train `deepgoplus`

```bash
export RUN=deepgoplus_${EXPERIMENT_DATASET_ID}_${ASPECT,,}

CUDA_VISIBLE_DEVICES=0 python -m profuse.train \
  model=deepgoplus \
  dataset=$DATASET_CFG \
  dataset.source=$EXPERIMENT_DATASET_DIR \
  dataset.format=null \
  dataset.dataset_name=$EXPERIMENT_DATASET_ID \
  dataset.download_if_missing=false \
  dataset.go_obo_path=$GO_OBO \
  dataset.aspect=$ASPECT \
  dataset.num_classes=null \
  model.aspect=$ASPECT \
  trainer.max_epochs=50 \
  exp_name=$RUN \
  save_model.enabled=true \
  save_model.save_local=true \
  save_model.push_to_hub=true \
  save_model.repo_id=$HF_ORG/$RUN \
  save_model.private=true \
  save_model.token=$HF_TOKEN \
  test=false
```

## Train `deepgoplus_w_esm1b`

```bash
export RUN=deepgoplus_w_esm1b_${EXPERIMENT_DATASET_ID}_${ASPECT,,}

CUDA_VISIBLE_DEVICES=0 python -m profuse.train \
  model=deepgoplus_w_esm1b \
  dataset=$DATASET_CFG \
  dataset.source=$EXPERIMENT_DATASET_DIR \
  dataset.format=null \
  dataset.dataset_name=$EXPERIMENT_DATASET_ID \
  dataset.download_if_missing=false \
  dataset.go_obo_path=$GO_OBO \
  dataset.aspect=$ASPECT \
  dataset.num_classes=null \
  model.aspect=$ASPECT \
  model.featuriser.cfg.precomputed_cfg.manifest_path=$RES_EMBED_DIR/manifest.json \
  model.featuriser.cfg.precomputed_cfg.cache_dir=$RES_EMBED_DIR/cache \
  trainer.max_epochs=50 \
  exp_name=$RUN \
  save_model.enabled=true \
  save_model.save_local=true \
  save_model.push_to_hub=true \
  save_model.repo_id=$HF_ORG/$RUN \
  save_model.private=true \
  save_model.token=$HF_TOKEN \
  test=false
```

Notes:
- residue training now defaults to `dataset.loader_profile=low_ram` through `auto`
- `backend=memmap` is the recommended residue runtime backend
- use `dataset.loader_profile=standard` only when RAM is plentiful and you want
  more loader concurrency

## Inference

```bash
export SPLIT=test
export PRED_DIR=$ROOT/predictions/$EXPERIMENT_DATASET_ID/$RUN/$SPLIT
export PRED_CSV=$PRED_DIR/predictions_${ASPECT}_${RUN}.csv

python -m profuse.inference \
  inference.model_dir=$ROOT/models/$EXPERIMENT_DATASET_ID/$ASPECT/$RUN \
  inference.model_filename=checkpoints/best_model.ckpt \
  inference.source=dataset \
  inference.split=$SPLIT \
  inference.output_csv=$PRED_CSV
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

Evaluate the test subsets at `< 0.95`, `< 0.7`, `< 0.5`, and `< 0.4`.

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

Train, infer, and evaluate exactly as above, but with:

```bash
export DATASET_ID=$FILTERED_DATASET_ID
export GO_OBO=$ROOT/data/benchmarks/$FILTERED_DATASET_ID/go.obo
```
