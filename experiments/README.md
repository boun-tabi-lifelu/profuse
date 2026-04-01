# ESM1b MLP BPO Experiments

This note documents direct repo commands for BPO runs with pooled ESM1b
embeddings plus an MLP head. It intentionally avoids
`experiments/scripts/run/*` and `experiments/scripts/lib/*`.

Protein-sequence-similarity subset evaluation is intentionally omitted here for
now. The evaluation scope below is:

- BPO only
- CAFA3 random split
- CAFA3 sequence-similarity split
- `profuse-cafa5` default split
- term-slice evaluation by GO depth, GO frequency, and IC

## Important note on model choice

In this checkout, `model=esm_mlp_preset` uses `ESM-2-8M`, not ESM1b. For an
ESM1b-plus-MLP workflow, use `model=esm_precomputed_preset` and point it at
pooled ESM1b protein embeddings.

The CLI supports `--preserve-test` for `random`, `sequence_similarity`, and
`structural_similarity` splits. For similarity-based preserve-test workflows,
ProFuSE keeps the benchmark `test` partition unchanged, re-splits only the
existing `train` partition into new `train/val` splits, and rebuilds the test
subset annotations against the generated train split.

## Shared setup

Run everything from the repo root:

```bash
export ROOT=$PWD
export TERM_FILTERS="depth:0-3;depth:3-6;depth:6-max;frequency:0-10;frequency:10-100;frequency:100-max;ic:0-5;ic:5-10;ic:10-max"
export CAFA3_OBO=$ROOT/data/benchmarks/cafa3/go.obo
export CAFA5_OBO=$ROOT/data/benchmarks/cafa5/Train/go-basic.obo
```

Assumptions:

- `data/benchmarks/cafa3` already exists.
- `data/benchmarks/profuse-cafa5` already exists. If it does not, build it
  with:

```bash
python -m profuse.data_pipeline pipeline=cafa5
```

Create pooled ESM1b embeddings once per benchmark:

```bash
python -m profuse.embed_protein \
  dataset=cafa3 \
  encoder=esm1b \
  pooling=mean \
  embedding.level=protein \
  embedding.output_dir=$ROOT/data/embeddings/cafa3-esm1b-all \
  embedding.model_name=ESM-1b \
  embedding.embedding_dim=1280 \
  embedding.write_shards=true \
  embedding.write_manifest=true \
  embedding.write_index=true \
  embedding.write_parquet=true
```

```bash
python -m profuse.embed_protein \
  dataset=profuse-cafa5 \
  encoder=esm1b \
  pooling=mean \
  +embed_protein=profuse_cafa5_esm1b
```

## CAFA3 random split

Create a random train/val split while preserving the existing CAFA3 test split:

```bash
profuse create-split random \
  --dataset cafa3 \
  --preserve-test \
  --output $ROOT/data/benchmarks/cafa3_random_tv
```

Train the BPO ESM1b-MLP model:

```bash
export RUN=esm1b_mlp_preset_cafa3_random_bpo
export SPLIT_DIR=$ROOT/data/benchmarks/cafa3_random_tv

python -m profuse.train \
  model=esm_precomputed_preset \
  dataset=cafa3 \
  dataset.source=$SPLIT_DIR \
  dataset.format=null \
  dataset.dataset_name=cafa3_random_tv \
  dataset.download_if_missing=false \
  dataset.aspect=BPO \
  model.aspect=BPO \
  model.featuriser.precomputed_cfg.manifest_path=$ROOT/data/embeddings/cafa3-esm1b-all/manifest.json \
  model.featuriser.precomputed_cfg.cache_dir=$ROOT/data/embeddings/cafa3-esm1b-all \
  model.featuriser.precomputed_cfg.local_dir=$ROOT/data/embeddings/cafa3-esm1b-all \
  trainer.max_epochs=50 \
  exp_name=$RUN \
  test=false
```

Run validation and test inference:

```bash
python -m profuse.inference \
  inference.model_dir=$ROOT/models/cafa3_random_tv/BPO/$RUN \
  inference.model_filename=checkpoints/best_model.ckpt \
  inference.source=dataset \
  inference.split=val \
  inference.output_csv=$ROOT/predictions/cafa3_random_tv/$RUN/val/predictions_BPO_${RUN}.csv
```

```bash
python -m profuse.inference \
  inference.model_dir=$ROOT/models/cafa3_random_tv/BPO/$RUN \
  inference.model_filename=checkpoints/best_model.ckpt \
  inference.source=dataset \
  inference.split=test \
  inference.output_csv=$ROOT/predictions/cafa3_random_tv/$RUN/test/predictions_BPO_${RUN}.csv
```

Benchmark the validation and test predictions with BPO term slices:

```bash
profuse benchmark run \
  $SPLIT_DIR \
  $ROOT/predictions/cafa3_random_tv/$RUN/val/predictions_BPO_${RUN}.csv \
  --split val \
  --go-obo $CAFA3_OBO \
  --term-filters "$TERM_FILTERS" \
  --save-dir $ROOT/results/cafa3_random_tv/$RUN/val
```

```bash
profuse benchmark run \
  $SPLIT_DIR \
  $ROOT/predictions/cafa3_random_tv/$RUN/test/predictions_BPO_${RUN}.csv \
  --split test \
  --go-obo $CAFA3_OBO \
  --term-filters "$TERM_FILTERS" \
  --save-dir $ROOT/results/cafa3_random_tv/$RUN/test
```

## CAFA3 sequence-similarity split

Create a sequence-similarity train/val split while preserving the existing
CAFA3 test split:

```bash
profuse create-split sequence_similarity \
  --dataset cafa3 \
  --preserve-test \
  --thresholds 0.4 \
  --output $ROOT/data/benchmarks/cafa3_seqsim_s40
```

Train the BPO ESM1b-MLP model:

```bash
export RUN=esm1b_mlp_preset_cafa3_seqsim_bpo
export SPLIT_DIR=$ROOT/data/benchmarks/cafa3_seqsim_s40

python -m profuse.train \
  model=esm_precomputed_preset \
  dataset=cafa3 \
  dataset.source=$SPLIT_DIR \
  dataset.format=null \
  dataset.dataset_name=cafa3_seqsim_s40 \
  dataset.download_if_missing=false \
  dataset.aspect=BPO \
  model.aspect=BPO \
  model.featuriser.precomputed_cfg.manifest_path=$ROOT/data/embeddings/cafa3-esm1b-all/manifest.json \
  model.featuriser.precomputed_cfg.cache_dir=$ROOT/data/embeddings/cafa3-esm1b-all \
  model.featuriser.precomputed_cfg.local_dir=$ROOT/data/embeddings/cafa3-esm1b-all \
  trainer.max_epochs=50 \
  exp_name=$RUN \
  test=false
```

Run validation and test inference:

```bash
python -m profuse.inference \
  inference.model_dir=$ROOT/models/cafa3_seqsim_s40/BPO/$RUN \
  inference.model_filename=checkpoints/best_model.ckpt \
  inference.source=dataset \
  inference.split=val \
  inference.output_csv=$ROOT/predictions/cafa3_seqsim_s40/$RUN/val/predictions_BPO_${RUN}.csv
```

```bash
python -m profuse.inference \
  inference.model_dir=$ROOT/models/cafa3_seqsim_s40/BPO/$RUN \
  inference.model_filename=checkpoints/best_model.ckpt \
  inference.source=dataset \
  inference.split=test \
  inference.output_csv=$ROOT/predictions/cafa3_seqsim_s40/$RUN/test/predictions_BPO_${RUN}.csv
```

Benchmark the validation and test predictions with BPO term slices:

```bash
profuse benchmark run \
  $SPLIT_DIR \
  $ROOT/predictions/cafa3_seqsim_s40/$RUN/val/predictions_BPO_${RUN}.csv \
  --split val \
  --go-obo $CAFA3_OBO \
  --term-filters "$TERM_FILTERS" \
  --save-dir $ROOT/results/cafa3_seqsim_s40/$RUN/val
```

```bash
profuse benchmark run \
  $SPLIT_DIR \
  $ROOT/predictions/cafa3_seqsim_s40/$RUN/test/predictions_BPO_${RUN}.csv \
  --split test \
  --go-obo $CAFA3_OBO \
  --term-filters "$TERM_FILTERS" \
  --save-dir $ROOT/results/cafa3_seqsim_s40/$RUN/test
```

## `profuse-cafa5` default split

Train the BPO ESM1b-MLP model on the default `profuse-cafa5` split:

```bash
export RUN=esm1b_mlp_preset_profuse_cafa5_bpo
export SPLIT_DIR=$ROOT/data/benchmarks/profuse-cafa5

python -m profuse.train \
  model=esm_precomputed_preset \
  dataset=profuse-cafa5 \
  dataset.aspect=BPO \
  model.aspect=BPO \
  trainer.max_epochs=50 \
  exp_name=$RUN \
  test=false
```

Run validation and test inference:

```bash
python -m profuse.inference \
  inference.model_dir=$ROOT/models/profuse-cafa5/BPO/$RUN \
  inference.model_filename=checkpoints/best_model.ckpt \
  inference.source=dataset \
  inference.split=val \
  inference.output_csv=$ROOT/predictions/profuse-cafa5/$RUN/val/predictions_BPO_${RUN}.csv
```

```bash
python -m profuse.inference \
  inference.model_dir=$ROOT/models/profuse-cafa5/BPO/$RUN \
  inference.model_filename=checkpoints/best_model.ckpt \
  inference.source=dataset \
  inference.split=test \
  inference.output_csv=$ROOT/predictions/profuse-cafa5/$RUN/test/predictions_BPO_${RUN}.csv
```

Benchmark the validation and test predictions with BPO term slices:

```bash
profuse benchmark run \
  $SPLIT_DIR \
  $ROOT/predictions/profuse-cafa5/$RUN/val/predictions_BPO_${RUN}.csv \
  --split val \
  --go-obo $CAFA5_OBO \
  --term-filters "$TERM_FILTERS" \
  --save-dir $ROOT/results/profuse-cafa5/$RUN/val
```

```bash
profuse benchmark run \
  $SPLIT_DIR \
  $ROOT/predictions/profuse-cafa5/$RUN/test/predictions_BPO_${RUN}.csv \
  --split test \
  --go-obo $CAFA5_OBO \
  --term-filters "$TERM_FILTERS" \
  --save-dir $ROOT/results/profuse-cafa5/$RUN/test
```

## Output layout

These commands write to:

- `models/<dataset_name>/BPO/<run_name>/`
- `predictions/<dataset_name>/<run_name>/{val,test}/`
- `results/<dataset_name>/<run_name>/{val,test}/`

The term-sliced metrics are saved under each benchmark result directory in
`term_filtered/`, alongside the standard `all/` and `best/` outputs.
