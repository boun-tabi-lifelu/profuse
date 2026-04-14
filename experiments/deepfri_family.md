# DeepFRI Family Experiments

This guide covers:

- `deepfri`
- `deepfri_esm`

It is the command reference for:

- structural novelty experiments
- structural threshold subsets at `< 0.95`, `< 0.7`, `< 0.5`, and `< 0.4`
- Foldseek comparison runs

Use the shared conventions in [experiments_overview.md](experiments_overview.md)
first.

## Shared setup

```bash
export ROOT=$PWD
export ASPECT=MFO
export THRESHOLDS=0.4,0.5,0.7,0.95

export HF_ORG=boun-tabi-lifelu
export HF_TOKEN=...

export DATASET_CFG=pdb
export DATASET_ID=pdbch
export SOURCE_DATASET_DIR=$ROOT/data/benchmarks/PDBch
export STRUCTURES_DIR=$SOURCE_DATASET_DIR/pdb
export GO_OBO=$SOURCE_DATASET_DIR/go-basic.obo
```

If your local `PDBch` download stores the ontology somewhere else, point
`GO_OBO` at that file before training or evaluation.

## Structural-similarity split

```bash
export EXPERIMENT_DATASET_ID=${DATASET_ID}_structsim_40_50_70_95
export EXPERIMENT_DATASET_DIR=$ROOT/data/benchmarks/$EXPERIMENT_DATASET_ID

profuse create-split structural_similarity \
  --dataset $SOURCE_DATASET_DIR \
  --structures-dir $STRUCTURES_DIR \
  --thresholds $THRESHOLDS \
  --seed 42 \
  --output $EXPERIMENT_DATASET_DIR
```

## Residue-level ESM1b embeddings for `deepfri_esm`

Keep the exported shards for storage/distribution and let training build a local
memmap cache in `$RES_EMBED_DIR/cache`.

```bash
export RES_EMBED_DIR=$ROOT/data/embeddings/pdbch-esm1b-residue-all

python -m profuse.embed_protein \
  dataset.dataset_name=pdbch \
  dataset.format=pdb \
  dataset.source=$SOURCE_DATASET_DIR \
  dataset.dataset_type=structure \
  dataset.structure_raw_dir=$SOURCE_DATASET_DIR/pdb \
  dataset.structure_processed_dir=$SOURCE_DATASET_DIR/pdb/processed \
  dataset.structure_build_if_missing=true \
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

## Train `deepfri`

```bash
export RUN=deepfri_${EXPERIMENT_DATASET_ID}_${ASPECT,,}

CUDA_VISIBLE_DEVICES=0 python -m profuse.train \
  model=deepfri \
  dataset=$DATASET_CFG \
  dataset.source=$EXPERIMENT_DATASET_DIR \
  dataset.format=null \
  dataset.dataset_name=$EXPERIMENT_DATASET_ID \
  dataset.download_if_missing=false \
  dataset.go_obo_path=$GO_OBO \
  dataset.aspect=$ASPECT \
  dataset.num_classes=null \
  model.aspect=$ASPECT \
  trainer.max_epochs=100 \
  exp_name=$RUN \
  save_model.enabled=true \
  save_model.save_local=true \
  save_model.push_to_hub=true \
  save_model.repo_id=$HF_ORG/$RUN \
  save_model.private=true \
  save_model.token=$HF_TOKEN \
  test=false
```

## Train `deepfri_esm`

```bash
export RUN=deepfri_esm_${EXPERIMENT_DATASET_ID}_${ASPECT,,}

CUDA_VISIBLE_DEVICES=0 python -m profuse.train \
  model=deepfri_esm \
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
  trainer.max_epochs=100 \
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

## Structural novelty subsets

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

## Foldseek comparison line

If you already have a Foldseek prediction file for the same split, evaluate it
with the same protocol:

```bash
export FOLDSEEK_PRED_CSV=/absolute/path/to/foldseek_predictions.csv
export FOLDSEEK_RESULTS_DIR=$ROOT/results/$EXPERIMENT_DATASET_ID/foldseek/$ASPECT

profuse benchmark run \
  $EXPERIMENT_DATASET_DIR \
  $FOLDSEEK_PRED_CSV \
  --split test \
  --go-obo $GO_OBO \
  --save-dir $FOLDSEEK_RESULTS_DIR/overall
```

Apply the same threshold-subset filtering flow to the Foldseek predictions so
its structural degradation curve is directly comparable to `deepfri` and
`deepfri_esm`.
