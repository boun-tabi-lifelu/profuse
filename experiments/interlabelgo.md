# InterLabelGO Experiments

This guide covers the `InterLabelGO` family in this repo through
`model=interlabelgo_preset`, aligned to the InterLabelGO+ paper and the
authors' released training code:

- paper: https://academic.oup.com/bioinformatics/article/40/11/btae655/7876260
- code: https://github.com/QuanEvans/InterLabelGO

Use the shared conventions in [experiments_overview.md](experiments_overview.md)
first.

## Default model preset

`model=interlabelgo_preset` now maps to the paper-style architecture:

- encoder: `ESM-2-3B`
- layers: `[34, 35, 36]`
- pooling: mean per selected layer
- per-layer branch MLP: `[2048]`, `gelu`, dropout `0.3`
- post-concat projection: `2048`
- output head: linear classifier to `${dataset.num_classes}`
- residual block: enabled automatically for `BPO`, disabled for `MFO` and `CCO`

That residual rule matches the authors' released `add_res_dict`.

Reusable configs:

- [interlabelgo_preset.yaml](configs/model/interlabelgo_preset.yaml)
- [interlabelgo_paper.yaml](configs/fusion/interlabelgo_paper.yaml)
- [interlabelgo_linear.yaml](configs/prediction_head/interlabelgo_linear.yaml)

## Objective variants

Available objective presets:

- `objective=interlabelgo`
  Backward-compatible alias for the paper composite loss.
- `objective=interlabelgo_paper`
  `ZLPR * protein-centric soft-F1 * GO-centric soft-F1`
- `objective=interlabelgo_zlpr`
  ZLPR only
- `objective=interlabelgo_zlpr_ptf1`
  `ZLPR * protein-centric soft-F1`
- `objective=interlabelgo_zlpr_gof1`
  `ZLPR * GO-centric soft-F1`
- `objective=interlabelgo_bce`
  BCE only through the InterLabelGO composite wrapper
- `objective=interlabelgo_bce_ptf1_gof1`
  `BCE * protein-centric soft-F1 * GO-centric soft-F1`

The repo loss now supports loading paper-style IA weights directly from an
`IA.txt` file when you also provide the runtime label map.

Important:

- set `objective.ia_file` explicitly if you want the weighted F1 regularizers
- for split variants, point `objective.ia_file` to the source benchmark's
  `IA.txt`, not the train/val split directory unless you know it contains a
  copied IA file

## Training example

```bash
export ROOT=$PWD
export ASPECT=MFO
export DATASET_ID=cafa3_terms_gt_50
export DATASET_DIR=$ROOT/data/benchmarks/$DATASET_ID
export RUN=interlabelgo_${DATASET_ID}_${ASPECT,,}

CUDA_VISIBLE_DEVICES=0 python -m profuse.train \
  model=interlabelgo_preset \
  objective=interlabelgo_paper \
  objective.ia_file=$DATASET_DIR/IA.txt \
  dataset=cafa3 \
  dataset.source=$DATASET_DIR \
  dataset.format=null \
  dataset.dataset_name=$DATASET_ID \
  dataset.download_if_missing=false \
  dataset.go_obo_path=$DATASET_DIR/go.obo \
  dataset.aspect=$ASPECT \
  exp_name=$RUN \
  test=false
```

Useful overrides:

- force residual on: `model.cfg.add_residual=true`
- force residual off: `model.cfg.add_residual=false`
- use the ZLPR-only ablation: `objective=interlabelgo_zlpr`
- use the BCE-only ablation: `objective=interlabelgo_bce`

## Inference

```bash
python -m profuse.inference \
  inference.model_dir=$ROOT/models/$DATASET_ID/$ASPECT/$RUN \
  inference.model_filename=checkpoints/best_model.ckpt \
  inference.source=dataset \
  inference.split=test \
  inference.output_csv=$ROOT/predictions/$DATASET_ID/$RUN/test/predictions_${ASPECT}_${RUN}.csv
```

## Evaluation

```bash
profuse benchmark run \
  $DATASET_DIR \
  $ROOT/predictions/$DATASET_ID/$RUN/test/predictions_${ASPECT}_${RUN}.csv \
  --split test \
  --go-obo $DATASET_DIR/go.obo \
  --save-dir $ROOT/results/$DATASET_ID/$RUN/test/${ASPECT,,}
```

## Notes

- This family is much heavier than `esm_precomputed_preset` because it runs the
  ESM encoder online instead of consuming precomputed pooled embeddings.
- The architecture here is paper-aligned at the branch/fusion/head level, but
  if you omit `objective.ia_file`, the F1 regularizers become unweighted rather
  than IA-weighted.
