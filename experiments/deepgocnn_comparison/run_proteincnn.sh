#!/usr/bin/env bash
# Train profuse "ProteinCNN" (model=deepgoplus) with the rebuttal recipe and predict all
# 3,328 CAFA3 test proteins.
#
# Usage: run_proteincnn.sh <dataset_dir> <dataset_name> <ASPECT> <exp_name> [seed]
# Recipe (checkpoint hyper_parameters of lifelu/deepgoplus-cafa3-*-s50-02032026):
#   model=deepgoplus, batch 128, 20 epochs, AdamW lr 1e-3, BCE, per-aspect 90/10 val split.
set -euo pipefail

ROOT=/cta/users/guludogan/profuse
PY=$HOME/miniconda3/envs/profuse/bin/python
DATASET_DIR=$1
DATASET_NAME=$2
ASPECT=$3
EXP=$4
SEED=${5:-0}
OUT=$ROOT/outputs/deepgocnn_comparison

cd "$ROOT"
"$PY" profuse/train.py \
  model=deepgoplus \
  dataset=cafa3 \
  dataset.source="$DATASET_DIR" \
  dataset.format=split_proteins \
  dataset.dataset_name="$DATASET_NAME" \
  dataset.download_if_missing=false \
  dataset.go_obo_path=go.obo \
  dataset.aspect="$ASPECT" \
  dataset.num_classes=null \
  trainer.max_epochs=20 \
  dataset.batch_size=128 \
  exp_name="$EXP" \
  output_dir="$OUT/proteincnn_test_preds/$EXP" \
  logger.offline=True \
  seed="$SEED"

RUN_DIR=$ROOT/models/$DATASET_NAME/$ASPECT/$EXP
"$PY" experiments/deepgocnn_comparison/proteincnn_infer_fasta.py \
  --run-dir "$RUN_DIR" \
  --model-filename checkpoints/best_model.ckpt \
  --label-map "$RUN_DIR/go_terms_to_ids.json" \
  --fasta "$ROOT/data/benchmarks/profuse-cafa3-l-min50/test_sequences.fasta" \
  --out-csv "$OUT/proteincnn_full_preds/$EXP/predictions_$ASPECT.csv"
