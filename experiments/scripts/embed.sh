#!/bin/bash
# embed_dataset.sh
# bash experiments/scripts/embed.sh cafa3 data/embeddings/cafa3-esm1b-all
# Run ProfuSE embedding generation (Hydra) for a chosen dataset (profuse-cafa3 / profuse-cafa5)
# and a chosen output directory.
#
# Assumes you have: conf/embed_protein.yaml with defaults including dataset: profuse-cafa5.
#
# Usage:
#   ./embed.sh profuse-cafa5 data/embeddings/profuse-cafa5-esm1b-all
#   ./embed.sh cafa3 data/embeddings/cafa3-esm1b-all
#
# Optional env:
#   PROFUSE_DIR=<repository root>      # default: the repository that holds this script
#   PYTHON_BIN=python
#   DEVICE=cuda|cpu
#   BATCH_SIZE=32
#   NUM_WORKERS=32
#   SHARD_SIZE=4096
#   INCLUDE_SPLITS="train,val,test"   # comma-separated
#   LEVEL=protein|residue
#   ENCODER=esm1b                     # overrides encoder group
#   POOLING=mean                      # overrides pooling group
#   DRY_RUN=1                         # print command only

set -euo pipefail

PROFUSE_DIR="${PROFUSE_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda}"
BATCH_SIZE="${BATCH_SIZE:-64}"
NUM_WORKERS="${NUM_WORKERS:-32}"
SHARD_SIZE="${SHARD_SIZE:-4096}"
LEVEL="${LEVEL:-protein}"
ENCODER="${ENCODER:-esm1b}"
POOLING="${POOLING:-mean}"
DRY_RUN="${DRY_RUN:-0}"

DATASET_NAME="${1:-}"
OUTPUT_DIR="${2:-}"

if [[ -z "$DATASET_NAME" || -z "$OUTPUT_DIR" ]]; then
  echo "Usage: $0 <dataset-name> <output-dir>"
  echo "  dataset-name: a dataset config, e.g. cafa3 | profuse-cafa5"
  echo "  output-dir  : e.g., data/embeddings/profuse-cafa5-esm1b-all"
  exit 1
fi

# splits list: "train,val,test" -> '["train","val","test"]'
INCLUDE_SPLITS="${INCLUDE_SPLITS:-train,val,test}"
IFS=',' read -r -a SPL_ARR <<< "$INCLUDE_SPLITS"
SPL_JSON="["
for i in "${!SPL_ARR[@]}"; do
  s="${SPL_ARR[$i]}"
  if [[ $i -gt 0 ]]; then SPL_JSON+=", "; fi
  SPL_JSON+="\"$s\""
done
SPL_JSON+="]"

cd "$PROFUSE_DIR"

CMD=(
  "$PYTHON_BIN" profuse/embed_protein.py
  dataset="$DATASET_NAME"
  +dataset.dataset_name="$DATASET_NAME"
  encoder="$ENCODER"
  pooling="$POOLING"
  device="$DEVICE"
  "dataset.batch_size=$BATCH_SIZE"
  "dataset.num_workers=$NUM_WORKERS"
  "dataset.pin_memory=true"
  "dataset.shuffle_train=false"
  "dataset.device=$DEVICE"
  "embedding.level=$LEVEL"
  "embedding.output_dir=$OUTPUT_DIR"
  "embedding.shard_size=$SHARD_SIZE"
  "embedding.include_splits=$SPL_JSON"
  "embedding.write_shards=true"
  "embedding.write_parquet=true"
)

echo "[embed_dataset.sh] PROFUSE_DIR    = $PROFUSE_DIR"
echo "[embed_dataset.sh] dataset        = $DATASET_NAME"
echo "[embed_dataset.sh] encoder/pool   = $ENCODER / $POOLING"
echo "[embed_dataset.sh] device         = $DEVICE"
echo "[embed_dataset.sh] batch/workers  = $BATCH_SIZE / $NUM_WORKERS"
echo "[embed_dataset.sh] shard_size     = $SHARD_SIZE"
echo "[embed_dataset.sh] level          = $LEVEL"
echo "[embed_dataset.sh] splits         = $INCLUDE_SPLITS"
echo "[embed_dataset.sh] output_dir     = $OUTPUT_DIR"
echo

if [[ "$DRY_RUN" == "1" ]]; then
  printf "DRY_RUN:"
  printf " %q" "${CMD[@]}"
  echo
  exit 0
fi

"${CMD[@]}"
