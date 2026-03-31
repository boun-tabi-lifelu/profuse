#!/usr/bin/env bash

# Run checkpoint-based inference across MFO/BPO/CCO for val or test splits.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../lib/common.sh
source "${SCRIPT_DIR}/../lib/common.sh"
# shellcheck source=../lib/splits.sh
source "${SCRIPT_DIR}/../lib/splits.sh"

PYTHON_BIN="$(resolve_python_cmd)"

DATASET=""
MODEL_DATASET_ID=""
OUTPUT_ID=""
RUN_TAG=""
EXP_PREFIX=""

SPLIT="test"
MODEL_FILENAME="best_model.ckpt"
MODELS_ROOT="models"
CHECKPOINT_SUBDIR="checkpoints"
OUTPUT_ROOT="predictions"
MAP_LOCATION="auto"
DEVICE="auto"
BATCH_SIZE=128
NUM_WORKERS=4
PREDICTION_THRESHOLD="0.0"
DRY_RUN=0

INFERENCE_OVERRIDES=()
INFERENCE_OVERRIDES_MFO=()
INFERENCE_OVERRIDES_BPO=()
INFERENCE_OVERRIDES_CCO=()

usage() {
  cat <<USAGE
Usage:
  $(basename "$0") \
    --dataset <dataset_id> \
    --run-tag <run_id> \
    --exp-prefix <prefix>

Optional:
  --model-dataset-id <name>            Default: --dataset
  --output-id <name>                   Default: --dataset
  --split <val|test>                   Default: test
  --model-filename <file>              Default: best_model.ckpt
  --models-root <dir>                  Default: models
  --checkpoint-subdir <dir>            Default: checkpoints
  --output-root <dir>                  Default: predictions
  --map-location <cpu|cuda:0|auto>     Default: auto
  --device <cpu|cuda|cuda:0|auto>      Default: auto
  --batch-size <int>                   Default: 128
  --num-workers <int>                  Default: 4
  --prediction-threshold <float>       Default: 0.0
  --inference-override <k=v>           Repeatable
  --inference-override-mfo <k=v>       Repeatable
  --inference-override-bpo <k=v>       Repeatable
  --inference-override-cco <k=v>       Repeatable
  --dry-run

Example:
  $(basename "$0") \
    --dataset cafa3 \
    --run-tag deepgoplus_s50 \
    --exp-prefix deepgoplus_onehot_cafa3_bce_s50 \
    --split val
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset) DATASET="$2"; shift 2 ;;
    --model-dataset-id) MODEL_DATASET_ID="$2"; shift 2 ;;
    --output-id) OUTPUT_ID="$2"; shift 2 ;;
    --run-tag) RUN_TAG="$2"; shift 2 ;;
    --exp-prefix) EXP_PREFIX="$2"; shift 2 ;;
    --split) SPLIT="$2"; shift 2 ;;
    --model-filename) MODEL_FILENAME="$2"; shift 2 ;;
    --models-root) MODELS_ROOT="$2"; shift 2 ;;
    --checkpoint-subdir) CHECKPOINT_SUBDIR="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --map-location) MAP_LOCATION="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --num-workers) NUM_WORKERS="$2"; shift 2 ;;
    --prediction-threshold) PREDICTION_THRESHOLD="$2"; shift 2 ;;
    --inference-override) INFERENCE_OVERRIDES+=("$2"); shift 2 ;;
    --inference-override-mfo) INFERENCE_OVERRIDES_MFO+=("$2"); shift 2 ;;
    --inference-override-bpo) INFERENCE_OVERRIDES_BPO+=("$2"); shift 2 ;;
    --inference-override-cco) INFERENCE_OVERRIDES_CCO+=("$2"); shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "Unknown argument: $1" ;;
  esac
done

[[ -n "$DATASET" ]] || die "--dataset is required"
[[ -n "$RUN_TAG" ]] || die "--run-tag is required"
[[ -n "$EXP_PREFIX" ]] || die "--exp-prefix is required"

case "$SPLIT" in
  val|test) ;;
  *) die "--split must be one of: val, test" ;;
esac

if [[ -z "$MODEL_DATASET_ID" ]]; then
  MODEL_DATASET_ID="$DATASET"
fi

if [[ -z "$OUTPUT_ID" ]]; then
  OUTPUT_ID="$DATASET"
fi

ensure_repo_root

log "Running split inference pipeline"
log "  dataset=$DATASET model_dataset_id=$MODEL_DATASET_ID output_id=$OUTPUT_ID"
log "  run_tag=$RUN_TAG exp_prefix=$EXP_PREFIX split=$SPLIT"
log "  models_root=$MODELS_ROOT checkpoint_subdir=$CHECKPOINT_SUBDIR model_filename=$MODEL_FILENAME"
log "  device=$DEVICE map_location=$MAP_LOCATION batch_size=$BATCH_SIZE num_workers=$NUM_WORKERS threshold=$PREDICTION_THRESHOLD"

for aspect in "${ASPECTS[@]}"; do
  aspect_dir="$(aspect_to_dir "$aspect")"
  exp_name="${EXP_PREFIX}_${aspect_dir}"
  model_dir="${MODELS_ROOT}/${MODEL_DATASET_ID}/${aspect}/${exp_name}/${CHECKPOINT_SUBDIR}"
  pred_dir="${PWD}/${OUTPUT_ROOT}/${OUTPUT_ID}/${RUN_TAG}/${SPLIT}"
  pred_file="${pred_dir}/predictions_${aspect}_${exp_name}.csv"

  if [[ "$DRY_RUN" != "1" ]]; then
    [[ -d "$model_dir" ]] || die "Model directory does not exist: $model_dir"
    [[ -f "${model_dir}/config.yaml" ]] || die "Missing model config: ${model_dir}/config.yaml"
    [[ -f "${model_dir}/${MODEL_FILENAME}" ]] || die "Missing model file: ${model_dir}/${MODEL_FILENAME}"
  fi

  inference_cmd=(
    "$PYTHON_BIN" profuse/inference.py
    "inference.model_source=local"
    "inference.model_dir=${model_dir}"
    "inference.model_filename=${MODEL_FILENAME}"
    "inference.source=dataset"
    "inference.split=${SPLIT}"
    "inference.map_location=${MAP_LOCATION}"
    "inference.device=${DEVICE}"
    "inference.batch_size=${BATCH_SIZE}"
    "inference.num_workers=${NUM_WORKERS}"
    "inference.threshold=${PREDICTION_THRESHOLD}"
    "inference.output_csv=${pred_file}"
  )

  if ((${#INFERENCE_OVERRIDES[@]} > 0)); then
    for ov in "${INFERENCE_OVERRIDES[@]}"; do
      inference_cmd+=("$ov")
    done
  fi

  case "$aspect" in
    MFO)
      if ((${#INFERENCE_OVERRIDES_MFO[@]} > 0)); then
        for ov in "${INFERENCE_OVERRIDES_MFO[@]}"; do inference_cmd+=("$ov"); done
      fi
      ;;
    BPO)
      if ((${#INFERENCE_OVERRIDES_BPO[@]} > 0)); then
        for ov in "${INFERENCE_OVERRIDES_BPO[@]}"; do inference_cmd+=("$ov"); done
      fi
      ;;
    CCO)
      if ((${#INFERENCE_OVERRIDES_CCO[@]} > 0)); then
        for ov in "${INFERENCE_OVERRIDES_CCO[@]}"; do inference_cmd+=("$ov"); done
      fi
      ;;
  esac

  log "Running inference for ${aspect} -> ${pred_file}"
  run_cmd "${inference_cmd[@]}"

  if [[ "$DRY_RUN" != "1" && ! -f "$pred_file" ]]; then
    die "Expected prediction file not found after inference: $pred_file"
  fi
done

log "Completed split inference pipeline for run_tag=${RUN_TAG} split=${SPLIT}"
