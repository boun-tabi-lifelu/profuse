#!/bin/bash
# run_deepgoplus.sh
#  CUDA_VISIBLE_DEVICES=1 bash exe./run_deepgoplus.sh profuse-cafa5 deepgoplus
# General DeepGOPlus (vanilla) training + evaluation script that works for:
#   - dataset=cafa3
#   - dataset=profuse-cafa5
#
# Supports:
#   - optional label support threshold (or none)
#   - configurable GO OBO for training (dataset.go_obo_path) and for evaluation (--go-obo)
#   - configurable output subdir naming
#   - train per aspect (MFO/BPO/CCO) and then evaluate with `profuse benchmark run cafa3`
#
# NOTES / ASSUMPTIONS:
# - Your `profuse/train.py` writes predictions to:
#     <pred_outdir>/predictions_<ASPECT>_<exp_name>.csv
# - Your benchmark command is still `profuse benchmark run cafa3` for these CAFA3-style preds.
#   (If you later add `benchmark run profuse-cafa5`, swap BENCH_TASK below.)
# - Support threshold override key may differ in your Hydra dataset config.
#   This script tries a few common keys; set SUPPORT_KEY explicitly if needed.
#
# Usage:
#   ./run_deepgoplus.sh cafa3 deepgoplus_vanilla        ""                 # no support threshold
#   ./run_deepgoplus.sh profuse-cafa5 deepgoplus_vanilla_s50 50            # with support threshold
#
# Env overrides:
#   PROFUSE_DIR=~/profuse
#   PROFUSE_DATA_DIR=~/profuse/profuse_data
#   DEVICE=cuda|cpu
#   NCPU=8
#   MAX_EPOCHS=20
#   BATCH_SIZE=128
#   TERM_FILTERS="ic:0-5;ic:5-10;ic:10-max;depth:0-3;depth:4-7;depth:8-max"  (optional)
#   TRAIN_GO_OBO=/path/to/go.obo   (optional; default inferred per dataset)
#   EVAL_GO_OBO=/path/to/go.obo    (optional; default inferred per dataset)
#   RESULT_SUBDIR=go-alt           (optional subfolder under results/<...>/<aspect>/ )
#   SUPPORT_KEY=dataset.label_support_threshold  (if your config uses a specific key)
#   DRY_RUN=1
#
set -euo pipefail

########################
# Inputs
########################
DATASET_NAME="${1:-}"
RUN_TAG="${2:-}"
SUPPORT_THRESHOLD="${3:-}"   # "" means no threshold

if [[ -z "$DATASET_NAME" || -z "$RUN_TAG" ]]; then
  echo "Usage: $0 <dataset_name> <run_tag> [support_threshold_or_empty]"
  echo "  dataset_name: cafa3 | profuse-cafa5"
  echo "  run_tag     : e.g. deepgoplus_vanilla | deepgoplus_vanilla_s50"
  echo "  support_threshold_or_empty: e.g. 50  (or \"\" to disable)"
  exit 1
fi

########################
# Config (env defaults)
########################
PROFUSE_DIR="${PROFUSE_DIR:-$HOME/profuse}"
PROFUSE_DATA_DIR="${PROFUSE_DATA_DIR:-$PROFUSE_DIR/data}"

DEVICE="${DEVICE:-cuda}"
NCPU="${NCPU:-8}"

MAX_EPOCHS="${MAX_EPOCHS:-20}"
BATCH_SIZE="${BATCH_SIZE:-128}"

# optional term filters for evaluation
TERM_FILTERS="${TERM_FILTERS:-ic:0-5;ic:5-10;ic:10-max;depth:0-3;depth:4-7;depth:8-max}"

# optional extra results subdir (e.g., go-cafa6) to avoid overwriting canonical results
RESULT_SUBDIR="${RESULT_SUBDIR:-}"

# training/eval GO OBO (if not set, inferred below)
TRAIN_GO_OBO="${TRAIN_GO_OBO:-}"
EVAL_GO_OBO="${EVAL_GO_OBO:-}"

# if you know the exact hydra key for support threshold, set SUPPORT_KEY.
SUPPORT_KEY="${SUPPORT_KEY:-}"

DRY_RUN="${DRY_RUN:-0}"

RUN_ROOT="/cta/share/users/profuse"

PRED_ROOT="$RUN_ROOT/predictions"
RES_ROOT="$RUN_ROOT/results"


########################
# Helpers
########################
log() { echo "[$(date +'%F %T')] $*"; }

die() { echo "ERROR: $*" >&2; exit 1; }

run_cmd() {
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "DRY_RUN: $*"
    return 0
  fi
  eval "$@"
}

aspect_dir() {
  case "$1" in
    MFO) echo "mfo" ;;
    BPO) echo "bpo" ;;
    CCO) echo "cco" ;;
    *) echo "" ;;
  esac
}

infer_default_go_obo() {
  local dataset="$1"
  # Adjust these paths if your profuse_data layout differs.
  case "$dataset" in
    cafa3)
      echo "$PROFUSE_DATA_DIR/benchmarks/cafa3/go.obo"
      ;;
    profuse-cafa5)
      # common pattern used elsewhere in your repo
      echo "$PROFUSE_DATA_DIR/benchmarks/cafa5/go-basic.obo"
      ;;
    *)
      # fallback to CAFA3
      echo "$PROFUSE_DATA_DIR/benchmarks/cafa3/go.obo"
      ;;
  esac
}

support_overrides() {
  # Print a string of hydra overrides (space-separated) for support threshold.
  # If SUPPORT_KEY is provided, we use it exclusively.
  # Otherwise, we try a few common keys (only one needs to exist in your config; Hydra will error if unknown).
  local thr="$1"
  if [[ -z "$thr" ]]; then
    echo ""
    return 0
  fi
  if [[ -n "$SUPPORT_KEY" ]]; then
    echo "$SUPPORT_KEY=$thr"
    return 0
  fi

  # Try-to-be-helpful list; if some are invalid in your config, Hydra will crash.
  # In that case, set SUPPORT_KEY env var to the correct one.
  echo "dataset.support_threshold=$thr"
}

########################
# Setup
########################
cd "$PROFUSE_DIR"

python -m pip install -U pip
# training extras if needed
pip install -e ".[training]" >/dev/null

export PROFUSE_DATA_DIR="$PROFUSE_DATA_DIR"

export TMPDIR="/tmp/profuse_tmp_$$"
export TEMP="$TMPDIR"
export TMP="$TMPDIR"
mkdir -p "$TMPDIR"
chmod 755 "$TMPDIR"
trap "rm -rf $TMPDIR" EXIT

# defaults for OBOs
if [[ -z "$TRAIN_GO_OBO" ]]; then TRAIN_GO_OBO="$(infer_default_go_obo "$DATASET_NAME")"; fi
if [[ -z "$EVAL_GO_OBO" ]]; then EVAL_GO_OBO="$(infer_default_go_obo "$DATASET_NAME")"; fi

[[ -f "$TRAIN_GO_OBO" ]] || die "TRAIN_GO_OBO not found: $TRAIN_GO_OBO"
[[ -f "$EVAL_GO_OBO"  ]] || die "EVAL_GO_OBO not found:  $EVAL_GO_OBO"

PRED_OUTDIR="$PRED_ROOT/${DATASET_NAME}/${RUN_TAG}"
RESULT_ROOT="$RES_ROOT/${DATASET_NAME}/${RUN_TAG}"

# Benchmark task name: keep CAFA3 evaluator unless you truly have a different CLI task.
BENCH_TASK="cafa3"

log "========================================"
log "DeepGOPlus TRAIN+EVAL"
log "dataset         = $DATASET_NAME"
log "run_tag         = $RUN_TAG"
log "support_thr     = ${SUPPORT_THRESHOLD:-<none>}"
log "device          = $DEVICE"
log "max_epochs      = $MAX_EPOCHS"
log "batch_size      = $BATCH_SIZE"
log "pred_outdir     = $PRED_OUTDIR"
log "result_root     = $RESULT_ROOT"
log "TRAIN_GO_OBO    = $TRAIN_GO_OBO"
log "EVAL_GO_OBO     = $EVAL_GO_OBO"
log "TERM_FILTERS    = ${TERM_FILTERS:-<none>}"
log "RESULT_SUBDIR   = ${RESULT_SUBDIR:-<none>}"
log "DRY_RUN         = $DRY_RUN"
log "========================================"
echo

SUPPORT_OVERRIDES="$(support_overrides "$SUPPORT_THRESHOLD")"

ASPECTS=(MFO BPO CCO)

for ASPECT in "${ASPECTS[@]}"; do
  ADIR="$(aspect_dir "$ASPECT")"
  [[ -n "$ADIR" ]] || die "Unknown aspect: $ASPECT"

  # Experiment name convention: include dataset + aspect + optional support tag
  EXP_NAME="deepgoplus_onehot_${DATASET_NAME}_bce_${ADIR}"
  if [[ -n "$SUPPORT_THRESHOLD" ]]; then
    EXP_NAME="${EXP_NAME}_s${SUPPORT_THRESHOLD}"
  fi

  log "========================================"
  log "TRAIN DeepGOPlus - ${ASPECT}"
  log "exp_name: $EXP_NAME"
  log "========================================"

  # If your train.py expects dataset.go_obo_path=go.obo (relative), replace with TRAIN_GO_OBO
  train_cmd="python profuse/train.py \
model=deepgoplus \
dataset=${DATASET_NAME} \
dataset.aspect=${ASPECT} \
dataset.go_obo_path=\"${TRAIN_GO_OBO}\" \
exp_name=${EXP_NAME} \
trainer.max_epochs=${MAX_EPOCHS} \
dataset.batch_size=${BATCH_SIZE} \
+dataset.device=${DEVICE} \
output_dir=${PRED_OUTDIR} \
logger.offline=True \
${SUPPORT_OVERRIDES}
"

  run_cmd "$train_cmd"
  log "TRAIN done - ${ASPECT} @ $(date)"
  echo

  # predictions file path produced by your train script
  PRED_CSV="${PRED_OUTDIR}/predictions_${ASPECT}_${EXP_NAME}.csv"
  if [[ "$DRY_RUN" != "1" ]]; then
    [[ -f "$PRED_CSV" ]] || die "Expected predictions not found: $PRED_CSV"
  fi

  # Save-dir for evaluation
  SAVE_DIR="${RESULT_ROOT}/${ADIR}/"
  if [[ -n "$RESULT_SUBDIR" ]]; then
    SAVE_DIR="${RESULT_ROOT}/${ADIR}/${RESULT_SUBDIR}/"
  fi

  log "========================================"
  log "EVAL (benchmark run ${BENCH_TASK}) - ${ASPECT}"
  log "pred: $PRED_CSV"
  log "save_dir: $SAVE_DIR"
  log "========================================"

  run_cmd "mkdir -p \"$SAVE_DIR\""

  if [[ -n "$TERM_FILTERS" ]]; then
    eval_cmd="profuse benchmark run ${BENCH_TASK} \
\"${PRED_CSV}\" \
--n-cpu \"${NCPU}\" \
--go-obo \"${EVAL_GO_OBO}\" \
--term-filters \"${TERM_FILTERS}\" \
--save-dir \"${SAVE_DIR}\""
  else
    eval_cmd="profuse benchmark run ${BENCH_TASK} \
\"${PRED_CSV}\" \
--n-cpu \"${NCPU}\" \
--go-obo \"${EVAL_GO_OBO}\" \
--save-dir \"${SAVE_DIR}\""
  fi

  run_cmd "$eval_cmd"
  log "EVAL done - ${ASPECT} @ $(date)"
  echo
done

log "========================================"
log "ALL DONE: DeepGOPlus TRAIN+EVAL"
log "dataset=$DATASET_NAME run_tag=$RUN_TAG support=${SUPPORT_THRESHOLD:-none}"
log "predictions: $PRED_OUTDIR"
log "results    : $RESULT_ROOT"
log "========================================"
