# Usage:
#   bash run_esm.sh cafa3 50
#   bash run_esm.sh profuse-cafa5 50
#   bash run_esm.sh profuse-cafa5 0
#   bash run_esm.sh cafa3 0
#   bash run_esm.sh cafa3 none

set -euo pipefail

# -----------------------------
# Args
# -----------------------------
DATASET="${1:-cafa3}"          # cafa3 | profuse-cafa5
SUPPORT_THRESHOLD="${2:-50}"   # integer | 0 | none
N_CPU="${N_CPU:-8}"
MAX_EPOCHS="${MAX_EPOCHS:-20}"
BATCH_SIZE="${BATCH_SIZE:-128}"

TERM_FILTERS="${TERM_FILTERS:-ic:0-5;ic:5-10;ic:10-max;depth:0-3;depth:4-7;depth:8-max}"

# -----------------------------
# Paths / env
# -----------------------------
PROFUSE_PROJECT_DIR="${PROFUSE_PROJECT_DIR:-$HOME/profuse}"
RUN_ROOT="/cta/share/users/profuse"

PRED_ROOT="$RUN_ROOT/predictions"
RES_ROOT="$RUN_ROOT/results"

cd "$PROFUSE_PROJECT_DIR"

export PROFUSE_DATA_DIR="${PROFUSE_DATA_DIR:-$HOME/profuse/data}"
GO_OBO_BENCH="$PROFUSE_DATA_DIR/benchmarks/$DATASET/go.obo"

# TMP
export TMPDIR="${TMPDIR:-/tmp/profuse_tmp_$$}"
export TEMP="$TMPDIR"
export TMP="$TMPDIR"
mkdir -p "$TMPDIR"
chmod 755 "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

# -----------------------------
# Install / update deps
# -----------------------------
python -m pip install -U pip
pip install -e ".[training]"

# -----------------------------
# Helpers
# -----------------------------
timestamp() { date; }

validate_dataset() {
  case "$1" in
    cafa3|profuse-cafa5) ;;
    *)
      echo "ERROR: Unsupported dataset '$1' (use cafa3 | profuse-cafa5)" >&2
      exit 2
      ;;
  esac
}

support_override_args() {
  local st="$1"
  if [[ "$st" == "none" || "$st" == "0" ]]; then
    echo ""
  else
    echo "+dataset.support_threshold=$st"
  fi
}

run_train() {
  local model="$1"
  local aspect="$2"
  local exp_name="$3"
  local out_dir="$4"
  shift 4
  local extra_args=("$@")

  mkdir -p "$out_dir"

  echo "========================================"
  echo "Training ${model} | ${DATASET} | ${aspect} | support=${SUPPORT_THRESHOLD}"
  echo "Date: $(timestamp)"
  echo "========================================"

  python profuse/train.py \
    model="$model" \
    dataset="$DATASET" \
    dataset.aspect="$aspect" \
    dataset.go_obo_path=go.obo \
    exp_name="$exp_name" \
    trainer.max_epochs="$MAX_EPOCHS" \
    dataset.batch_size="$BATCH_SIZE" \
    output_dir="$out_dir" \
    logger.offline=True \
    "${extra_args[@]}"

  echo "Training done (${aspect}), date: $(timestamp)"
}

run_benchmark() {
  local aspect="$1"
  local pred_csv="$2"
  local save_dir="$3"

  mkdir -p "$save_dir"

  echo "========================================"
  echo "Benchmarking | ${DATASET} | ${aspect}"
  echo "Predictions: $pred_csv"
  echo "Date: $(timestamp)"
  echo "========================================"

  if [[ -n "$TERM_FILTERS" ]]; then
    profuse benchmark run "$DATASET" \
      "$pred_csv" \
      --n-cpu "$N_CPU" \
      --go-obo "$GO_OBO_BENCH" \
      --term-filters "$TERM_FILTERS" \
      --save-dir "$save_dir"
  else
    profuse benchmark run "$DATASET" \
      "$pred_csv" \
      --n-cpu "$N_CPU" \
      --go-obo "$GO_OBO_BENCH" \
      --save-dir "$save_dir"
  fi

  echo "Benchmark done (${aspect}), date: $(timestamp)"
}

# -----------------------------
# Main
# -----------------------------
validate_dataset "$DATASET"

SUPPORT_ARGS_STR="$(support_override_args "$SUPPORT_THRESHOLD")"
SUPPORT_ARGS=()
[[ -n "$SUPPORT_ARGS_STR" ]] && SUPPORT_ARGS+=("$SUPPORT_ARGS_STR")

SUPPORT_TAG="s${SUPPORT_THRESHOLD}"
[[ "$SUPPORT_THRESHOLD" == "none" || "$SUPPORT_THRESHOLD" == "0" ]] && SUPPORT_TAG="s0"

DATASET_PRED_ROOT="$PRED_ROOT/$DATASET"
DATASET_RES_ROOT="$RES_ROOT/$DATASET"

mkdir -p "$DATASET_PRED_ROOT" "$DATASET_RES_ROOT"

echo "========================================"
echo "START"
echo "Dataset: $DATASET"
echo "Support threshold: $SUPPORT_THRESHOLD"
echo "Pred root: $DATASET_PRED_ROOT"
echo "Res  root: $DATASET_RES_ROOT"
echo "Date: $(timestamp)"
echo "========================================"

# ---- ESM_precomputed (all aspects)
for ASPECT in MFO BPO CCO; do
  EXP_NAME="esm_precomputed_${DATASET}_bce_${SUPPORT_TAG}_$(echo "$ASPECT" | tr '[:upper:]' '[:lower:]')"
  OUT_DIR="$DATASET_PRED_ROOT/esm_precomputed_${SUPPORT_TAG}"

  run_train \
    "esm_precomputed" \
    "$ASPECT" \
    "$EXP_NAME" \
    "$OUT_DIR" \
    "${SUPPORT_ARGS[@]}"

  PRED_CSV="$OUT_DIR/predictions_${ASPECT}_${EXP_NAME}.csv"

  run_benchmark \
    "$ASPECT" \
    "$PRED_CSV" \
    "$DATASET_RES_ROOT/esm_precomputed_${SUPPORT_TAG}/$(echo "$ASPECT")"
done

echo "========================================"
echo "ALL DONE "
echo "Date: $(timestamp)"
echo "========================================"
