#!/usr/bin/env bash

# Train an MLP on saved ESM1b pooled embeddings, predict val/test, and
# evaluate val, test, and test with thresholds chosen on val.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../lib/common.sh
source "${SCRIPT_DIR}/../lib/common.sh"
# shellcheck source=../lib/splits.sh
source "${SCRIPT_DIR}/../lib/splits.sh"

PYTHON_BIN="$(resolve_python_cmd)"
if command -v profuse >/dev/null 2>&1; then
  PROFUSE_CMD=(profuse)
else
  PROFUSE_CMD=("$PYTHON_BIN" -m profuse.cli)
fi

DATASET="profuse-cafa5"
MODEL_DATASET_ID="profuse-cafa5"
BENCHMARK_TASK="profuse-cafa5"
BENCHMARK_ID="profuse-cafa5"
OUTPUT_ID=""
RUN_TAG="esm1b_emb"
EXP_PREFIX="esm1b_emb"
EMBEDDING_DIR="data/embeddings/profuse-cafa5-esm1b-all"

MAX_EPOCHS=20
TRAIN_BATCH_SIZE=128
TRAIN_NUM_WORKERS=4
INFERENCE_BATCH_SIZE=128
INFERENCE_NUM_WORKERS=4
TRAINER_ACCELERATOR="auto"
INFERENCE_DEVICE="auto"
MAP_LOCATION="auto"
LOGGER_OFFLINE="True"
BENCHMARK_CPUS=8
PREDICTION_THRESHOLD="0.0"

MODELS_ROOT="models"
CHECKPOINT_SUBDIR="checkpoints"
MODEL_FILENAME="best_model.ckpt"
OUTPUT_ROOT="predictions"
RESULTS_ROOT="results"
GO_OBO=""
IA_FILE=""
SUPPORT_THRESHOLD=""
DRY_RUN=0

TRAIN_OVERRIDES=()
TRAIN_OVERRIDES_MFO=()
TRAIN_OVERRIDES_BPO=()
TRAIN_OVERRIDES_CCO=()
INFERENCE_OVERRIDES=()
INFERENCE_OVERRIDES_MFO=()
INFERENCE_OVERRIDES_BPO=()
INFERENCE_OVERRIDES_CCO=()

usage() {
  cat <<USAGE
Usage:
  $(basename "$0") [options]

Defaults target the profuse-cafa5 benchmark with local pooled ESM1b embeddings
at data/embeddings/profuse-cafa5-esm1b-all and model=esm_precomputed_preset.

Optional:
  --dataset <hydra_dataset>              Default: profuse-cafa5
  --model-dataset-id <name>              Default: profuse-cafa5
  --benchmark-task <benchmark_name>      Default: profuse-cafa5
  --benchmark-id <name>                  Default: profuse-cafa5
  --output-id <name>                     Default: --benchmark-id
  --run-tag <run_id>                     Default: esm1b_emb
  --exp-prefix <prefix>                  Default: esm1b_emb
  --embedding-dir <dir>                  Default: data/embeddings/profuse-cafa5-esm1b-all
  --max-epochs <int>                     Default: 20
  --train-batch-size <int>               Default: 128
  --train-num-workers <int>              Default: 4
  --inference-batch-size <int>           Default: 128
  --inference-num-workers <int>          Default: 4
  --trainer-accelerator <value>          Default: auto
  --inference-device <value>             Default: auto
  --map-location <value>                 Default: auto
  --benchmark-cpus <int>                 Default: 8
  --prediction-threshold <float>         Default: 0.0
  --support-threshold <int>
  --go-obo <path>
  --ia-file <path>
  --models-root <dir>                    Default: models
  --checkpoint-subdir <dir>              Default: checkpoints
  --model-filename <file>                Default: best_model.ckpt
  --output-root <dir>                    Default: predictions
  --results-root <dir>                   Default: results
  --train-override <k=v>                 Repeatable
  --train-override-mfo <k=v>             Repeatable
  --train-override-bpo <k=v>             Repeatable
  --train-override-cco <k=v>             Repeatable
  --inference-override <k=v>             Repeatable
  --inference-override-mfo <k=v>         Repeatable
  --inference-override-bpo <k=v>         Repeatable
  --inference-override-cco <k=v>         Repeatable
  --dry-run

Example:
  $(basename "$0") \
    --run-tag esm1b_emb_v1 \
    --exp-prefix esm1b_emb_v1 \
    --embedding-dir data/embeddings/profuse-cafa5-esm1b-all
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset) DATASET="$2"; shift 2 ;;
    --model-dataset-id) MODEL_DATASET_ID="$2"; shift 2 ;;
    --benchmark-task) BENCHMARK_TASK="$2"; shift 2 ;;
    --benchmark-id) BENCHMARK_ID="$2"; shift 2 ;;
    --output-id) OUTPUT_ID="$2"; shift 2 ;;
    --run-tag) RUN_TAG="$2"; shift 2 ;;
    --exp-prefix) EXP_PREFIX="$2"; shift 2 ;;
    --embedding-dir) EMBEDDING_DIR="$2"; shift 2 ;;
    --max-epochs) MAX_EPOCHS="$2"; shift 2 ;;
    --train-batch-size) TRAIN_BATCH_SIZE="$2"; shift 2 ;;
    --train-num-workers) TRAIN_NUM_WORKERS="$2"; shift 2 ;;
    --inference-batch-size) INFERENCE_BATCH_SIZE="$2"; shift 2 ;;
    --inference-num-workers) INFERENCE_NUM_WORKERS="$2"; shift 2 ;;
    --trainer-accelerator) TRAINER_ACCELERATOR="$2"; shift 2 ;;
    --inference-device) INFERENCE_DEVICE="$2"; shift 2 ;;
    --map-location) MAP_LOCATION="$2"; shift 2 ;;
    --benchmark-cpus) BENCHMARK_CPUS="$2"; shift 2 ;;
    --prediction-threshold) PREDICTION_THRESHOLD="$2"; shift 2 ;;
    --support-threshold) SUPPORT_THRESHOLD="$2"; shift 2 ;;
    --go-obo) GO_OBO="$2"; shift 2 ;;
    --ia-file) IA_FILE="$2"; shift 2 ;;
    --models-root) MODELS_ROOT="$2"; shift 2 ;;
    --checkpoint-subdir) CHECKPOINT_SUBDIR="$2"; shift 2 ;;
    --model-filename) MODEL_FILENAME="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --results-root) RESULTS_ROOT="$2"; shift 2 ;;
    --train-override) TRAIN_OVERRIDES+=("$2"); shift 2 ;;
    --train-override-mfo) TRAIN_OVERRIDES_MFO+=("$2"); shift 2 ;;
    --train-override-bpo) TRAIN_OVERRIDES_BPO+=("$2"); shift 2 ;;
    --train-override-cco) TRAIN_OVERRIDES_CCO+=("$2"); shift 2 ;;
    --inference-override) INFERENCE_OVERRIDES+=("$2"); shift 2 ;;
    --inference-override-mfo) INFERENCE_OVERRIDES_MFO+=("$2"); shift 2 ;;
    --inference-override-bpo) INFERENCE_OVERRIDES_BPO+=("$2"); shift 2 ;;
    --inference-override-cco) INFERENCE_OVERRIDES_CCO+=("$2"); shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "Unknown argument: $1" ;;
  esac
done

if [[ -z "$OUTPUT_ID" ]]; then
  OUTPUT_ID="$BENCHMARK_ID"
fi

ensure_repo_root
ensure_profuse_data_dir

if [[ -z "$GO_OBO" ]]; then
  case "$BENCHMARK_TASK|$BENCHMARK_ID" in
    cafa3|*cafa3*) GO_OBO="${PROFUSE_DATA_DIR}/benchmarks/cafa3/go.obo" ;;
    cafa3_s50|*cafa3_s50*) GO_OBO="${PROFUSE_DATA_DIR}/benchmarks/cafa3/go.obo" ;;
    cafa5|profuse-cafa5|*cafa5*) GO_OBO="${PROFUSE_DATA_DIR}/benchmarks/cafa5/go-basic.obo" ;;
    pdbch|pdb|*PDBch*|*pdbch*) GO_OBO="${PROFUSE_DATA_DIR}/raw/go/2020-06-01/go-basic.obo" ;;
  esac
fi

if [[ "$DRY_RUN" != "1" && -n "$GO_OBO" && ! -f "$GO_OBO" ]]; then
  die "GO OBO file does not exist: $GO_OBO"
fi

if [[ "$DRY_RUN" != "1" && ! -d "$EMBEDDING_DIR" ]]; then
  die "Embedding directory does not exist: $EMBEDDING_DIR"
fi

if [[ "$DRY_RUN" != "1" && ! -f "${EMBEDDING_DIR}/manifest.json" ]]; then
  die "Embedding manifest not found: ${EMBEDDING_DIR}/manifest.json"
fi

log "Running pooled ESM1b train/predict/eval workflow"
log "  dataset=$DATASET model_dataset_id=$MODEL_DATASET_ID benchmark_task=$BENCHMARK_TASK benchmark_id=$BENCHMARK_ID"
log "  run_tag=$RUN_TAG exp_prefix=$EXP_PREFIX output_id=$OUTPUT_ID"
log "  embedding_dir=$EMBEDDING_DIR max_epochs=$MAX_EPOCHS"
log "  train_batch_size=$TRAIN_BATCH_SIZE inference_batch_size=$INFERENCE_BATCH_SIZE trainer_accelerator=$TRAINER_ACCELERATOR"
log "  inference_device=$INFERENCE_DEVICE map_location=$MAP_LOCATION"
log "  models_root=$MODELS_ROOT checkpoint_subdir=$CHECKPOINT_SUBDIR model_filename=$MODEL_FILENAME"
log "  output_root=$OUTPUT_ROOT results_root=$RESULTS_ROOT threshold=$PREDICTION_THRESHOLD"
log "  go_obo=${GO_OBO:-<auto>} ia_file=${IA_FILE:-<none>}"

for aspect in "${ASPECTS[@]}"; do
  aspect_dir="$(aspect_to_dir "$aspect")"
  exp_name="${EXP_PREFIX}_${aspect_dir}"
  model_dir="${MODELS_ROOT}/${MODEL_DATASET_ID}/${aspect}/${exp_name}/${CHECKPOINT_SUBDIR}"

  train_cmd=(
    "$PYTHON_BIN" profuse/train.py
    "model=esm_precomputed_preset"
    "dataset=${DATASET}"
    "dataset.aspect=${aspect}"
    "exp_name=${exp_name}"
    "hydra.run.dir=${MODELS_ROOT}/${MODEL_DATASET_ID}/${aspect}/${exp_name}"
    "trainer.max_epochs=${MAX_EPOCHS}"
    "trainer.accelerator=${TRAINER_ACCELERATOR}"
    "dataset.batch_size=${TRAIN_BATCH_SIZE}"
    "dataset.num_workers=${TRAIN_NUM_WORKERS}"
    "logger.offline=${LOGGER_OFFLINE}"
    "test=false"
    "model.featuriser.precomputed_cfg.manifest_path=${EMBEDDING_DIR}/manifest.json"
    "model.featuriser.precomputed_cfg.cache_dir=${EMBEDDING_DIR}"
    "model.featuriser.precomputed_cfg.local_dir=${EMBEDDING_DIR}"
  )

  if [[ -n "$SUPPORT_THRESHOLD" ]]; then
    train_cmd+=("+dataset.support_threshold=${SUPPORT_THRESHOLD}")
  fi

  if ((${#TRAIN_OVERRIDES[@]} > 0)); then
    for ov in "${TRAIN_OVERRIDES[@]}"; do
      train_cmd+=("$ov")
    done
  fi

  case "$aspect" in
    MFO)
      if ((${#TRAIN_OVERRIDES_MFO[@]} > 0)); then
        for ov in "${TRAIN_OVERRIDES_MFO[@]}"; do train_cmd+=("$ov"); done
      fi
      ;;
    BPO)
      if ((${#TRAIN_OVERRIDES_BPO[@]} > 0)); then
        for ov in "${TRAIN_OVERRIDES_BPO[@]}"; do train_cmd+=("$ov"); done
      fi
      ;;
    CCO)
      if ((${#TRAIN_OVERRIDES_CCO[@]} > 0)); then
        for ov in "${TRAIN_OVERRIDES_CCO[@]}"; do train_cmd+=("$ov"); done
      fi
      ;;
  esac

  log "Training ${aspect} -> ${exp_name}"
  run_cmd "${train_cmd[@]}"

  if [[ "$DRY_RUN" != "1" ]]; then
    [[ -d "$model_dir" ]] || die "Model directory does not exist after training: $model_dir"
    [[ -f "${model_dir}/config.yaml" ]] || die "Missing model config after training: ${model_dir}/config.yaml"
    [[ -f "${model_dir}/${MODEL_FILENAME}" ]] || die "Missing model file after training: ${model_dir}/${MODEL_FILENAME}"
  fi
done

INFER_RUNNER="${SCRIPT_DIR}/inference_splits.sh"
[[ -x "$INFER_RUNNER" ]] || die "Inference runner not found or not executable: $INFER_RUNNER"

  infer_cmd_common=(
  "$INFER_RUNNER"
  --dataset "$DATASET"
  --model-dataset-id "$MODEL_DATASET_ID"
  --output-id "$OUTPUT_ID"
  --run-tag "$RUN_TAG"
  --exp-prefix "$EXP_PREFIX"
  --models-root "$MODELS_ROOT"
  --checkpoint-subdir "$CHECKPOINT_SUBDIR"
  --model-filename "$MODEL_FILENAME"
  --output-root "$OUTPUT_ROOT"
  --device "$INFERENCE_DEVICE"
  --map-location "$MAP_LOCATION"
  --batch-size "$INFERENCE_BATCH_SIZE"
  --num-workers "$INFERENCE_NUM_WORKERS"
  --prediction-threshold "$PREDICTION_THRESHOLD"
)

if ((${#INFERENCE_OVERRIDES[@]} > 0)); then
  for ov in "${INFERENCE_OVERRIDES[@]}"; do
    infer_cmd_common+=(--inference-override "$ov")
  done
fi
if ((${#INFERENCE_OVERRIDES_MFO[@]} > 0)); then
  for ov in "${INFERENCE_OVERRIDES_MFO[@]}"; do
    infer_cmd_common+=(--inference-override-mfo "$ov")
  done
fi
if ((${#INFERENCE_OVERRIDES_BPO[@]} > 0)); then
  for ov in "${INFERENCE_OVERRIDES_BPO[@]}"; do
    infer_cmd_common+=(--inference-override-bpo "$ov")
  done
fi
if ((${#INFERENCE_OVERRIDES_CCO[@]} > 0)); then
  for ov in "${INFERENCE_OVERRIDES_CCO[@]}"; do
    infer_cmd_common+=(--inference-override-cco "$ov")
  done
fi
if [[ "$DRY_RUN" == "1" ]]; then
  infer_cmd_common+=(--dry-run)
fi

log "Generating validation predictions"
run_cmd "${infer_cmd_common[@]}" --split val

log "Generating test predictions"
run_cmd "${infer_cmd_common[@]}" --split test

VAL_PRED_DIR="${OUTPUT_ROOT}/${OUTPUT_ID}/${RUN_TAG}/val"
TEST_PRED_DIR="${OUTPUT_ROOT}/${OUTPUT_ID}/${RUN_TAG}/test"
VAL_RESULTS_DIR="${RESULTS_ROOT}/${BENCHMARK_ID}/${RUN_TAG}/val"
TEST_RESULTS_DIR="${RESULTS_ROOT}/${BENCHMARK_ID}/${RUN_TAG}/test"
TEST_TAU_RESULTS_DIR="${RESULTS_ROOT}/${BENCHMARK_ID}/${RUN_TAG}/test_threshold_val"

bench_val_cmd=(
  "${PROFUSE_CMD[@]}" benchmark run "$BENCHMARK_TASK"
  "$VAL_PRED_DIR"
  --split val
  --n-cpu "$BENCHMARK_CPUS"
  --save-dir "$VAL_RESULTS_DIR"
)
bench_test_cmd=(
  "${PROFUSE_CMD[@]}" benchmark run "$BENCHMARK_TASK"
  "$TEST_PRED_DIR"
  --split test
  --n-cpu "$BENCHMARK_CPUS"
  --save-dir "$TEST_RESULTS_DIR"
)
bench_test_tau_cmd=(
  "${PROFUSE_CMD[@]}" benchmark run "$BENCHMARK_TASK"
  "$TEST_PRED_DIR"
  --split test
  --threshold-split val
  --n-cpu "$BENCHMARK_CPUS"
  --save-dir "$TEST_TAU_RESULTS_DIR"
)

if [[ -n "$GO_OBO" ]]; then
  bench_val_cmd+=(--go-obo "$GO_OBO")
  bench_test_cmd+=(--go-obo "$GO_OBO")
  bench_test_tau_cmd+=(--go-obo "$GO_OBO")
fi
if [[ -n "$IA_FILE" ]]; then
  bench_val_cmd+=(--ia-file "$IA_FILE")
  bench_test_cmd+=(--ia-file "$IA_FILE")
  bench_test_tau_cmd+=(--ia-file "$IA_FILE")
fi

log "Benchmarking validation predictions"
run_cmd "${bench_val_cmd[@]}"

log "Benchmarking test predictions"
run_cmd "${bench_test_cmd[@]}"

log "Benchmarking test predictions with thresholds chosen on val"
run_cmd "${bench_test_tau_cmd[@]}"

log "Completed pooled ESM1b train/predict/eval workflow for run_tag=${RUN_TAG}"
