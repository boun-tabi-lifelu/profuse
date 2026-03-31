#!/usr/bin/env bash

# Train a model across MFO/BPO/CCO and benchmark each split consistently.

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

MODEL=""
DATASET=""
BENCHMARK_TASK=""
BENCHMARK_ID=""
RUN_TAG=""
EXP_PREFIX=""

MAX_EPOCHS=20
BATCH_SIZE=128
BENCHMARK_CPUS=8
TRAINER_ACCELERATOR="auto"
LOGGER_OFFLINE="True"

GO_OBO=""
IA_FILE=""
OUTPUT_ROOT="predictions"
RESULTS_ROOT="results"
SUPPORT_THRESHOLD=""
DRY_RUN=0

SPLIT_TYPE=""
SPLIT_DATASET=""
SPLIT_DATASET_T1=""
SPLIT_DATASET_T2=""
SPLIT_OUTPUT_ROOT=""
SPLIT_STRUCTURES_DIR=""
SPLIT_WORK_ROOT=""
SPLIT_THRESHOLDS=""
SPLIT_TEST_RATIO=0.1
SPLIT_VAL_RATIO=0.1
SPLIT_SEED=42
SPLIT_SEQ_THR=50.0
SPLIT_STRUCT_THR=0.5
SPLIT_NUM_WORKERS=8
SPLIT_QUERY_SUFFIX=".cif"

TRAIN_OVERRIDES=()
TRAIN_OVERRIDES_MFO=()
TRAIN_OVERRIDES_BPO=()
TRAIN_OVERRIDES_CCO=()

usage() {
  cat <<USAGE
Usage:
  $(basename "$0") \
    --model <hydra_model> \
    --dataset <hydra_dataset> \
    --benchmark-task <benchmark_name_or_path> \
    --run-tag <run_id>

Optional:
  --benchmark-id <name>                Default: basename(--benchmark-task)
  --exp-prefix <prefix>                 Default: <model>_<dataset>_<run-tag>
  --max-epochs <int>                    Default: 20
  --batch-size <int>                    Default: 128
  --trainer-accelerator <value>         Default: auto
  --benchmark-cpus <int>                Default: 8
  --go-obo <path>
  --ia-file <path>
  --output-root <dir>                   Default: predictions
  --results-root <dir>                  Default: results
  --support-threshold <number>
  --split-type <type>                   Optional runtime split type
  --split-dataset <name_or_path>        Optional t0 dataset override
  --split-dataset-t1 <name_or_path>     Optional t1 dataset (temporal)
  --split-dataset-t2 <name_or_path>     Optional t2 dataset (3-way temporal)
  --split-output-root <dir>             Split artifacts root (per-aspect subdirs)
  --split-structures-dir <dir>          Structures dir for structure-aware splits
  --split-work-root <dir>               Work dir root for structure/aligner tools
  --split-thresholds <csv>              Similarity thresholds (e.g. 0.5,0.7,0.95)
  --split-test-ratio <float>            Default: 0.1
  --split-val-ratio <float>             Default: 0.1
  --split-seed <int>                    Default: 42
  --split-seq-thr <float>               Temporal stratified seq threshold
  --split-struct-thr <float>            Temporal stratified struct threshold
  --split-num-workers <int>             Default: 8
  --split-query-suffix <suffix>         Default: .cif
  --train-override <k=v>                Repeatable
  --train-override-mfo <k=v>            Repeatable
  --train-override-bpo <k=v>            Repeatable
  --train-override-cco <k=v>            Repeatable
  --dry-run

Example:
  $(basename "$0") \
    --model deepgoplus \
    --dataset cafa3 \
    --benchmark-task cafa3 \
    --benchmark-id cafa3 \
    --run-tag deepgoplus_s50 \
    --exp-prefix deepgoplus_onehot_cafa3_bce_s50 \
    --support-threshold 50 \
    --go-obo "\$PROFUSE_DATA_DIR/benchmarks/cafa3/go.obo"
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --dataset) DATASET="$2"; shift 2 ;;
    --benchmark-task) BENCHMARK_TASK="$2"; shift 2 ;;
    --benchmark-id) BENCHMARK_ID="$2"; shift 2 ;;
    --run-tag) RUN_TAG="$2"; shift 2 ;;
    --exp-prefix) EXP_PREFIX="$2"; shift 2 ;;
    --max-epochs) MAX_EPOCHS="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --trainer-accelerator) TRAINER_ACCELERATOR="$2"; shift 2 ;;
    --benchmark-cpus) BENCHMARK_CPUS="$2"; shift 2 ;;
    --go-obo) GO_OBO="$2"; shift 2 ;;
    --ia-file) IA_FILE="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --results-root) RESULTS_ROOT="$2"; shift 2 ;;
    --support-threshold) SUPPORT_THRESHOLD="$2"; shift 2 ;;
    --split-type) SPLIT_TYPE="$2"; shift 2 ;;
    --split-dataset) SPLIT_DATASET="$2"; shift 2 ;;
    --split-dataset-t1) SPLIT_DATASET_T1="$2"; shift 2 ;;
    --split-dataset-t2) SPLIT_DATASET_T2="$2"; shift 2 ;;
    --split-output-root) SPLIT_OUTPUT_ROOT="$2"; shift 2 ;;
    --split-structures-dir) SPLIT_STRUCTURES_DIR="$2"; shift 2 ;;
    --split-work-root) SPLIT_WORK_ROOT="$2"; shift 2 ;;
    --split-thresholds) SPLIT_THRESHOLDS="$2"; shift 2 ;;
    --split-test-ratio) SPLIT_TEST_RATIO="$2"; shift 2 ;;
    --split-val-ratio) SPLIT_VAL_RATIO="$2"; shift 2 ;;
    --split-seed) SPLIT_SEED="$2"; shift 2 ;;
    --split-seq-thr) SPLIT_SEQ_THR="$2"; shift 2 ;;
    --split-struct-thr) SPLIT_STRUCT_THR="$2"; shift 2 ;;
    --split-num-workers) SPLIT_NUM_WORKERS="$2"; shift 2 ;;
    --split-query-suffix) SPLIT_QUERY_SUFFIX="$2"; shift 2 ;;
    --train-override) TRAIN_OVERRIDES+=("$2"); shift 2 ;;
    --train-override-mfo) TRAIN_OVERRIDES_MFO+=("$2"); shift 2 ;;
    --train-override-bpo) TRAIN_OVERRIDES_BPO+=("$2"); shift 2 ;;
    --train-override-cco) TRAIN_OVERRIDES_CCO+=("$2"); shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "Unknown argument: $1" ;;
  esac
done

[[ -n "$MODEL" ]] || die "--model is required"
[[ -n "$DATASET" ]] || die "--dataset is required"
[[ -n "$BENCHMARK_TASK" ]] || die "--benchmark-task is required"
[[ -n "$RUN_TAG" ]] || die "--run-tag is required"

if [[ -z "$BENCHMARK_ID" ]]; then
  task_no_slash="${BENCHMARK_TASK%/}"
  BENCHMARK_ID="${task_no_slash##*/}"
fi

if [[ -z "$EXP_PREFIX" ]]; then
  EXP_PREFIX="${MODEL}_${DATASET}_${RUN_TAG}"
fi

ensure_repo_root
ensure_profuse_data_dir

if [[ -z "$GO_OBO" ]]; then
  case "$BENCHMARK_TASK|$BENCHMARK_ID" in
    cafa3|*cafa3*) GO_OBO="${PROFUSE_DATA_DIR}/benchmarks/cafa3/go.obo" ;;
    cafa3_s50|*cafa3_s50*) GO_OBO="${PROFUSE_DATA_DIR}/benchmarks/cafa3/go.obo" ;;
    cafa5|profuse-cafa5|*cafa5*) GO_OBO="${PROFUSE_DATA_DIR}/benchmarks/cafa5/go-basic.obo" ;;
    pdbch|pdb|*PDBch*|*pdbch*) GO_OBO="${PROFUSE_DATA_DIR}/raw/go/2020-06-01/go-basic.obo" ;;
    *) die "--go-obo is required for benchmark task '${BENCHMARK_TASK}'" ;;
  esac
fi

if [[ "$DRY_RUN" != "1" && ! -f "$GO_OBO" ]]; then
  die "GO OBO file does not exist: $GO_OBO"
fi

log "Running split pipeline"
log "  model=$MODEL dataset=$DATASET benchmark_task=$BENCHMARK_TASK benchmark_id=$BENCHMARK_ID run_tag=$RUN_TAG"
log "  exp_prefix=$EXP_PREFIX epochs=$MAX_EPOCHS batch_size=$BATCH_SIZE"
log "  go_obo=$GO_OBO ia_file=${IA_FILE:-<none>}"
if [[ -n "$SPLIT_TYPE" ]]; then
  log "  runtime_split: type=$SPLIT_TYPE dataset=${SPLIT_DATASET:-<dataset.source>} t1=${SPLIT_DATASET_T1:-<none>} t2=${SPLIT_DATASET_T2:-<none>}"
fi

for aspect in "${ASPECTS[@]}"; do
  aspect_dir="$(aspect_to_dir "$aspect")"
  exp_name="${EXP_PREFIX}_${aspect_dir}"
  output_dir="${OUTPUT_ROOT}/${BENCHMARK_ID}/${RUN_TAG}"
  pred_file="${output_dir}/predictions_${aspect}_${exp_name}.csv"
  save_dir="${RESULTS_ROOT}/${BENCHMARK_ID}/${RUN_TAG}/${aspect_dir}"

  train_cmd=(
    "$PYTHON_BIN" profuse/train.py
    "model=${MODEL}"
    "dataset=${DATASET}"
    "dataset.aspect=${aspect}"
    "exp_name=${exp_name}"
    "trainer.max_epochs=${MAX_EPOCHS}"
    "trainer.accelerator=${TRAINER_ACCELERATOR}"
    "dataset.batch_size=${BATCH_SIZE}"
    "output_dir=${output_dir}"
    "logger.offline=${LOGGER_OFFLINE}"
  )

  if [[ -n "$SPLIT_TYPE" ]]; then
    split_output_base="${SPLIT_OUTPUT_ROOT:-${OUTPUT_ROOT}/${BENCHMARK_ID}/${RUN_TAG}/splits}"
    split_work_base="${SPLIT_WORK_ROOT:-${OUTPUT_ROOT}/${BENCHMARK_ID}/${RUN_TAG}/split_work}"
    split_output_dir="${split_output_base}/${aspect_dir}"
    split_work_dir="${split_work_base}/${aspect_dir}"

    train_cmd+=(
      "split_runtime=default"
      "split_runtime.enabled=true"
      "split_runtime.type=${SPLIT_TYPE}"
      "split_runtime.output_dir=${split_output_dir}"
      "split_runtime.work_dir=${split_work_dir}"
      "split_runtime.test_ratio=${SPLIT_TEST_RATIO}"
      "split_runtime.val_ratio=${SPLIT_VAL_RATIO}"
      "split_runtime.seed=${SPLIT_SEED}"
      "split_runtime.seq_thr=${SPLIT_SEQ_THR}"
      "split_runtime.struct_thr=${SPLIT_STRUCT_THR}"
      "split_runtime.num_workers=${SPLIT_NUM_WORKERS}"
      "split_runtime.query_suffix=${SPLIT_QUERY_SUFFIX}"
    )

    if [[ -n "$SPLIT_DATASET" ]]; then
      train_cmd+=("split_runtime.dataset=${SPLIT_DATASET}")
    fi
    if [[ -n "$SPLIT_DATASET_T1" ]]; then
      train_cmd+=("split_runtime.dataset_t1=${SPLIT_DATASET_T1}")
    fi
    if [[ -n "$SPLIT_DATASET_T2" ]]; then
      train_cmd+=("split_runtime.dataset_t2=${SPLIT_DATASET_T2}")
    fi
    if [[ -n "$SPLIT_STRUCTURES_DIR" ]]; then
      train_cmd+=("split_runtime.structures_dir=${SPLIT_STRUCTURES_DIR}")
    fi
    if [[ -n "$SPLIT_THRESHOLDS" ]]; then
      train_cmd+=("split_runtime.thresholds=[${SPLIT_THRESHOLDS}]")
    fi
  fi

  if [[ -n "$SUPPORT_THRESHOLD" ]]; then
    train_cmd+=("dataset.support_threshold=${SUPPORT_THRESHOLD}")
  if [[ -n "$SUPPORT_THRESHOLD" ]]; then
    train_cmd+=("+dataset.support_threshold=${SUPPORT_THRESHOLD}")
  fi

  for ov in "${TRAIN_OVERRIDES[@]}"; do
    train_cmd+=("$ov")
  done

  case "$aspect" in
    MFO)
      for ov in "${TRAIN_OVERRIDES_MFO[@]}"; do train_cmd+=("$ov"); done
      ;;
    BPO)
      for ov in "${TRAIN_OVERRIDES_BPO[@]}"; do train_cmd+=("$ov"); done
      ;;
    CCO)
      for ov in "${TRAIN_OVERRIDES_CCO[@]}"; do train_cmd+=("$ov"); done
      ;;
  esac

  log "Training ${aspect} -> ${exp_name}"
  run_cmd "${train_cmd[@]}"

  if [[ "$DRY_RUN" != "1" && ! -f "$pred_file" ]]; then
    die "Expected prediction file not found after training: $pred_file"
  fi

  bench_cmd=(
    "${PROFUSE_CMD[@]}" benchmark run "$BENCHMARK_TASK"
    "$pred_file"
    --n-cpu "$BENCHMARK_CPUS"
    --go-obo "$GO_OBO"
    --save-dir "$save_dir"
  )

  if [[ -n "$IA_FILE" ]]; then
    bench_cmd+=(--ia-file "$IA_FILE")
  fi

  log "Benchmarking ${aspect} -> ${save_dir}"
  run_cmd "${bench_cmd[@]}"
done

log "Completed split pipeline for run_tag=${RUN_TAG}"
