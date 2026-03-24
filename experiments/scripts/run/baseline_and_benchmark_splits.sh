#!/usr/bin/env bash

# Run baseline train_eval across MFO/BPO/CCO and benchmark outputs.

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

BASELINE_TYPE=""
DATASET_NAME=""
BENCHMARK_TASK=""
BENCHMARK_ID=""
RUN_TAG=""

SCORING_SCHEME="bitscore_identity"
NUM_WORKERS=20
BENCHMARK_CPUS=8
SUPPORT_THRESHOLD=""
GO_OBO=""
IA_FILE=""
OUTPUT_ROOT="predictions"
RESULTS_ROOT="results"
DRY_RUN=0

usage() {
  cat <<USAGE
Usage:
  $(basename "$0") \
    --baseline-type <diamond|mmseqs2|blast> \
    --dataset-name <dataset_config_name> \
    --benchmark-task <benchmark_name_or_path> \
    --run-tag <name>

Optional:
  --benchmark-id <name>                Default: basename(--benchmark-task)
  --scoring-scheme <value>              Default: bitscore_identity
  --num-workers <int>                   Default: 20
  --benchmark-cpus <int>                Default: 8
  --support-threshold <int>
  --go-obo <path>
  --ia-file <path>
  --output-root <dir>                   Default: predictions
  --results-root <dir>                  Default: results
  --dry-run
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --baseline-type) BASELINE_TYPE="$2"; shift 2 ;;
    --dataset-name) DATASET_NAME="$2"; shift 2 ;;
    --benchmark-task) BENCHMARK_TASK="$2"; shift 2 ;;
    --benchmark-id) BENCHMARK_ID="$2"; shift 2 ;;
    --run-tag) RUN_TAG="$2"; shift 2 ;;
    --scoring-scheme) SCORING_SCHEME="$2"; shift 2 ;;
    --num-workers) NUM_WORKERS="$2"; shift 2 ;;
    --benchmark-cpus) BENCHMARK_CPUS="$2"; shift 2 ;;
    --support-threshold) SUPPORT_THRESHOLD="$2"; shift 2 ;;
    --go-obo) GO_OBO="$2"; shift 2 ;;
    --ia-file) IA_FILE="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --results-root) RESULTS_ROOT="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "Unknown argument: $1" ;;
  esac
done

[[ -n "$BASELINE_TYPE" ]] || die "--baseline-type is required"
[[ -n "$DATASET_NAME" ]] || die "--dataset-name is required"
[[ -n "$BENCHMARK_TASK" ]] || die "--benchmark-task is required"
[[ -n "$RUN_TAG" ]] || die "--run-tag is required"

if [[ -z "$BENCHMARK_ID" ]]; then
  task_no_slash="${BENCHMARK_TASK%/}"
  BENCHMARK_ID="${task_no_slash##*/}"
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

for aspect in "${ASPECTS[@]}"; do
  aspect_dir="$(aspect_to_dir "$aspect")"
  output_dir="${OUTPUT_ROOT}/${BENCHMARK_ID}/${RUN_TAG}"
  pred_file="${output_dir}/predictions_${aspect}_${BASELINE_TYPE}.csv"
  save_dir="${RESULTS_ROOT}/${BENCHMARK_ID}/${RUN_TAG}/${aspect_dir}"

  baseline_cmd=(
    "$PYTHON_BIN" profuse/baseline.py
    "baseline.baseline_type=${BASELINE_TYPE}"
    "baseline.scoring_scheme=${SCORING_SCHEME}"
    "dataset.aspect=${aspect}"
    "dataset.dataset_name=${DATASET_NAME}"
    "dataset.go_obo_path=${GO_OBO}"
    "baseline.num_workers=${NUM_WORKERS}"
    "mode=train_eval"
    "exp_name=${BASELINE_TYPE}"
    "baseline.work_dir=models/${BENCHMARK_ID}/${aspect}/${BASELINE_TYPE}"
    "output_dir=${output_dir}"
  )

  if [[ -n "$SUPPORT_THRESHOLD" ]]; then
    baseline_cmd+=("+dataset.support_threshold=${SUPPORT_THRESHOLD}")
  fi

  log "Running baseline ${BASELINE_TYPE} for ${aspect}"
  run_cmd "${baseline_cmd[@]}"

  if [[ "$DRY_RUN" != "1" && ! -f "$pred_file" ]]; then
    die "Expected baseline prediction file not found: $pred_file"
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

  log "Benchmarking ${BASELINE_TYPE} ${aspect}"
  run_cmd "${bench_cmd[@]}"
done

log "Completed baseline split pipeline for ${BASELINE_TYPE} (${RUN_TAG})"
