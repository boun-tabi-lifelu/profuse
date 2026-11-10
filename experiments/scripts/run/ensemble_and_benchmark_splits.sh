#!/usr/bin/env bash

# Run ensemble inference across MFO/BPO/CCO and benchmark each split.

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

DATASET=""
BENCHMARK_TASK=""
BENCHMARK_ID=""
RUN_TAG=""

EXP_PREFIX=""
ENSEMBLE_MEMBERS_PREFIX=""
BENCHMARK_CPUS=8
TRAINER_ACCELERATOR="auto"

GO_OBO=""
IA_FILE=""
OUTPUT_ROOT="predictions"
RESULTS_ROOT="results"
DRY_RUN=0

ENSEMBLE_OVERRIDES=()
ENSEMBLE_OVERRIDES_MFO=()
ENSEMBLE_OVERRIDES_BPO=()
ENSEMBLE_OVERRIDES_CCO=()

usage() {
  cat <<USAGE
Usage:
  $(basename "$0") \
    --dataset <hydra_dataset> \
    --benchmark-task <benchmark_name_or_path> \
    --run-tag <run_id> \
    --ensemble-members-prefix <config_prefix>

Optional:
  --benchmark-id <name>                Default: basename(--benchmark-task)
  --exp-prefix <prefix>                Default: <run-tag>
  --trainer-accelerator <value>        Default: auto
  --benchmark-cpus <int>               Default: 8
  --go-obo <path>
  --ia-file <path>
  --output-root <dir>                  Default: predictions
  --results-root <dir>                 Default: results
  --ensemble-override <k=v>            Repeatable
  --ensemble-override-mfo <k=v>        Repeatable
  --ensemble-override-bpo <k=v>        Repeatable
  --ensemble-override-cco <k=v>        Repeatable
  --dry-run

Example:
  $(basename "$0") \
    --dataset cafa3 \
    --benchmark-task cafa3 \
    --benchmark-id cafa3 \
    --run-tag deepgoplus_mmseqs2_ensemble \
    --exp-prefix deepgoplus_mmseqs2_ensemble_cafa3 \
    --ensemble-members-prefix cafa3_deepgoplus_mmseqs2
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset) DATASET="$2"; shift 2 ;;
    --benchmark-task) BENCHMARK_TASK="$2"; shift 2 ;;
    --benchmark-id) BENCHMARK_ID="$2"; shift 2 ;;
    --run-tag) RUN_TAG="$2"; shift 2 ;;
    --exp-prefix) EXP_PREFIX="$2"; shift 2 ;;
    --ensemble-members-prefix) ENSEMBLE_MEMBERS_PREFIX="$2"; shift 2 ;;
    --trainer-accelerator) TRAINER_ACCELERATOR="$2"; shift 2 ;;
    --benchmark-cpus) BENCHMARK_CPUS="$2"; shift 2 ;;
    --go-obo) GO_OBO="$2"; shift 2 ;;
    --ia-file) IA_FILE="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --results-root) RESULTS_ROOT="$2"; shift 2 ;;
    --ensemble-override) ENSEMBLE_OVERRIDES+=("$2"); shift 2 ;;
    --ensemble-override-mfo) ENSEMBLE_OVERRIDES_MFO+=("$2"); shift 2 ;;
    --ensemble-override-bpo) ENSEMBLE_OVERRIDES_BPO+=("$2"); shift 2 ;;
    --ensemble-override-cco) ENSEMBLE_OVERRIDES_CCO+=("$2"); shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "Unknown argument: $1" ;;
  esac
done

[[ -n "$DATASET" ]] || die "--dataset is required"
[[ -n "$BENCHMARK_TASK" ]] || die "--benchmark-task is required"
[[ -n "$RUN_TAG" ]] || die "--run-tag is required"
[[ -n "$ENSEMBLE_MEMBERS_PREFIX" ]] || die "--ensemble-members-prefix is required"

if [[ -z "$BENCHMARK_ID" ]]; then
  task_no_slash="${BENCHMARK_TASK%/}"
  BENCHMARK_ID="${task_no_slash##*/}"
fi

if [[ -z "$EXP_PREFIX" ]]; then
  EXP_PREFIX="$RUN_TAG"
fi

ensure_repo_root
ensure_profuse_data_dir

if [[ -z "$GO_OBO" ]]; then
  case "$BENCHMARK_TASK|$BENCHMARK_ID" in
    cafa3|*cafa3*) GO_OBO="${PROFUSE_DATA_DIR}/benchmarks/cafa3/go.obo" ;;
    cafa3_s50|*cafa3_s50*) GO_OBO="${PROFUSE_DATA_DIR}/benchmarks/cafa3/go.obo" ;;
    cafa5|profuse-cafa5|*cafa5*) GO_OBO="${PROFUSE_DATA_DIR}/benchmarks/cafa5/go-basic.obo" ;;
    pdbch|pdb|*PDBch*|*pdbch*) GO_OBO="${PROFUSE_DATA_DIR}/raw/go/2019-11-01/go-basic.obo" ;;
    *) die "--go-obo is required for benchmark task '${BENCHMARK_TASK}'" ;;
  esac
fi

if [[ "$DRY_RUN" != "1" && ! -f "$GO_OBO" ]]; then
  die "GO OBO file does not exist: $GO_OBO"
fi

log "Running ensemble split pipeline"
log "  dataset=$DATASET benchmark_task=$BENCHMARK_TASK benchmark_id=$BENCHMARK_ID run_tag=$RUN_TAG"
log "  exp_prefix=$EXP_PREFIX members_prefix=$ENSEMBLE_MEMBERS_PREFIX"
log "  go_obo=$GO_OBO ia_file=${IA_FILE:-<none>}"

for aspect in "${ASPECTS[@]}"; do
  aspect_dir="$(aspect_to_dir "$aspect")"
  exp_name="${EXP_PREFIX}_${aspect_dir}"
  members_name="${ENSEMBLE_MEMBERS_PREFIX}_${aspect_dir}"

  output_dir="${OUTPUT_ROOT}/${BENCHMARK_ID}/${RUN_TAG}"
  pred_file="${output_dir}/predictions_${aspect}_${exp_name}.csv"
  save_dir="${RESULTS_ROOT}/${BENCHMARK_ID}/${RUN_TAG}/${aspect_dir}"

  ensemble_cmd=(
    "$PYTHON_BIN" profuse/ensemble.py
    "dataset=${DATASET}"
    "dataset.aspect=${aspect}"
    "exp_name=${exp_name}"
    "ensemble_members=${members_name}"
    "trainer.accelerator=${TRAINER_ACCELERATOR}"
    "output_dir=${output_dir}"
  )

  for ov in "${ENSEMBLE_OVERRIDES[@]}"; do
    ensemble_cmd+=("$ov")
  done

  case "$aspect" in
    MFO)
      for ov in "${ENSEMBLE_OVERRIDES_MFO[@]}"; do ensemble_cmd+=("$ov"); done
      ;;
    BPO)
      for ov in "${ENSEMBLE_OVERRIDES_BPO[@]}"; do ensemble_cmd+=("$ov"); done
      ;;
    CCO)
      for ov in "${ENSEMBLE_OVERRIDES_CCO[@]}"; do ensemble_cmd+=("$ov"); done
      ;;
  esac

  log "Ensembling ${aspect} -> ${exp_name}"
  run_cmd "${ensemble_cmd[@]}"

  if [[ "$DRY_RUN" != "1" && ! -f "$pred_file" ]]; then
    die "Expected ensemble prediction file not found: $pred_file"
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

  log "Benchmarking ensemble ${aspect} -> ${save_dir}"
  run_cmd "${bench_cmd[@]}"
done

log "Completed ensemble split pipeline for run_tag=${RUN_TAG}"
