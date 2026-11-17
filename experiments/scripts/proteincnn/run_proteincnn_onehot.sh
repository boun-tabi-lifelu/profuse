#!/usr/bin/env bash

# ProteinCNN (one-hot; model=deepgoplus, the CNN of DeepGOPlus) training +
# benchmark across MFO/BPO/CCO (run/train_and_benchmark_splits.sh). The
# DeepGOPlus combination with DIAMOND or MMseqs2 is deepgoplus/run_deepgoplus_cafa3.sh.
#
#   bash experiments/scripts/proteincnn/run_proteincnn_onehot.sh cafa3 deepgoplus_vanilla
#   bash experiments/scripts/proteincnn/run_proteincnn_onehot.sh cafa3 deepgoplus_s10 10
#   bash experiments/scripts/proteincnn/run_proteincnn_onehot.sh cafa3 deepgoplus_s50 50 --dry-run
#
# On cafa3 a support threshold T selects the released profuse-cafa3-l-min<T>
# (T = 10 or 50) under $PROFUSE_DATA_DIR/benchmarks (default data/benchmarks);
# on other datasets it is passed as +dataset.support_threshold=T.
# Environment: BENCHMARK_TASK, BENCHMARK_ID, EXP_PREFIX, GO_OBO_OVERRIDE, IA_FILE.

set -euo pipefail

DATASET_NAME="${1:-}"
RUN_TAG="${2:-}"
SUPPORT_THRESHOLD=""

if [[ -z "${DATASET_NAME}" || -z "${RUN_TAG}" ]]; then
  echo "Usage: $0 <dataset_name> <run_tag> [support_threshold_or_empty] [extra runner args...]" >&2
  echo "Example: $0 cafa3 deepgoplus_vanilla" >&2
  echo "Example: $0 cafa3 deepgoplus_s50 50" >&2
  exit 1
fi

shift 2
if [[ $# -gt 0 && "${1:-}" != -* ]]; then
  SUPPORT_THRESHOLD="$1"
  shift 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNNER="${SCRIPT_DIR}/../run/train_and_benchmark_splits.sh"

BENCHMARK_TASK="${BENCHMARK_TASK:-${DATASET_NAME}}"
BENCHMARK_ID="${BENCHMARK_ID:-${DATASET_NAME}}"
EXP_PREFIX="${EXP_PREFIX:-deepgoplus_onehot_${DATASET_NAME}_bce}"

if [[ -n "${SUPPORT_THRESHOLD}" ]]; then
  EXP_PREFIX="${EXP_PREFIX}_s${SUPPORT_THRESHOLD}"
fi

cmd=(
  "${RUNNER}"
  --model deepgoplus
  --dataset "${DATASET_NAME}"
  --benchmark-task "${BENCHMARK_TASK}"
  --benchmark-id "${BENCHMARK_ID}"
  --run-tag "${RUN_TAG}"
  --exp-prefix "${EXP_PREFIX}"
)

if [[ -n "${SUPPORT_THRESHOLD}" && "${DATASET_NAME}" == "cafa3" ]]; then
  # CAFA3 support-threshold variants train on the released profuse-cafa3-l-min<T>
  # (released for T=10 and 50; experiments/paper_reproduction.md, ProteinCNN on CAFA3 min50).
  RELEASE_ID="profuse-cafa3-l-min${SUPPORT_THRESHOLD}"
  cmd+=(
    --train-override "dataset.source=${PROFUSE_DATA_DIR:-data}/benchmarks/${RELEASE_ID}"
    --train-override dataset.format=split_proteins
    --train-override "dataset.dataset_name=${RELEASE_ID}"
    --train-override dataset.download_if_missing=false
    --train-override dataset.num_classes=null
  )
elif [[ -n "${SUPPORT_THRESHOLD}" ]]; then
  cmd+=(--support-threshold "${SUPPORT_THRESHOLD}")
fi

if [[ "${DATASET_NAME}" == "cafa3" ]]; then
  cmd+=(--train-override dataset.go_obo_path=go.obo)
fi

if [[ -n "${GO_OBO_OVERRIDE:-}" ]]; then
  cmd+=(--go-obo "${GO_OBO_OVERRIDE}")
fi

if [[ -n "${IA_FILE:-}" ]]; then
  cmd+=(--ia-file "${IA_FILE}")
fi

cmd+=("$@")

exec "${cmd[@]}"
