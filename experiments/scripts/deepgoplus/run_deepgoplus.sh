#!/usr/bin/env bash

# Wrapper: run DeepGOPlus training + benchmark consistently across MFO/BPO/CCO.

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

if [[ -n "${SUPPORT_THRESHOLD}" ]]; then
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
