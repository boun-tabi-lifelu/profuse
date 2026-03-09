#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNNER="${SCRIPT_DIR}/../../../run/train_and_benchmark_splits.sh"
DATA_ROOT="${PROFUSE_DATA_DIR:-${HOME}/profuse_data}"

exec bash "${RUNNER}" \
  --model po2go_transformer \
  --dataset cafa3 \
  --benchmark-task cafa3 \
  --benchmark-id cafa3 \
  --run-tag po2go_transformer_s50 \
  --exp-prefix po2go_transformer_cafa3_bce_s50 \
  --support-threshold 50 \
  --train-override "dataset.go_obo_path=${DATA_ROOT}/benchmarks/cafa3/go.obo" \
  "$@"
