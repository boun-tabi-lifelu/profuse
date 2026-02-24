#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNNER="${SCRIPT_DIR}/../../../run/train_and_benchmark_splits.sh"

exec "${RUNNER}" \
  --model deepgoplus \
  --dataset cafa3 \
  --benchmark-task cafa3 \
  --benchmark-id cafa3 \
  --run-tag deepgoplus_s50 \
  --exp-prefix deepgoplus_onehot_cafa3_bce_s50 \
  --support-threshold 50 \
  --train-override dataset.go_obo_path=go.obo \
  "$@"
