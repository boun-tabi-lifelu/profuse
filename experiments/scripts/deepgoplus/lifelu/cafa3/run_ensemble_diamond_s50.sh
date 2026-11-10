#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNNER="${SCRIPT_DIR}/../../../run/ensemble_and_benchmark_splits.sh"

exec "${RUNNER}" \
  --dataset cafa3 \
  --benchmark-task cafa3 \
  --benchmark-id cafa3 \
  --run-tag deepgoplus_diamond_ensemble_s50 \
  --exp-prefix deepgoplus_s50_diamond_ensemble_cafa3 \
  --ensemble-members-prefix cafa3_deepgoplus_diamond_s50 \
  --ensemble-override +dataset.support_threshold=50 \
  "$@"
