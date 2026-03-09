#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNNER="${SCRIPT_DIR}/../../../run/train_and_benchmark_splits.sh"
DATA_ROOT="${PROFUSE_DATA_DIR:-${HOME}/profuse_data}"

exec bash "${RUNNER}" \
  --model po2go_precomputed \
  --dataset cafa3_s50 \
  --benchmark-task "${DATA_ROOT}/benchmarks/cafa3_s50" \
  --benchmark-id cafa3 \
  --run-tag po2go_precomputed_s50 \
  --exp-prefix po2go_precomputed_cafa3_bce_s50 \
  --max-epochs 50 \
  --go-obo "${DATA_ROOT}/benchmarks/cafa3/go.obo" \
  --ia-file "${DATA_ROOT}/benchmarks/cafa3/IA_computed.txt" \
  --train-override "dataset.go_obo_path=${DATA_ROOT}/benchmarks/cafa3/go.obo" \
  "$@"
