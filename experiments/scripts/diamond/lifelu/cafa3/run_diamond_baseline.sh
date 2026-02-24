#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNNER="${SCRIPT_DIR}/../../../run/baseline_and_benchmark_splits.sh"

exec "${RUNNER}" \
  --baseline-type diamond \
  --dataset-name cafa3 \
  --benchmark-task cafa3 \
  --benchmark-id cafa3 \
  --run-tag diamond \
  --scoring-scheme bitscore \
  "$@"
