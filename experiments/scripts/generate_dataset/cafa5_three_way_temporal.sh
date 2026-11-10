#!/usr/bin/env bash
# Create the three-way temporal split of the CAFA5 temporal datasets
# (run cafa5_temporal.sh first).
#
#   [FILTERED=1] [DATA_DIR=<dir>] bash experiments/scripts/generate_dataset/cafa5_three_way_temporal.sh
#
# Environment: DATASET_T0/T1/T2 (default cafa5_t0<suffix>, ...), SEED (42),
# THREE_WAY_OUT (default $DATA_DIR/benchmarks/cafa_t0_t1_t2_three_way_temporal<suffix>).

set -euo pipefail
# shellcheck source=common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

DATASET_T0="${DATASET_T0:-cafa5_t0${SUFFIX}}"
DATASET_T1="${DATASET_T1:-cafa5_t1${SUFFIX}}"
DATASET_T2="${DATASET_T2:-cafa5_t2${SUFFIX}}"
SEED="${SEED:-42}"
THREE_WAY_OUT="${THREE_WAY_OUT:-${BENCHMARKS_DIR}/cafa_t0_t1_t2_three_way_temporal${SUFFIX}}"

run_cmd mkdir -p "${THREE_WAY_OUT}"

run_cmd "${PROFUSE_CMD[@]}" create-split three_way_temporal \
  --dataset "${DATASET_T0}" \
  --dataset-2 "${DATASET_T1}" \
  --dataset-3 "${DATASET_T2}" \
  --seed "${SEED}" \
  --output "${THREE_WAY_OUT}"
