#!/usr/bin/env bash
# Stratify the three-way temporal test proteins into NK/LK similarity buckets
# (sequence identity and TM-score to the training proteins). Needs the split
# and its structures (cafa5_three_way_temporal.sh, cafa5_download_structures.sh).
#
#   [FILTERED=1] [DATA_DIR=<dir>] bash experiments/scripts/generate_dataset/cafa5_temporal_similarity_stratified.sh
#
# Environment: THREE_WAY_OUT, STRATIFIED_OUT (default
# $DATA_DIR/benchmarks/cafa_t0_t1_t2_temporal_similarity_stratified<suffix>),
# STRUCTURES_SOURCE_DIR (default $THREE_WAY_OUT/structures), NUM_WORKERS (8), SEED (42).

set -euo pipefail
# shellcheck source=common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

THREE_WAY_OUT="${THREE_WAY_OUT:-${BENCHMARKS_DIR}/cafa_t0_t1_t2_three_way_temporal${SUFFIX}}"
STRATIFIED_OUT="${STRATIFIED_OUT:-${BENCHMARKS_DIR}/cafa_t0_t1_t2_temporal_similarity_stratified${SUFFIX}}"
STRUCTURES_SOURCE_DIR="${STRUCTURES_SOURCE_DIR:-${THREE_WAY_OUT}/structures}"
NUM_WORKERS="${NUM_WORKERS:-8}"
SEED="${SEED:-42}"

require_dir "${THREE_WAY_OUT}" "Run cafa5_three_way_temporal.sh (FILTERED=${FILTERED}) first."
require_dir "${STRUCTURES_SOURCE_DIR}" \
  "Run cafa5_download_structures.sh (FILTERED=${FILTERED}) first or set STRUCTURES_SOURCE_DIR."

run_cmd mkdir -p "${STRATIFIED_OUT}"

run_cmd "${PROFUSE_CMD[@]}" create-split temporal_similarity_stratified \
  --dataset "${THREE_WAY_OUT}" \
  --structures-dir "${STRUCTURES_SOURCE_DIR}" \
  --num-workers "${NUM_WORKERS}" \
  --seed "${SEED}" \
  --output "${STRATIFIED_OUT}"
