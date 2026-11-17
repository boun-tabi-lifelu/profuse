#!/usr/bin/env bash
# Build the CAFA5 NK/LK similarity buckets: three-way temporal split, AFDB
# structures, temporal similarity stratification (needs cafa5_temporal.sh).
#
#   [FILTERED=1] [DATA_DIR=<dir>] bash experiments/scripts/generate_dataset/cafa5_nk_buckets.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
label=""
[[ "${FILTERED:-0}" == "1" ]] && label=" (filtered)"

echo "[STEP 1/3] Create three-way temporal split${label}"
bash "${SCRIPT_DIR}/cafa5_three_way_temporal.sh"

echo "[STEP 2/3] Download AFDB structures${label}"
bash "${SCRIPT_DIR}/cafa5_download_structures.sh"

echo "[STEP 3/3] Create temporal similarity stratified NK/LK buckets${label}"
bash "${SCRIPT_DIR}/cafa5_temporal_similarity_stratified.sh"

echo "[DONE] CAFA5${label} NK bucket generation completed"
