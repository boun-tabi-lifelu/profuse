#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "[STEP 1/3] Create three-way temporal split"
bash "$SCRIPT_DIR/generate_cafa5_three_way_temporal.sh"

echo "[STEP 2/3] Download AFDB structures"
bash "$SCRIPT_DIR/generate_cafa5_download_structures.sh"

echo "[STEP 3/3] Create temporal similarity stratified NK/LK buckets"
bash "$SCRIPT_DIR/generate_cafa5_temporal_similarity_stratified.sh"

echo "[DONE] CAFA5 NK bucket generation completed"
