#!/usr/bin/env bash

# Run the full CAFA3 DeepGOPlus baseline/ensemble pipeline.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
EXTRA_ARGS=("$@")

run_step() {
  local name="$1"
  shift
  echo "========================================"
  echo "${name}"
  echo "Date: $(date)"
  echo "========================================"
  "$@"
}

run_step "Step 1/6: DeepGOPlus vanilla" \
  "${SCRIPT_DIR}/run_deepgoplus_vanilla.sh" "${EXTRA_ARGS[@]}"

run_step "Step 2/6: DeepGOPlus support-threshold=50" \
  "${SCRIPT_DIR}/run_deepgoplus_s50.sh" "${EXTRA_ARGS[@]}"

run_step "Step 3/6: MMseqs2 baseline" \
  "${SCRIPTS_ROOT}/mmseqs2/lifelu-server/cafa3/run_mmseqs2_baseline.sh" "${EXTRA_ARGS[@]}"

run_step "Step 4/6: Diamond baseline" \
  "${SCRIPTS_ROOT}/diamond/lifelu/cafa3/run_diamond_baseline.sh" "${EXTRA_ARGS[@]}"

run_step "Step 5/6: DeepGOPlus + MMseqs2 ensemble" \
  "${SCRIPT_DIR}/run_ensemble_mmseqs2.sh" "${EXTRA_ARGS[@]}"

run_step "Step 6/6: DeepGOPlus + Diamond ensemble" \
  "${SCRIPT_DIR}/run_ensemble_diamond.sh" "${EXTRA_ARGS[@]}"

echo "========================================"
echo "CAFA3 DeepGOPlus pipeline completed"
echo "Date: $(date)"
echo "========================================"
