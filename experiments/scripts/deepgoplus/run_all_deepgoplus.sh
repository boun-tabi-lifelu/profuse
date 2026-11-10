#!/usr/bin/env bash

# Run the full CAFA3 DeepGOPlus baseline/ensemble pipeline. Arguments (e.g.
# --dry-run) are passed to every step.
#
#   bash experiments/scripts/deepgoplus/run_all_deepgoplus.sh [--dry-run]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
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
  bash "${SCRIPT_DIR}/run_deepgoplus.sh" cafa3 deepgoplus_vanilla "${EXTRA_ARGS[@]}"

run_step "Step 2/6: DeepGOPlus support-threshold=50" \
  bash "${SCRIPT_DIR}/run_deepgoplus.sh" cafa3 deepgoplus_s50 50 "${EXTRA_ARGS[@]}"

run_step "Step 3/6: MMseqs2 baseline" \
  bash "${SCRIPTS_ROOT}/mmseqs2/cafa3/run_mmseqs2_baseline.sh" "${EXTRA_ARGS[@]}"

run_step "Step 4/6: Diamond baseline" \
  bash "${SCRIPTS_ROOT}/diamond/cafa3/run_diamond_baseline.sh" "${EXTRA_ARGS[@]}"

run_step "Step 5/6: DeepGOPlus + MMseqs2 ensemble" \
  bash "${SCRIPT_DIR}/run_deepgoplus_ensemble.sh" mmseqs2 "${EXTRA_ARGS[@]}"

run_step "Step 6/6: DeepGOPlus + Diamond ensemble" \
  bash "${SCRIPT_DIR}/run_deepgoplus_ensemble.sh" diamond "${EXTRA_ARGS[@]}"

echo "========================================"
echo "CAFA3 DeepGOPlus pipeline completed"
echo "Date: $(date)"
echo "========================================"
