#!/usr/bin/env bash

# The CAFA3 DeepGOPlus pipeline: ProteinCNN (one-hot, without threshold and
# with support threshold 50), the MMseqs2 and DIAMOND baselines, and the
# ProteinCNN + MMseqs2 and ProteinCNN + DIAMOND combinations (without
# threshold). Arguments (e.g. --dry-run) are passed to every step.
#
#   bash experiments/scripts/deepgoplus/run_deepgoplus_cafa3_pipeline.sh [--dry-run]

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

run_step "Step 1/6: ProteinCNN (one-hot)" \
  bash "${SCRIPTS_ROOT}/proteincnn/run_proteincnn_onehot.sh" cafa3 deepgoplus_vanilla "${EXTRA_ARGS[@]}"

run_step "Step 2/6: ProteinCNN (one-hot), support threshold 50" \
  bash "${SCRIPTS_ROOT}/proteincnn/run_proteincnn_onehot.sh" cafa3 deepgoplus_s50 50 "${EXTRA_ARGS[@]}"

run_step "Step 3/6: MMseqs2 baseline" \
  bash "${SCRIPTS_ROOT}/mmseqs2/run_mmseqs2_cafa3.sh" "${EXTRA_ARGS[@]}"

run_step "Step 4/6: Diamond baseline" \
  bash "${SCRIPTS_ROOT}/diamond/run_diamond_cafa3.sh" "${EXTRA_ARGS[@]}"

run_step "Step 5/6: DeepGOPlus (ProteinCNN + MMseqs2)" \
  bash "${SCRIPT_DIR}/run_deepgoplus_cafa3.sh" mmseqs2 "${EXTRA_ARGS[@]}"

run_step "Step 6/6: DeepGOPlus (ProteinCNN + DIAMOND)" \
  bash "${SCRIPT_DIR}/run_deepgoplus_cafa3.sh" diamond "${EXTRA_ARGS[@]}"

echo "========================================"
echo "CAFA3 DeepGOPlus pipeline completed"
echo "Date: $(date)"
echo "========================================"
