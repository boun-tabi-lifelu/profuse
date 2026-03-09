#!/usr/bin/env bash

# Orchestrates the existing PO2GO wrappers in this directory.
# Any extra args are forwarded to each wrapper.

set -euo pipefail

export PROFUSE_DATA_DIR=/users/omer.ornek/profuse_data
export XDG_CACHE_HOME=/users/omer.ornek/.cache
export PYTHONNOUSERSITE=1
unset PYTHONPATH

PY=~/profuse/.venv/bin/python

mkdir -p "$(dirname "${SLURM_JOB_OUTPUT:-logs/dummy.log}")" "$PROFUSE_DATA_DIR" "$XDG_CACHE_HOME"

cd ~/profuse

"$PY" -m pip install -U pip
"$PY" -m pip install -e .
"$PY" -m profuse.cli download-dataset --benchmark cafa3
if [[ ! -f "${PROFUSE_DATA_DIR}/benchmarks/cafa3_s50/dataset.json" ]]; then
  "$PY" -m profuse.cli create-dataset --name cafa3_s50 --benchmark cafa3 --support-threshold 50 --output-dir /users/omer.ornek/profuse_data
fi


BASE_DIR="${PWD}/experiments/scripts/po2go/lifelu/cafa3"

run_step() {
  local name="$1"
  shift
  echo "========================================"
  echo "${name}"
  echo "Date: $(date)"
  echo "========================================"
  "$@"
}

EXTRA_ARGS=("$@")

run_step "Step 1/4: PO2GO precomputed (ESM1b, s50)" \
  bash "${BASE_DIR}/run_po2go_esm1b.sh" "${EXTRA_ARGS[@]}"

run_step "Step 2/4: PO2GO onehot (s50)" \
  bash "${BASE_DIR}/run_po2go_onehot_s50.sh" "${EXTRA_ARGS[@]}"

run_step "Step 3/4: PO2GO pretrained (s50)" \
  bash "${BASE_DIR}/run_po2go_pretrained_s50.sh" "${EXTRA_ARGS[@]}"

run_step "Step 4/4: PO2GO transformer (s50)" \
  bash "${BASE_DIR}/run_po2go_transformer_s50.sh" "${EXTRA_ARGS[@]}"

echo "========================================"
echo "PO2GO orchestrator completed"
echo "Date: $(date)"
echo "========================================"
