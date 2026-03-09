#!/usr/bin/env bash

# Orchestrates the existing PO2GO wrappers in this directory.
# Any extra args are forwarded to each wrapper.
# Also bootstraps required CAFA3 datasets inside $PROFUSE_DATA_DIR.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="${SCRIPT_DIR}"
if [[ ! -f "${BASE_DIR}/run_po2go_esm1b.sh" && -f "$(pwd)/run_po2go_esm1b.sh" ]]; then
  BASE_DIR="$(pwd)"
fi

REPO_ROOT="$(git -C "${BASE_DIR}" rev-parse --show-toplevel 2>/dev/null || true)"
if [[ -z "${REPO_ROOT}" ]]; then
  echo "ERROR: Could not locate repository root. Run from inside the profuse repo." >&2
  exit 1
fi
cd "${REPO_ROOT}"

if [[ -z "${PROFUSE_DATA_DIR:-}" ]]; then
  export PROFUSE_DATA_DIR="${HOME}/profuse_data"
fi
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${HOME}/.cache}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${XDG_CACHE_HOME}/matplotlib}"
mkdir -p "${XDG_CACHE_HOME}" "${MPLCONFIGDIR}"

if command -v profuse >/dev/null 2>&1; then
  PROFUSE_CMD=(profuse)
else
  if command -v python >/dev/null 2>&1; then
    PYTHON_BIN="python"
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
  else
    echo "ERROR: Required command not found: python or python3" >&2
    exit 1
  fi
  export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
  PROFUSE_CMD=("${PYTHON_BIN}" -m profuse.cli)
fi

run_step() {
  local name="$1"
  shift
  echo "========================================"
  echo "${name}"
  echo "Date: $(date)"
  echo "========================================"
  "$@"
}

CAFA3_DIR="${PROFUSE_DATA_DIR}/benchmarks/cafa3"
CAFA3_S50_DIR="${PROFUSE_DATA_DIR}/benchmarks/cafa3_s50"

if [[ ! -f "${CAFA3_DIR}/dataset.json" || ! -f "${CAFA3_DIR}/go.obo" ]]; then
  run_step "Prepare: download cafa3 benchmark" \
    "${PROFUSE_CMD[@]}" download-dataset --benchmark cafa3
fi

if [[ ! -f "${CAFA3_S50_DIR}/dataset.json" ]]; then
  run_step "Prepare: create cafa3_s50 dataset (support=50)" \
    "${PROFUSE_CMD[@]}" create-dataset \
      --name cafa3_s50 \
      --benchmark cafa3 \
      --support-threshold 50 \
      --output-dir "${PROFUSE_DATA_DIR}"
fi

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
