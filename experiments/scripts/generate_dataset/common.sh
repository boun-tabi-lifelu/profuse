#!/usr/bin/env bash
# Shared settings of the dataset generation steps in this directory.
#
# Environment:
#   DATA_DIR   data root the datasets are written to; exported as PROFUSE_DATA_DIR
#              (default: $PROFUSE_DATA_DIR, else <repository>/data)
#   FILTERED   1: the CAFA5 datasets built with --filter-cafa5 (names end in
#              _filtered); 0 (default): without the filter
#   DRY_RUN    1: print the commands instead of running them
#   PYTHON_BIN default: python
# shellcheck shell=bash

GEN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../lib/common.sh
source "${GEN_DIR}/../lib/common.sh"

DATA_DIR="${DATA_DIR:-${PROFUSE_DATA_DIR:-${REPO_ROOT}/data}}"
export PROFUSE_DATA_DIR="${DATA_DIR}"
BENCHMARKS_DIR="${BENCHMARKS_DIR:-${DATA_DIR}/benchmarks}"

FILTERED="${FILTERED:-0}"
case "${FILTERED}" in
  0) SUFFIX="" ;;
  1) SUFFIX="_filtered" ;;
  *) die "FILTERED must be 0 or 1, got: ${FILTERED}" ;;
esac

PYTHON_BIN="$(resolve_python_cmd)"
if command -v profuse >/dev/null 2>&1; then
  PROFUSE_CMD=(profuse)
else
  PROFUSE_CMD=("${PYTHON_BIN}" -m profuse.cli)
fi

# Fail on a missing input directory unless DRY_RUN=1.
require_dir() {
  [[ "${DRY_RUN:-0}" == "1" || -d "$1" ]] || die "Missing directory: $1. $2"
}

ensure_repo_root
if [[ "${DRY_RUN:-0}" != "1" ]]; then
  mkdir -p "${DATA_DIR}"
fi
