#!/usr/bin/env bash

# Shared helpers for experiment scripts.
# shellcheck shell=bash

set -euo pipefail

COMMON_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${COMMON_DIR}/../../.." && pwd)"

log() {
  printf '[%s] %s\n' "$(date +'%F %T')" "$*"
}

die() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 1
}

require_cmd() {
  command -v "$1" >/dev/null 2>&1 || die "Required command not found: $1"
}

resolve_python_cmd() {
  if [[ -n "${PYTHON_BIN:-}" ]]; then
    require_cmd "${PYTHON_BIN}"
    echo "${PYTHON_BIN}"
    return 0
  fi

  if command -v python >/dev/null 2>&1; then
    echo "python"
    return 0
  fi

  if command -v python3 >/dev/null 2>&1; then
    echo "python3"
    return 0
  fi

  die "Required command not found: python or python3"
}

ensure_repo_root() {
  cd "${REPO_ROOT}"
}

ensure_profuse_data_dir() {
  if [[ -z "${PROFUSE_DATA_DIR:-}" ]]; then
    export PROFUSE_DATA_DIR="${REPO_ROOT}/data"
    log "PROFUSE_DATA_DIR not set. Defaulting to ${PROFUSE_DATA_DIR}"
  fi
}

run_cmd() {
  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    printf 'DRY_RUN: ' >&2
    printf '%q ' "$@" >&2
    printf '\n' >&2
    return 0
  fi
  "$@"
}

aspect_to_dir() {
  case "$1" in
    MFO) echo "mfo" ;;
    BPO) echo "bpo" ;;
    CCO) echo "cco" ;;
    *) die "Unsupported aspect: $1" ;;
  esac
}
