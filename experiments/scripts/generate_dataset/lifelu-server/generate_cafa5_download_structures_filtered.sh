#!/bin/bash

set -euo pipefail

export PROFUSE_DATA_DIR="${PROFUSE_DATA_DIR:-$HOME/profuse/profuse_data}"

ROOT_DIR="${ROOT_DIR:-$HOME/profuse}"
BENCHMARKS_DIR="${BENCHMARKS_DIR:-$PROFUSE_DATA_DIR/benchmarks}"

THREE_WAY_OUT="${THREE_WAY_OUT:-$BENCHMARKS_DIR/cafa_t0_t1_t2_three_way_temporal_filtered}"
DOWNLOAD_WORKERS="${DOWNLOAD_WORKERS:-16}"
AFDB_VERSION="${AFDB_VERSION:-6}"

mkdir -p "$PROFUSE_DATA_DIR"

cd "$ROOT_DIR"
python -m pip install -U pip
pip install -e .

if [[ ! -d "$THREE_WAY_OUT" ]]; then
	echo "[ERROR] Missing split directory: $THREE_WAY_OUT" >&2
	echo "[ERROR] Run generate_cafa5_three_way_temporal_filtered.sh first." >&2
	exit 1
fi

profuse download-dataset \
	--dataset-file "$THREE_WAY_OUT" \
	--download-structures \
	--structure-source afdb \
	--structure-format cif \
	--afdb-version "$AFDB_VERSION" \
	--max-workers "$DOWNLOAD_WORKERS" \
	--output-dir "$THREE_WAY_OUT"
