#!/bin/bash

set -euo pipefail

export PROFUSE_DATA_DIR="${PROFUSE_DATA_DIR:-$HOME/profuse/profuse_data}"

ROOT_DIR="${ROOT_DIR:-$HOME/profuse}"
BENCHMARKS_DIR="${BENCHMARKS_DIR:-$PROFUSE_DATA_DIR/benchmarks}"

THREE_WAY_OUT="${THREE_WAY_OUT:-$BENCHMARKS_DIR/cafa_t0_t1_t2_three_way_temporal_filtered}"
STRATIFIED_OUT="${STRATIFIED_OUT:-$BENCHMARKS_DIR/cafa_t0_t1_t2_temporal_similarity_stratified_filtered}"
STRUCTURES_SOURCE_DIR="${STRUCTURES_SOURCE_DIR:-$THREE_WAY_OUT/structures}"
NUM_WORKERS="${NUM_WORKERS:-8}"
SEED="${SEED:-42}"

mkdir -p "$PROFUSE_DATA_DIR"

cd "$ROOT_DIR"
python -m pip install -U pip
pip install -e .

if [[ ! -d "$THREE_WAY_OUT" ]]; then
	echo "[ERROR] Missing split directory: $THREE_WAY_OUT" >&2
	echo "[ERROR] Run generate_cafa5_three_way_temporal_filtered.sh first." >&2
	exit 1
fi

if [[ ! -d "$STRUCTURES_SOURCE_DIR" ]]; then
	echo "[ERROR] Missing structures directory: $STRUCTURES_SOURCE_DIR" >&2
	echo "[ERROR] Run generate_cafa5_download_structures_filtered.sh first" >&2
	echo "        or set STRUCTURES_SOURCE_DIR to an existing structures folder." >&2
	exit 1
fi

mkdir -p "$STRATIFIED_OUT"

profuse create-split temporal_similarity_stratified \
	--dataset "$THREE_WAY_OUT" \
	--structures-dir "$STRUCTURES_SOURCE_DIR" \
	--num-workers "$NUM_WORKERS" \
	--seed "$SEED" \
	--output "$STRATIFIED_OUT"
