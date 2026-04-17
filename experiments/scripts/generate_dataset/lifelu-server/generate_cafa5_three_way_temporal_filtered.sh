#!/bin/bash

set -euo pipefail

export PROFUSE_DATA_DIR="${PROFUSE_DATA_DIR:-$HOME/profuse/profuse_data}"

ROOT_DIR="${ROOT_DIR:-$HOME/profuse}"
BENCHMARKS_DIR="${BENCHMARKS_DIR:-$PROFUSE_DATA_DIR/benchmarks}"

DATASET_T0="${DATASET_T0:-cafa5_t0_filtered}"
DATASET_T1="${DATASET_T1:-cafa5_t1_filtered}"
DATASET_T2="${DATASET_T2:-cafa5_t2_filtered}"
SEED="${SEED:-42}"

THREE_WAY_OUT="${THREE_WAY_OUT:-$BENCHMARKS_DIR/cafa_t0_t1_t2_three_way_temporal_filtered}"

mkdir -p "$PROFUSE_DATA_DIR"

cd "$ROOT_DIR"
python -m pip install -U pip
pip install -e .

mkdir -p "$THREE_WAY_OUT"

profuse create-split three_way_temporal \
	--dataset "$DATASET_T0" \
	--dataset-2 "$DATASET_T1" \
	--dataset-3 "$DATASET_T2" \
	--seed "$SEED" \
	--output "$THREE_WAY_OUT"
