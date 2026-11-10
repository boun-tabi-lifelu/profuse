#!/usr/bin/env bash

# StructGNN (One-hot) on PDBch with the settings of the reported runs
# (experiments/paper_reproduction.md, Section 3.9; guide: experiments/pdbch.md):
# model=structgnn (three-layer GAT on the 10 A C-alpha contact map, one-hot
# residues), AdamW lr 1e-3 (weight decay 0), BCE, batch 32, <= 100 epochs,
# early stopping on the validation loss with patience 10. PDBCH_DIR has no
# go-basic.obo, so labels are not propagated at load time (the training log
# shows "go_obo_path exists: False").
#
# Trains each aspect, which writes its test predictions, then scores them with
# `profuse benchmark run pdbch` unless --skip-benchmark is given. The paper's
# PDBch scoring is experiments/paper_reproduction.md, Section 5.
#
#   SEED=1 bash experiments/scripts/structgnn/run_structgnn_onehot_pdbch.sh
#   SEED=2 ASPECTS=BPO bash experiments/scripts/structgnn/run_structgnn_onehot_pdbch.sh --skip-benchmark
#   bash experiments/scripts/structgnn/run_structgnn_onehot_pdbch.sh --dry-run   # print the commands only
#
# Environment: SEED (default 1); ASPECTS (default "MFO BPO CCO"); PDBCH_DIR
# (default data/benchmarks_dep/PDBch); PYTHON_BIN (default python). Runner
# options (--dry-run, --skip-benchmark, --benchmark-cpus N, --train-override
# k=v, ...) are passed to run/train_and_benchmark_splits.sh. Select the GPU
# with CUDA_VISIBLE_DEVICES.
# Writes models/pdbch/<ASPECT>/structgnn_onehot_pdbch_s<SEED>_<aspect>/
# (checkpoint, label map) and the test predictions
# predictions/pdbch/structgnn_onehot/predictions_<ASPECT>_structgnn_onehot_pdbch_s<SEED>_<aspect>.csv.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNNER="${SCRIPT_DIR}/../run/train_and_benchmark_splits.sh"

SEED="${SEED:-1}"
PDBCH_DIR="${PDBCH_DIR:-data/benchmarks_dep/PDBch}"
EXP_PREFIX="structgnn_onehot_pdbch_s${SEED}"

exec "${RUNNER}" \
  --model structgnn \
  --dataset pdb \
  --benchmark-task pdbch \
  --benchmark-id pdbch \
  --run-tag structgnn_onehot \
  --exp-prefix "${EXP_PREFIX}" \
  --max-epochs 100 \
  --batch-size 32 \
  --train-override "dataset.source=${PDBCH_DIR}" \
  --train-override "seed=${SEED}" \
  --train-override-mfo "dataset.label_map_path=models/pdbch/MFO/${EXP_PREFIX}_mfo/label_map_MFO.json" \
  --train-override-bpo "dataset.label_map_path=models/pdbch/BPO/${EXP_PREFIX}_bpo/label_map_BPO.json" \
  --train-override-cco "dataset.label_map_path=models/pdbch/CCO/${EXP_PREFIX}_cco/label_map_CCO.json" \
  --train-override-bpo dataset.num_classes=1943 \
  --train-override-cco dataset.num_classes=320 \
  "$@"
