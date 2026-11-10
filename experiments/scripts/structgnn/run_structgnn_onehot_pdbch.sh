#!/usr/bin/env bash

# StructGNN (One-hot) on PDBch: train MFO/BPO/CCO and benchmark each aspect.
# Settings of the reported runs (experiments/paper_reproduction.md, Section 3.9):
# model=structgnn (10 A contact map), batch 32, <= 100 epochs, GO 2019-11-01.
#
#   SEED=1 bash experiments/scripts/structgnn/run_structgnn_onehot_pdbch.sh [runner options]
#
# Environment: SEED (default 1), PDBCH_DIR (default data/benchmarks_dep/PDBch,
# PDBch without go-basic.obo, so labels are not propagated at load time).
# Runner options (e.g. --dry-run, --benchmark-cpus 16) are passed to
# run/train_and_benchmark_splits.sh.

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
