#!/usr/bin/env bash

# StructGNN (ESM) on PDBch: train MFO/BPO/CCO and benchmark each aspect.
# Settings of the reported runs (experiments/paper_reproduction.md, Section 3.9):
# model=structgnn_esm (10 A contact map, ESM-1b residues from
# data/embeddings/pdb_esm1b/memmap, read in 8 dataloader workers), batch 32,
# <= 100 epochs, GO 2019-11-01. Build the residue store first (embed_pdb_esm.sh
# and experiments/paper_reproduction.md, Section 2).
#
#   SEED=1 bash experiments/scripts/structgnn/run_structgnn_esm_pdbch.sh [runner options]
#
# Environment: SEED (default 1), PDBCH_DIR (default data/benchmarks_dep/PDBch),
# NUM_WORKERS (default 8). Runner options (e.g. --dry-run) are passed to
# run/train_and_benchmark_splits.sh.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNNER="${SCRIPT_DIR}/../run/train_and_benchmark_splits.sh"

SEED="${SEED:-1}"
PDBCH_DIR="${PDBCH_DIR:-data/benchmarks_dep/PDBch}"
NUM_WORKERS="${NUM_WORKERS:-8}"
EXP_PREFIX="structgnn_esm_pdbch_s${SEED}"

exec "${RUNNER}" \
  --model structgnn_esm \
  --dataset pdb \
  --benchmark-task pdbch \
  --benchmark-id pdbch \
  --run-tag structgnn_esm \
  --exp-prefix "${EXP_PREFIX}" \
  --max-epochs 100 \
  --batch-size 32 \
  --train-override "dataset.source=${PDBCH_DIR}" \
  --train-override "seed=${SEED}" \
  --train-override +dataset.featurize_in_dataloader=true \
  --train-override "dataset.num_workers=${NUM_WORKERS}" \
  --train-override-mfo "dataset.label_map_path=models/pdbch/MFO/${EXP_PREFIX}_mfo/label_map_MFO.json" \
  --train-override-bpo "dataset.label_map_path=models/pdbch/BPO/${EXP_PREFIX}_bpo/label_map_BPO.json" \
  --train-override-cco "dataset.label_map_path=models/pdbch/CCO/${EXP_PREFIX}_cco/label_map_CCO.json" \
  --train-override-bpo dataset.num_classes=1943 \
  --train-override-cco dataset.num_classes=320 \
  "$@"
