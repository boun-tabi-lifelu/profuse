#!/usr/bin/env bash

# StructGNN (ESM) on PDBch with the settings of the reported runs
# (experiments/paper_reproduction.md, StructGNN; guide: experiments/pdbch.md):
# model=structgnn_esm (three-layer GAT on the 10 A C-alpha contact map, ESM-1b
# residue embeddings as node features, read in 8 dataloader workers), AdamW lr
# 1e-3 (weight decay 0), BCE, batch 32, <= 100 epochs, early stopping on the
# validation loss with patience 10. PDBCH_DIR has no go-basic.obo, so labels
# are not propagated at load time. Build the uid-keyed residue memmap first
# (experiments/pdbch.md, ESM-1b residue embeddings): without it the loader finds no embedding
# and trains on zero features (look for "ids missing from index" in the log).
#
# Trains each aspect, which writes its test predictions, then scores them with
# `profuse benchmark run pdbch` unless --skip-benchmark is given. The paper's
# PDBch scoring is in experiments/paper_reproduction.md, Evaluation.
#
#   SEED=1 bash experiments/scripts/structgnn/run_structgnn_esm_pdbch.sh
#   SEED=2 ASPECTS=BPO bash experiments/scripts/structgnn/run_structgnn_esm_pdbch.sh --skip-benchmark
#   bash experiments/scripts/structgnn/run_structgnn_esm_pdbch.sh --dry-run   # print the commands only
#
# Environment: SEED (default 1); ASPECTS (default "MFO BPO CCO"); PDBCH_DIR
# (default data/benchmarks/pdbch); ESM_STORE, the uid-keyed ESM-1b residue
# memmap (default data/embeddings/pdb_esm1b/memmap; a local copy reads faster);
# NUM_WORKERS (default 8); LOG_DIR (default logs/pdbch; the run's output is
# also written there); PYTHON_BIN (default python). Runner options
# (--dry-run, --skip-benchmark, --benchmark-cpus N, --train-override k=v, ...)
# are passed to run/train_and_benchmark_splits.sh. Select the GPU with
# CUDA_VISIBLE_DEVICES.
# Writes models/pdbch/<ASPECT>/structgnn_esm_pdbch_s<SEED>_<aspect>/
# (checkpoint, label map) and the test predictions
# predictions/pdbch/structgnn_esm/predictions_<ASPECT>_structgnn_esm_pdbch_s<SEED>_<aspect>.csv.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNNER="${SCRIPT_DIR}/../run/train_and_benchmark_splits.sh"

SEED="${SEED:-1}"
PDBCH_DIR="${PDBCH_DIR:-data/benchmarks/pdbch}"
ESM_STORE="${ESM_STORE:-data/embeddings/pdb_esm1b/memmap}"
NUM_WORKERS="${NUM_WORKERS:-8}"
EXP_PREFIX="structgnn_esm_pdbch_s${SEED}"

ARGS=(
  --model structgnn_esm
  --dataset pdb
  --benchmark-task pdbch
  --benchmark-id pdbch
  --run-tag structgnn_esm
  --exp-prefix "${EXP_PREFIX}"
  --max-epochs 100
  --batch-size 32
  --train-override "dataset.source=${PDBCH_DIR}"
  --train-override "seed=${SEED}"
  --train-override "model.featuriser.cfg.precomputed_cfg.cache_dir=${ESM_STORE}"
  --train-override +dataset.featurize_in_dataloader=true
  --train-override "dataset.num_workers=${NUM_WORKERS}"
  --train-override-mfo "dataset.label_map_path=models/pdbch/MFO/${EXP_PREFIX}_mfo/label_map_MFO.json"
  --train-override-bpo "dataset.label_map_path=models/pdbch/BPO/${EXP_PREFIX}_bpo/label_map_BPO.json"
  --train-override-cco "dataset.label_map_path=models/pdbch/CCO/${EXP_PREFIX}_cco/label_map_CCO.json"
  --train-override-bpo dataset.num_classes=1943
  --train-override-cco dataset.num_classes=320
)

# A dry run only prints the commands.
for arg in "$@"; do
  if [[ "${arg}" == "--dry-run" ]]; then exec "${RUNNER}" "${ARGS[@]}" "$@"; fi
done

# Missing residue embeddings do not fail training: the store returns empty
# tensors and those nodes get zero features. Fail the run instead, so that it
# is not mistaken for an ESM-1b result (e.g. when the memmap index was not
# re-keyed to chain ids, every id is missing).
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
LOG_DIR="${LOG_DIR:-${REPO_ROOT}/logs/pdbch}"
mkdir -p "${LOG_DIR}"
LOG="${LOG_DIR}/${EXP_PREFIX}_$(date +%Y%m%d_%H%M%S).log"
set +e
"${RUNNER}" "${ARGS[@]}" "$@" 2>&1 | tee "${LOG}"
rc=${PIPESTATUS[0]}
set -e
if grep -q 'ids missing from index' "${LOG}"; then
  echo "ERROR ${EXP_PREFIX}: residue embeddings missing for some ids (trained on zero features);" \
       "re-key the memmap index (experiments/pdbch.md, ESM-1b residue embeddings). Log: ${LOG}" >&2
  [[ "${rc}" -eq 0 ]] && rc=3
fi
exit "${rc}"
