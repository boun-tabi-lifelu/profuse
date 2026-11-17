#!/usr/bin/env bash
# One StructGNN run on PDBch with the original, unpropagated labels: PDBCH_DIR has no go-basic.obo, so the loader does
# not propagate (the log shows "go_obo_path exists: False").
# usage: GPU=1 train.sh <onehot|esm1b> <MFO|BPO|CCO> <seed>
set -uo pipefail
ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel); cd "$ROOT"
PDBCH_DIR=${PDBCH_DIR:-$ROOT/data/benchmarks_dep/PDBch}
OUT=${STRUCTGNN_OUT:-$ROOT/outputs/structgnn_pdbch}; mkdir -p "$OUT/logs"
export PROFUSE_DATA_DIR=${PROFUSE_DATA_DIR:-$ROOT/data} CUDA_VISIBLE_DEVICES=${GPU:-0}
# torch uses every core by default, which oversubscribes the CPU with several runs per GPU
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
kind=$1; A=$2; S=$3
case $kind in
  onehot) MODEL=structgnn; TAG=structgnn_onehot; EXTRA=() ;;
  # ESM-1b features read in 8 DataLoader workers: ~6 it/s instead of 0.35-0.7 it/s in the main process
  esm1b)  MODEL=structgnn_esm; TAG=structgnn_esm1b; EXTRA=(+dataset.featurize_in_dataloader=true dataset.num_workers=8) ;;
  *) echo "usage: train.sh <onehot|esm1b> <MFO|BPO|CCO> <seed>"; exit 2 ;;
esac
case $A in BPO) EXTRA+=(dataset.num_classes=1943) ;; CCO) EXTRA+=(dataset.num_classes=320) ;; esac
EXP=${TAG}_pdbch_${A,,}_s$S
RUN=$ROOT/models/pdbch/$A/$EXP
"${PY:-python}" profuse/train.py model=$MODEL dataset=pdb dataset.aspect=$A "dataset.source=$PDBCH_DIR" \
  exp_name=$EXP seed=$S trainer.max_epochs=100 trainer.accelerator=auto dataset.batch_size=32 logger.offline=True \
  output_dir=$ROOT/predictions/pdbch/$TAG dataset.label_map_path=$RUN/label_map_$A.json hydra.run.dir=$RUN \
  "${EXTRA[@]}" > "$OUT/logs/$EXP.out" 2>&1
rc=$?
# Missing residue embeddings do not fail training: the store returns empty tensors and
# InjectNodeFeatures fills those nodes with zeros. Fail the run so it is not mistaken for an
# ESM-1b result (e.g. when the memmap index was not re-keyed to uids, every id is missing).
if grep -q 'ids missing from index' "$OUT/logs/$EXP.out"; then
  echo "ERROR $EXP: residue embeddings missing for some ids (trained on zero features); see README (ESM-1b memmap)" >&2
  [ "$rc" -eq 0 ] && rc=3
fi
exit $rc
