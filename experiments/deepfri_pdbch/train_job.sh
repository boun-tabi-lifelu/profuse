#!/usr/bin/env bash
# One DeepFRI (StructGNN) training run on PDBch with the original, unpropagated labels: PDBCH_DIR has no go-basic.obo
# beside it, so the loader does not propagate (the run log shows "go_obo_path exists: False").
# usage: GPU=1 train_job.sh <struct|esm1b> <MFO|BPO|CCO> <seed>
# Writes models/pdbch/<A>/<exp>, predictions/pdbch/<tag>/predictions_<A>_<exp>.csv, $OUT/logs/<exp>.out, $OUT/status.txt.
set -uo pipefail
source "$(dirname "$0")/env.sh"
cd "$ROOT"
# Default torch threads use every core; with several runs per GPU that oversubscribes the CPU.
export CUDA_VISIBLE_DEVICES=${GPU:-0} OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${OMP_NUM_THREADS:-8}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
kind=$1; A=$2; S=$3; a=${A,,}
case $kind in
  struct) MODEL=deepfri; TAG=deepfri_struct_eps10; EXTRA=() ;;
  esm1b)  MODEL=deepfri_esm; TAG=deepfri_esm1b_eps10
          # featurisation in 8 DataLoader workers: ~6 it/s instead of ~0.35-0.7 it/s from the main process
          EXTRA=("model.featuriser.cfg.precomputed_cfg.cache_dir=$ESM_MEMMAP"
                 +dataset.featurize_in_dataloader=true dataset.num_workers=8) ;;
  *) echo "bad kind $kind"; exit 2 ;;
esac
EXP=${TAG}_pdbch_${a}_s${S}
RUN=$ROOT/models/pdbch/$A/$EXP
PRED=$ROOT/predictions/pdbch/$TAG/predictions_${A}_${EXP}.csv
[[ -f $PRED ]] && { echo "skip $EXP (prediction exists)"; exit 0; }
OV=(model=$MODEL dataset=pdb dataset.aspect=$A "dataset.source=$PDBCH_DIR"
    exp_name=$EXP seed=$S trainer.max_epochs=100 trainer.accelerator=auto dataset.batch_size=32
    output_dir=$ROOT/predictions/pdbch/$TAG logger.offline=True
    dataset.label_map_path=$RUN/label_map_$A.json hydra.run.dir=$RUN)   # per-run label map: no shared writes
case $A in BPO) OV+=(dataset.num_classes=1943) ;; CCO) OV+=(dataset.num_classes=320) ;; esac
echo "$(date '+%F %T') start $EXP gpu=$CUDA_VISIBLE_DEVICES" >> "$OUT/status.txt"
"$PY" profuse/train.py "${OV[@]}" "${EXTRA[@]}" > "$OUT/logs/$EXP.out" 2>&1
rc=$?
echo "$(date '+%F %T') end $EXP rc=$rc pred=$([[ -f $PRED ]] && echo ok || echo MISSING)" >> "$OUT/status.txt"
if grep -q 'ids missing from index' "$OUT/logs/$EXP.out"; then
  echo "$(date '+%F %T') WARN $EXP: residue embeddings missing for some ids (zero features); see remap_memmap_index.py" >> "$OUT/status.txt"
fi
exit $rc
