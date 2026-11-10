#!/usr/bin/env bash
# One StructGNN run on PDBch, as in the paper (experiments/paper_reproduction.md, Section 3.9): three-layer GAT on the
# 10 A C-alpha contact map, AdamW lr 1e-3 (weight decay 0), BCE, batch 32, at most 100 epochs, early stopping on the
# validation loss with patience 10. PDBch labels are not propagated: PDBCH has no go-basic.obo, so the loader does not
# propagate (the training log shows "go_obo_path exists: False").
#
# usage: experiments/structgnn_pdbch/train.sh <onehot|esm> <MFO|BPO|CCO> <seed> [extra Hydra overrides]
#   e.g. experiments/structgnn_pdbch/train.sh esm BPO 1
#        experiments/structgnn_pdbch/train.sh onehot MFO 1 --cfg job     # print the composed config, do not train
# env (repository-relative defaults; run from anywhere inside the repository):
#   PDBCH      PDBch directory                         (data/benchmarks_dep/PDBch)
#   ESM_STORE  ESM-1b residue memmap, uid-keyed        (data/embeddings/pdb_esm1b/memmap; README.md of this folder)
#   PY         Python with profuse installed           (python)
# Writes models/pdbch/<A>/structgnn_<kind>_pdbch_<a>_s<seed>/ (checkpoint, label map) and, after training, the test
# predictions predictions/pdbch/structgnn_<kind>/predictions_<A>_<exp_name>.csv. Select the GPU with
# CUDA_VISIBLE_DEVICES.
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
PDBCH=${PDBCH:-data/benchmarks_dep/PDBch}
ESM_STORE=${ESM_STORE:-data/embeddings/pdb_esm1b/memmap}
[[ $# -ge 3 ]] || { echo "usage: train.sh <onehot|esm> <MFO|BPO|CCO> <seed> [Hydra overrides]" >&2; exit 2; }
kind=$1; A=$2; S=$3; shift 3
case $kind in
  onehot) MODEL=structgnn; EXTRA=() ;;
  # ESM-1b residues read in 8 DataLoader workers (about 6 it/s instead of 0.35-0.7 it/s in the main process)
  esm)    MODEL=structgnn_esm
          EXTRA=(model.featuriser.cfg.precomputed_cfg.cache_dir=$ESM_STORE +dataset.featurize_in_dataloader=true
                 dataset.num_workers=8) ;;
  *) echo "kind must be onehot or esm, got: $kind" >&2; exit 2 ;;
esac
# label-space sizes of the reported BPO and CCO runs (MFO: inferred from the data, 489 terms)
case $A in
  BPO) EXTRA+=(dataset.num_classes=1943) ;;
  CCO) EXTRA+=(dataset.num_classes=320) ;;
  MFO) ;;
  *) echo "aspect must be MFO, BPO or CCO, got: $A" >&2; exit 2 ;;
esac
EXP=structgnn_${kind}_pdbch_${A,,}_s$S
RUN=models/pdbch/$A/$EXP
exec "${PY:-python}" -m profuse.train model=$MODEL dataset=pdb dataset.source=$PDBCH dataset.aspect=$A \
  seed=$S trainer.max_epochs=100 trainer.accelerator=auto dataset.batch_size=32 \
  exp_name=$EXP output_dir=predictions/pdbch/structgnn_$kind \
  dataset.label_map_path=$RUN/label_map_$A.json hydra.run.dir=$RUN "${EXTRA[@]}" "$@"
