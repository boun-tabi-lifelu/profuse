#!/usr/bin/env bash
# Foldseek baseline on unpropagated PDBch, MFO/BPO/CCO: up to k=300 hits, E-value 1e-3, sensitivity 9.5.
# SCHEME=tm_score (weighted TM-score, the scheme in the paper's methods) or bitscore_identity (default; the weighted-sum
# rule of the BLASTp/DIAMOND/MMseqs2 baselines). best_hit scores every transferred term 1.0, so AUPR is undefined.
# usage: SCHEME=tm_score run_foldseek.sh   ->  predictions/pdbch/foldseek_<SCHEME>/predictions_<A>_foldseek.csv
set -uo pipefail
source "$(dirname "$0")/env.sh"
cd "$ROOT"
export CUDA_VISIBLE_DEVICES=
SCHEME=${SCHEME:-bitscore_identity}; TAG=foldseek_$SCHEME
for A in MFO BPO CCO; do
  a=${A,,}; EXP=${TAG}_pdbch_$a; RUN=$ROOT/models/pdbch/$A/$EXP
  echo "$(date '+%F %T') start $EXP" >> "$OUT/status.txt"
  "$PY" -m profuse.baseline mode=train_eval baseline=foldseek dataset=pdb \
    "dataset.source=$PDBCH_DIR" dataset.aspect=$A exp_name=$EXP \
    baseline.scoring_scheme=$SCHEME baseline.k=300 baseline.e_value=1e-3 baseline.foldseek_sensitivity=9.5 \
    "baseline.foldseek_exe=$(command -v "$FOLDSEEK")" baseline.structure_suffix=.pdb \
    baseline.similarity_metric=pident baseline.work_dir=$RUN \
    dataset.label_map_path=$RUN/label_map_$A.json hydra.run.dir=$RUN \
    output_dir=$ROOT/predictions/pdbch/$TAG > "$OUT/logs/$EXP.out" 2>&1; rc=$?
  echo "$(date '+%F %T') end $EXP rc=$rc" >> "$OUT/status.txt"
done
