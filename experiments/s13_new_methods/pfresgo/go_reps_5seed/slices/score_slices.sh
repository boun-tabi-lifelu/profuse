#!/usr/bin/env bash
# Term-bin slices (frequency/IA/depth) for PFresGO-ESM1b, all GO representations: the paper's GO-ablation protocol
# (profuse-cafa5-l-min10 GT, --term-filters), same command as outputs/latentfusion_clean/run_clean.py.
# Jobs: 36 per-seed (seeds 2-5; seed 1 is in ../../go_reps/slices) + 9 five-seed ensembles + 1 reproduction of a
# seed-1 cell (_verify) = 46. Writes <run>/test/<aspect>/... next to this script.
MAIN=/cta/users/guludogan/profuse; B=$MAIN/data/benchmarks; P=$MAIN/predictions/pfresgo_esm1b
S=$MAIN/outputs/pfresgo_esm1b/go_reps_5seed/slices
export PATH=$HOME/miniconda3/envs/profuse/bin:$PATH
TF="frequency:0-10;frequency:10-20;frequency:20-50;frequency:50-100;frequency:100-max;ia:0-0;ia:0-1;ia:1-2;ia:2-4;ia:4-max;depth:0-4;depth:4-7;depth:7-10;depth:10-max"
score() {  # RUN ASPECT OUTROOT
  local run=$1 A=$2 a=${2,,} out=$3/$1/test/${2,,}
  [[ -f $out/All_terms_depth_10_max/metrics_best.csv ]] && return 0
  mkdir -p $out
  profuse benchmark run $B/profuse-cafa5-l-min10 $P/$run/test/predictions_${A}_$run.csv --split test \
    --go-obo $B/cafa5/go-basic.obo --ia-file $B/cafa5/IA.txt --n-cpu 8 --term-filters "$TF" --save-dir $out > $out/eval.log 2>&1
  echo "$(date '+%F %T') $run rc=$?" >> $S/status.txt
}
export -f score; export B P S TF
{
  for A in BPO CCO MFO; do a=${A,,}
    for rep in anc2vec sbert index; do pre=pfresgo_esm1b_; [[ $rep != anc2vec ]] && pre=pfresgo_esm1b_${rep}_
      for s in 2 3 4 5; do echo "${pre}${a}_seed$s $A $S"; done
      echo "${pre}${a}_mean $A $S"
    done
  done
  echo "pfresgo_esm1b_sbert_mfo_seed1 MFO $S/_verify"
} | xargs -P 6 -L 1 bash -c 'score "$@"' _
echo "$(date '+%F %T') all done" >> $S/status.txt
