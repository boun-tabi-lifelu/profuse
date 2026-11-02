#!/usr/bin/env bash
# Term-bin slices for SPROF-GO (v2_random seeds 1-5, with and without label diffusion; the runs behind the
# mean ± sd rows of table_s13_cafa5_new_methods_seeds) and the alignment baselines (BLASTp, DIAMOND, MMseqs2; the
# Table S13 files) with the paper's GO-ablation protocol (profuse-cafa5-l-min10 GT, --term-filters), same command
# as ../proteincnn_slices/score_slices.sh: 30 SPROF-GO + 9 alignment = 39 jobs. Writes <name>/test/<aspect>/...
MAIN=/cta/users/guludogan/profuse; B=$MAIN/data/benchmarks; P=/cta/share/users/profuse/predictions-new/profuse-cafa5
SP=$MAIN/predictions/sprof_go_esm1b_rand
S=$MAIN/outputs/s13_new_methods/sprof_alignment_slices
export PATH=$HOME/miniconda3/envs/profuse/bin:$PATH
TF="frequency:0-10;frequency:10-20;frequency:20-50;frequency:50-100;frequency:100-max;ia:0-0;ia:0-1;ia:1-2;ia:2-4;ia:4-max;depth:0-4;depth:4-7;depth:7-10;depth:10-max"
score() {  # NAME PRED ASPECT
  local out=$S/$1/test/${3,,}
  [[ -f $out/All_terms_depth_10_max/metrics_best.csv ]] && return 0
  mkdir -p $out
  profuse benchmark run $B/profuse-cafa5-l-min10 $2 --split test --go-obo $B/cafa5/go-basic.obo --ia-file $B/cafa5/IA.txt \
    --n-cpu 8 --term-filters "$TF" --save-dir $out > $out/eval.log 2>&1
  echo "$(date '+%F %T') $1 $3 rc=$?" >> $S/status.txt
}
export -f score; export B S TF
for A in BPO CCO MFO; do a=${A,,}
  for s in 1 2 3 4 5; do r=sprof_go_esm1b_rand_${a}_seed$s
    echo "sprof_go_seed$s $SP/$r/test/predictions_${A}_$r.csv $A"
    echo "sprof_go_diffusion_seed$s $SP/${r}_diffusion/test/predictions_${A}_label_diffusion.csv $A"
  done
  echo "blastp $P/blastknn_s10/predictions_${A}_blast.csv $A"
  echo "diamond $P/diamond_s10/predictions_${A}_diamond.csv $A"
  echo "mmseqs2 $P/mmseqs2_s10/predictions_${A}_mmseqs2.csv $A"
done | xargs -P 8 -L 1 bash -c 'score "$@"' _
echo "$(date '+%F %T') all done" >> $S/status.txt
