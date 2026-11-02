#!/usr/bin/env bash
# Term-bin slices for ProteinCNN (One-Hot, ESM; the Table S13 baseline runs, one model per aspect) with the paper's
# GO-ablation protocol (profuse-cafa5-l-min10 GT, --term-filters), same command as
# outputs/pfresgo_esm1b/go_reps_5seed/slices/score_slices.sh: 6 jobs.
MAIN=/cta/users/guludogan/profuse; B=$MAIN/data/benchmarks; P=/cta/share/users/profuse/predictions-new/profuse-cafa5
S=$MAIN/outputs/s13_new_methods/proteincnn_slices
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
  echo "proteincnn_esm $P/deepgoplus_w_esm1b_s10/predictions_${A}_deepgoplus_w_esm1b_pcafa5_bce_s10_$a.csv $A"
  echo "proteincnn_onehot $P/deepgoplus_s10_02032026/predictions_${A}_deepgoplus_onehot_pcafa5_bce_s10_02032026_$a.csv $A"
done | xargs -P 6 -L 1 bash -c 'score "$@"' _
