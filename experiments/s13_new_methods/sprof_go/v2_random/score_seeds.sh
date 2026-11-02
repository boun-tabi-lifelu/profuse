#!/usr/bin/env bash
# Score single v2 seeds 2-5 (seed 1 is in their_code/eval/ours) with the S13 protocol: 12 jobs.
MAIN=/cta/users/guludogan/profuse; B=$MAIN/data/benchmarks; V=$MAIN/outputs/sprof_go_esm1b/v2_random
export PATH=$HOME/miniconda3/envs/profuse/bin:$PATH
score() {  # ASPECT SEED
  a=${1,,}; R=sprof_go_esm1b_rand_${a}_seed$2; E=$V/eval/s13/seed$2/$1; mkdir -p $E
  [[ -f $E/subset_seq_30/metrics_best.csv ]] && return 0
  profuse benchmark run $B/profuse-cafa5 $MAIN/predictions/sprof_go_esm1b_rand/$R/test/predictions_$1_$R.csv --split test \
    --go-obo $B/cafa5/go-basic.obo --ia-file $B/cafa5/IA.txt \
    --test-subset-manifest $B/profuse-cafa5/test_trainvalref.csv --test-subset seq_30 \
    --th-step 0.001 --n-cpu 4 --save-dir $E > $E/eval.log 2>&1
}
export -f score; export MAIN B V
for s in 2 3 4 5; do for a in BPO CCO MFO; do echo "$a $s"; done; done | xargs -P 6 -L 1 bash -c 'score "$@"' _
echo "$(date '+%F %T') seed scoring done" >> $V/logs/status.txt
