#!/usr/bin/env bash
# Predict the test split with one PFresGO run and score it with the Table S13 protocol
# (profuse-cafa5 directory GT, IA-weighted, All + Low-hom seq_30).
# usage: post_single.sh RUN ASPECT GPU [EVAL_ROOT]
#   model: models/profuse-cafa5-l-min10/<ASPECT>/<RUN>; scores: <EVAL_ROOT>/<RUN>/{All,subset_seq_30}
set -euo pipefail
RUN=$1; ASPECT=$2; GPU=$3
MAIN=/cta/users/guludogan/profuse
O=$MAIN/outputs/pfresgo_esm1b
B=$MAIN/data/benchmarks
EVAL_ROOT=${4:-$O/go_reps/eval/s13}
LOGS=${LOGS:-$O/go_reps/logs}
mkdir -p $LOGS
MODEL_DIR=$MAIN/models/profuse-cafa5-l-min10/$ASPECT/$RUN
CSV=$MAIN/predictions/pfresgo_esm1b/$RUN/test/predictions_${ASPECT}_${RUN}.csv
[[ -f $CSV ]] || PREDICT_ONLY=1 $O/post_pipeline.sh $ASPECT $GPU "" $MODEL_DIR $CSV $LOGS/infer_$RUN.log
E=$EVAL_ROOT/$RUN
[[ -f $E/All/metrics_best.csv && -f $E/subset_seq_30/metrics_best.csv ]] && exit 0
mkdir -p $E
$HOME/miniconda3/envs/profuse/bin/profuse benchmark run $B/profuse-cafa5 "$CSV" --split test \
  --go-obo $B/cafa5/go-basic.obo --ia-file $B/cafa5/IA.txt \
  --test-subset-manifest $B/profuse-cafa5/test_trainvalref.csv --test-subset seq_30 \
  --th-step 0.001 --n-cpu 4 --save-dir $E > $E/eval.log 2>&1
