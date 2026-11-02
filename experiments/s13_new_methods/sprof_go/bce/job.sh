#!/usr/bin/env bash
# One SPROF-GO BCE seed end to end: train, predict with MCM on and off, diffuse both, score all four.
# usage: job.sh GPU BENCH(min10|min50) ASPECT SEED
set -euo pipefail
GPU=$1; BENCH=$2; ASPECT=$3; SEED=$4
T=/cta/users/guludogan/profuse/outputs/sprof_go_esm1b/bce
RUN=sprof_go_esm1b_rand_${ASPECT,,}_bce$([[ $BENCH == min50 ]] && echo _min50 || true)_seed$SEED
$T/train_one.sh $GPU $BENCH $ASPECT $SEED
$T/post.sh predict $GPU $BENCH $ASPECT $RUN
for name in $RUN ${RUN}_nomcm; do
  $T/post.sh diffuse $BENCH $ASPECT $name
  $T/post.sh score $ASPECT $name
  $T/post.sh score $ASPECT ${name}_diffusion
done
