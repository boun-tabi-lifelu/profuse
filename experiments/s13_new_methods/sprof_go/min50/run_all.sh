#!/usr/bin/env bash
# min50: train 15 SPROF-GO-ESM1b models on profuse-cafa5-l-min50, then predict/average/diffuse/score, then build the table.
set -uo pipefail
O=/cta/users/guludogan/profuse/outputs/sprof_go_esm1b/min50
MAIN=/cta/users/guludogan/profuse
cd $O
declare -A GPU=([BPO]=0 [MFO]=1 [CCO]=2)
for ASPECT in BPO MFO CCO; do
  for SEED in 1 2 3 4 5; do ./train_one.sh ${GPU[$ASPECT]} $ASPECT $SEED & done
done
wait
echo "$(date '+%F %T') training finished" >> logs/status.txt
for ASPECT in BPO MFO CCO; do
  n=$(ls $MAIN/models/profuse-cafa5-l-min50/$ASPECT/sprof_go_esm1b_rand_${ASPECT,,}_min50_seed*/.done 2>/dev/null | wc -l)
  if [[ $n -ne 5 ]]; then echo "$(date '+%F %T') skip post for $ASPECT: $n/5 seeds done" >> logs/status.txt; continue; fi
  ./post_pipeline.sh $ASPECT ${GPU[$ASPECT]} $MAIN/models/profuse-cafa5-l-min50/$ASPECT $MAIN/predictions/sprof_go_esm1b_rand $O "1 2 3 4 5" \
    > logs/post_$ASPECT.log 2>&1 && echo "$(date '+%F %T') post $ASPECT done" >> logs/status.txt \
    || echo "$(date '+%F %T') post $ASPECT FAILED (logs/post_$ASPECT.log)" >> logs/status.txt &
done
wait
$HOME/miniconda3/envs/profuse/bin/python make_table.py > logs/table.log 2>&1
echo "$(date '+%F %T') all done" >> logs/status.txt
