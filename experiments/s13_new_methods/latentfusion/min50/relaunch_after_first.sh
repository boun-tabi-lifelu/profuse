#!/usr/bin/env bash
# The first run_min50.py pass (PID 1293239, started 2026-11-02 09:15) predates the learnt-index fix: its 15
# "precomputed" jobs fail at config composition ("Could not delete from config. 'model.label2id'"), the other 30
# train normally. Wait for it to exit, remove the empty model dirs the failed jobs left, then rerun the fixed
# driver: its state files skip every finished step, so it trains only the learnt-index jobs and scores the missing means.
O=/cta/users/guludogan/profuse/outputs/latentfusion_clean/min50
while kill -0 1293239 2>/dev/null; do sleep 60; done
for d in $O/models/go_protein_go_fusion_precomputed_*; do
  [[ -d $d && -z $(find $d -type f -print -quit) ]] && rm -rf "$d"
done
echo "$(date '+%F %T') relaunch_after_first.sh: first pass ended, starting the fixed driver" >> $O/logs/status.txt
cd /cta/users/guludogan/profuse-lf-clean && exec $HOME/miniconda3/envs/profuse/bin/python $O/run_min50.py --slots 0:6 1:2 2:3
