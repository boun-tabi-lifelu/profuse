#!/usr/bin/env bash
# PFresGO GO-representation comparison, seed 1: SBERT (GPU 1) and learnt index (GPU 2) for MFO, CCO
# and BPO under the same protocol as the anc2vec runs (train_one.sh), each followed by test prediction
# and Table S13 scoring (post_single.sh). anc2vec seed 1 is reused; only its BPO score is new.
set -uo pipefail
O=/cta/users/guludogan/profuse/outputs/pfresgo_esm1b
G=$O/go_reps
export LOGS=$G/logs
log() { echo "$(date '+%F %T') $*" >> $LOGS/status.txt; }
$O/post_single.sh pfresgo_esm1b_bpo_seed1 BPO 0 && log "scored anc2vec BPO seed1" || log "scoring anc2vec BPO seed1 FAILED" &
declare -A GPU=([sbert]=1 [index]=2)
for REP in sbert index; do
  for ASPECT in MFO CCO BPO; do
    (
      RUN=pfresgo_esm1b_${REP}_${ASPECT,,}_seed1
      if MODEL=pfresgo_esm1b_$REP RUN=$RUN $O/train_one.sh ${GPU[$REP]} $ASPECT 1; then
        $O/post_single.sh $RUN $ASPECT ${GPU[$REP]} && log "scored $RUN" || log "post $RUN FAILED"
      fi
    ) &
  done
done
wait
$HOME/miniconda3/envs/profuse/bin/python $G/make_table.py > $LOGS/table.log 2>&1
log "all done"
