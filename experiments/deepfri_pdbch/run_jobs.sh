#!/usr/bin/env bash
# Run a jobs file with N workers on each listed GPU. On an RTX A6000 (48 GB), 5 structure-only runs fit, but 5 ESM-1b
# runs plus leftovers ran out of memory; 3 runs per GPU worked for both.
# usage: run_jobs.sh jobs.txt 3 1 2      # 3 workers on GPU 1 and 3 on GPU 2
source "$(dirname "$0")/env.sh"
JOBS=$1; N=$2; shift 2
for g in "$@"; do
  for i in $(seq 1 "$N"); do
    GPU=$g "$HERE/worker.sh" "$JOBS" > "$OUT/logs/worker_gpu${g}_$i.log" 2>&1 &
    sleep 15
  done
done
wait
echo "JOBS_DONE $(date '+%F %T')"
