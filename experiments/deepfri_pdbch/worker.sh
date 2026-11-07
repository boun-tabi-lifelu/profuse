#!/usr/bin/env bash
# Worker: claims the next unclaimed line "<kind> <ASPECT> <seed>" of a jobs file (atomic mkdir in $OUT/claims) and runs
# it with train_job.sh on $GPU, until no line is left. Start several workers per GPU (run_jobs.sh does this).
# usage: GPU=1 worker.sh jobs.txt
source "$(dirname "$0")/env.sh"
JOBS=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
mkdir -p "$OUT/claims"
while read -r kind A S; do
  [[ -z $kind || $kind == \#* ]] && continue
  mkdir "$OUT/claims/${kind}_${A}_${S}" 2>/dev/null || continue
  GPU=$GPU "$HERE/train_job.sh" "$kind" "$A" "$S"
done < "$JOBS"
