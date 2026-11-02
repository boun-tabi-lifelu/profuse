#!/usr/bin/env bash
# Replaces run_all.sh (2026-10-26): same 60 job.sh runs and queue order, but it adopts jobs that are already running
# (job.sh is self-contained, so stopping the old driver leaves them going), skips finished ones, and takes the slot
# counts as ESM_SLOTS / ONEHOT_SLOTS overrides ("gpu:n ..."). The H200 is time-sliced with other users' jobs, so a
# third ESM run there costs each running ESM run about a ninth of its share and adds ~40% ESM throughput.
# A finished job has both S13 evals; an adopted job is not a child, so its outcome is read from its evals.
set -uo pipefail
T=/cta/users/guludogan/profuse/outputs/proteincnn_seeds
GPUS=(0 1 2)
declare -A ESM_SLOTS=([0]=3 [1]=1 [2]=1) ONEHOT_SLOTS=([0]=0 [1]=2 [2]=2) NEED_MB=([esm]=22000 [onehot]=10000)
for kv in ${ESM_SLOTS_OVERRIDE:-}; do ESM_SLOTS[${kv%%:*}]=${kv##*:}; done
for kv in ${ONEHOT_SLOTS_OVERRIDE:-}; do ONEHOT_SLOTS[${kv%%:*}]=${kv##*:}; done
MAX_ATTEMPTS=2
cd $T
mkdir -p logs
log() { echo "$(date '+%F %T') $*" >> logs/status.txt; }
free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $1 | tr -d ' '; }
run_name() { local V B A S; read -r V B A S <<< "$1"; echo "proteincnn_${V}_${B}_${A,,}_seed$S"; }
finished() { local r; r=$(run_name "$1"); [[ -f eval/s13/$r/All/metrics_best.csv && -f eval/s13/$r/subset_seq_30/metrics_best.csv ]]; }

log "driver run_all_v2.sh pid $$ (esm slots: ${ESM_SLOTS[*]}, onehot slots: ${ONEHOT_SLOTS[*]})"
declare -A PID GPU_OF TRIES
queue=()
for V in onehot esm; do
  for BENCH in min10 min50; do
    for A in MFO CCO BPO; do
      for S in 1 2 3 4 5; do
        k="$V $BENCH $A $S"
        finished "$k" && continue
        p=$(pgrep -f "proteincnn_seeds/job.sh $k " | head -1)
        if [[ -n $p ]]; then
          g=$(ps -o args= -p $p | awk '{print $NF}')
          PID[$k]=$p; GPU_OF[$k]=$g; TRIES[$k]=1
          log "adopted running [$k] gpu=$g pid=$p"
        else
          queue+=("$k")
        fi
      done
    done
  done
done

alive() {  # gpu variant -> number of live runs of that variant on the gpu
  local n=0 k
  for k in "${!PID[@]}"; do
    [[ ${GPU_OF[$k]} == "$1" && ${k%% *} == "$2" ]] && kill -0 ${PID[$k]} 2> /dev/null && n=$((n + 1))
  done
  echo $n
}

while :; do
  for k in "${!PID[@]}"; do
    kill -0 ${PID[$k]} 2> /dev/null && continue
    wait ${PID[$k]} 2> /dev/null
    unset "PID[$k]"
    if finished "$k"; then
      log "finished [$k] (gpu ${GPU_OF[$k]})"
    elif (( ${TRIES[$k]} < MAX_ATTEMPTS )); then
      log "[$k] stopped without evals (attempt ${TRIES[$k]}), requeued"; queue=("$k" "${queue[@]}")
    else
      log "GAVE UP [$k] after ${TRIES[$k]} attempts"
    fi
  done
  onehot_queued=0
  for k in "${queue[@]}"; do [[ ${k%% *} == onehot ]] && onehot_queued=1; done
  rest=()
  for k in "${queue[@]}"; do
    read -r V BENCH A S <<< "$k"
    G=""
    for g in "${GPUS[@]}"; do
      if [[ $V == esm ]]; then slots=${ESM_SLOTS[$g]}; (( g != 0 && onehot_queued )) && slots=0
      else slots=${ONEHOT_SLOTS[$g]}; fi
      (( $(alive $g $V) < slots && $(free_mb $g) >= ${NEED_MB[$V]} )) && { G=$g; break; }
    done
    if [[ -z $G ]]; then rest+=("$k"); continue; fi
    TRIES[$k]=$(( ${TRIES[$k]:-0} + 1 ))
    bash $T/job.sh $V $BENCH $A $S $G &
    PID[$k]=$!; GPU_OF[$k]=$G
    log "start [$k] gpu=$G pid=$! attempt=${TRIES[$k]} (gpu free before start: $(free_mb $G) MB)"
    sleep 60  # let data loading allocate GPU memory before the next free-memory check
  done
  queue=("${rest[@]}")
  (( ${#queue[@]} == 0 && ${#PID[@]} == 0 )) && break
  sleep 120
done
log "all done"
