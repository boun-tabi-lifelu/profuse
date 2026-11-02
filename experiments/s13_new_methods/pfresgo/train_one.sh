#!/usr/bin/env bash
# Train one PFresGO-ESM1b seed under the SPROF-GO v2 comparison protocol: fully random batch
# order, batch 16, max 20 epochs; PFresGO's own optimiser (Adam lr 1e-4, betas (0.95, 0.95)),
# BCE and early-stopping patience 5; 1 decoder layer for BPO, 2 otherwise. bf16 mixed precision:
# fp32 saturates an A6000 with one run (4.7 it/s vs 9.8 it/s in bf16), and 5 runs share each GPU.
# usage: train_one.sh GPU ASPECT SEED [extra hydra overrides...]
#   env: MODEL (default pfresgo_esm1b_anc2vec), RUN (default pfresgo_esm1b_<aspect>_seed<N>),
#        OUT (default models/<bench>/<ASPECT>/<RUN>), LOGS (default outputs/pfresgo_esm1b/logs),
#        BENCHMARK_ID (default profuse-cafa5-l-min10), SRC (dataset dir, default data/benchmarks/<BENCHMARK_ID>)
set -uo pipefail
GPU=$1; ASPECT=$2; SEED=$3; shift 3
MAIN=/cta/users/guludogan/profuse
cd /cta/users/guludogan/profuse-pfresgo
export PATH=$HOME/miniconda3/envs/profuse/bin:$PATH HYDRA_FULL_ERROR=1
BENCHMARK_ID=${BENCHMARK_ID:-profuse-cafa5-l-min10}
SRC=${SRC:-$MAIN/data/benchmarks/$BENCHMARK_ID}
# NVMe copy of data/embedding_store/profuse-cafa5-esm1b-residue-all-trimmed-memmap (the HDD-backed
# ZFS pool is too slow for random reads); checkpoint configs are pointed back at the repo path afterwards.
RES_STORE=/tmp/guludogan/profuse-cafa5-esm1b-residue-all-trimmed-memmap
LOGS=${LOGS:-$MAIN/outputs/pfresgo_esm1b/logs}
RUN=${RUN:-pfresgo_esm1b_${ASPECT,,}_seed${SEED}}
OUT=${OUT:-$MAIN/models/$BENCHMARK_ID/$ASPECT/$RUN}
LAYERS=2; [[ $ASPECT == BPO ]] && LAYERS=1
[[ -f $OUT/.done ]] && exit 0
echo "$(date '+%F %T') start $RUN gpu=$GPU" >> $LOGS/status.txt
if CUDA_VISIBLE_DEVICES=$GPU python -m profuse.train \
    model=${MODEL:-pfresgo_esm1b_anc2vec} model.fusion.num_layers=$LAYERS objective=bce dataset=profuse-cafa5 \
    dataset.source=$SRC dataset.format=null dataset.dataset_name=$BENCHMARK_ID \
    dataset.download_if_missing=false dataset.go_obo_path=$MAIN/data/benchmarks/cafa5/go-basic.obo dataset.aspect=$ASPECT \
    dataset.batch_size=16 dataset.num_workers=4 +dataset.featurize_in_dataloader=true \
    dataset.shuffle_train=true \
    optimizer.optimizer._target_=torch.optim.Adam optimizer.optimizer.lr=1e-4 optimizer.optimizer.weight_decay=0.0 \
    '+optimizer.optimizer.betas=[0.95,0.95]' trainer.max_epochs=20 callbacks.early_stopping.patience=5 \
    +trainer.precision=bf16-mixed \
    model.featuriser.cfg.precomputed_cfg.cache_dir=$RES_STORE \
    seed=$SEED exp_name=$RUN test=false hydra.run.dir=$OUT "$@" > $LOGS/$RUN.log 2>&1; then
  touch $OUT/.done; echo "$(date '+%F %T') done $RUN" >> $LOGS/status.txt
else
  echo "$(date '+%F %T') FAILED $RUN (see $LOGS/$RUN.log)" >> $LOGS/status.txt; exit 1
fi
