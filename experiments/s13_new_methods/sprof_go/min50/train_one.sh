#!/usr/bin/env bash
# Train one SPROF-GO-ESM1b seed on profuse-cafa5-l-min50 (random order, batch 16, max 20 epochs). usage: train_one.sh GPU ASPECT SEED
set -uo pipefail
GPU=$1; ASPECT=$2; SEED=$3
MAIN=/cta/users/guludogan/profuse
cd /cta/users/guludogan/profuse-sprof-go
export PATH=$HOME/miniconda3/envs/profuse/bin:$PATH HYDRA_FULL_ERROR=1
BENCHMARK_ID=profuse-cafa5-l-min50
SRC=/cta/users/guludogan/profuse/outputs/sprof_go_esm1b/bpo_probes/data/profuse-cafa5-L-min50  # min50 release (fixed test FASTA IDs) + cut test annotations
# NVMe copy of data/embedding_store/profuse-cafa5-esm1b-residue-all-trimmed-memmap (the HDD-backed
# ZFS pool is too slow for random reads); checkpoint configs are pointed back at the repo path afterwards.
RES_STORE=/tmp/guludogan/profuse-cafa5-esm1b-residue-all-trimmed-memmap
LOGS=$MAIN/outputs/sprof_go_esm1b/min50/logs
RUN=sprof_go_esm1b_rand_${ASPECT,,}_min50_seed${SEED}
OUT=$MAIN/models/$BENCHMARK_ID/$ASPECT/$RUN
[[ -f $OUT/.done ]] && exit 0
echo "$(date '+%F %T') start $RUN gpu=$GPU" >> $LOGS/status.txt
if CUDA_VISIBLE_DEVICES=$GPU python -m profuse.train \
    model=sprof_go_esm1b objective=mcloss dataset=profuse-cafa5 \
    dataset.source=$SRC dataset.format=null dataset.dataset_name=$BENCHMARK_ID \
    dataset.download_if_missing=false dataset.go_obo_path=$MAIN/data/benchmarks/cafa5/go-basic.obo dataset.aspect=$ASPECT \
    dataset.batch_size=16 dataset.num_workers=4 +dataset.featurize_in_dataloader=true \
    dataset.shuffle_train=true \
    optimizer.optimizer._target_=torch.optim.Adam optimizer.optimizer.lr=2e-4 optimizer.optimizer.weight_decay=1e-5 \
    '+optimizer.optimizer.betas=[0.9,0.99]' trainer.max_epochs=20 callbacks.early_stopping.patience=4 \
    model.featuriser.cfg.precomputed_cfg.cache_dir=$RES_STORE \
    seed=$SEED exp_name=$RUN test=false hydra.run.dir=$OUT > $LOGS/$RUN.log 2>&1; then
  touch $OUT/.done; echo "$(date '+%F %T') done $RUN" >> $LOGS/status.txt
else
  echo "$(date '+%F %T') FAILED $RUN (see $LOGS/$RUN.log)" >> $LOGS/status.txt; exit 1
fi
