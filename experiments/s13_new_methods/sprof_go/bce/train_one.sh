#!/usr/bin/env bash
# Train one SPROF-GO-ESM1b seed with plain BCE instead of the article's MCLoss; everything else is the v2 recipe
# (../v2_random/train_one.sh, ../min50/train_one.sh): random order, batch 16, Adam 2e-4, max 20 epochs, patience 4,
# eval-time max constraint (MCM) kept in the model. usage: train_one.sh GPU BENCH(min10|min50) ASPECT SEED
set -uo pipefail
GPU=$1; BENCH=$2; ASPECT=$3; SEED=$4
MAIN=/cta/users/guludogan/profuse
cd /cta/users/guludogan/profuse-sprof-go
# wandb disabled: its service timed out on 2026-10-29 ("Failed to read port info") and killed the first runs
export PATH=$HOME/miniconda3/envs/profuse/bin:$PATH HYDRA_FULL_ERROR=1 WANDB_MODE=disabled
BENCHMARK_ID=profuse-cafa5-l-$BENCH
SRC=$MAIN/data/benchmarks/$BENCHMARK_ID
# min50 release (fixed test FASTA IDs) + cut test annotations, as for the MCLoss min50 runs
[[ $BENCH == min50 ]] && SRC=$MAIN/outputs/sprof_go_esm1b/bpo_probes/data/profuse-cafa5-L-min50
# NVMe copy of data/embedding_store/profuse-cafa5-esm1b-residue-all-trimmed-memmap (the HDD-backed
# ZFS pool is too slow for random reads); checkpoint configs are pointed back at the repo path afterwards.
RES_STORE=/tmp/guludogan/profuse-cafa5-esm1b-residue-all-trimmed-memmap
LOGS=$MAIN/outputs/sprof_go_esm1b/bce/logs
RUN=sprof_go_esm1b_rand_${ASPECT,,}_bce$([[ $BENCH == min50 ]] && echo _min50)_seed${SEED}
OUT=$MAIN/models/$BENCHMARK_ID/$ASPECT/$RUN
[[ -f $OUT/.done ]] && exit 0
echo "$(date '+%F %T') start $RUN gpu=$GPU" >> $LOGS/status.txt
if CUDA_VISIBLE_DEVICES=$GPU python -m profuse.train \
    model=sprof_go_esm1b objective=bce dataset=profuse-cafa5 \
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
