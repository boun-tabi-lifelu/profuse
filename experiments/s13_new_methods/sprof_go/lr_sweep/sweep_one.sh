#!/usr/bin/env bash
# MFO seed-1 probe for batch order / learning rate. usage: sweep_one.sh GPU NAME LR ORDER(chunk|random)
set -uo pipefail
GPU=$1; NAME=$2; LR=$3; ORDER=$4
MAIN=/cta/users/guludogan/profuse
RES=/tmp/guludogan/profuse-cafa5-esm1b-residue-all-trimmed-memmap
OUT=$MAIN/outputs/sprof_go_esm1b/lr_sweep
cd /cta/users/guludogan/profuse-sprof-go
export PATH=$HOME/miniconda3/envs/profuse/bin:$PATH HYDRA_FULL_ERROR=1 WANDB_MODE=disabled
ORDER_ARGS=()
[[ $ORDER == chunk ]] && ORDER_ARGS=(+dataset.offset_sampler_index_path=$RES/embeddings_index.json +dataset.offset_sampler_seed=1 +dataset.offset_sampler_shuffle_within_chunks=true)
CUDA_VISIBLE_DEVICES=$GPU python -m profuse.train \
  model=sprof_go_esm1b objective=mcloss dataset=profuse-cafa5 \
  dataset.source=$MAIN/data/benchmarks/profuse-cafa5-l-min10 dataset.format=null dataset.dataset_name=profuse-cafa5-l-min10 \
  dataset.download_if_missing=false dataset.go_obo_path=$MAIN/data/benchmarks/cafa5/go-basic.obo dataset.aspect=MFO \
  dataset.batch_size=20 dataset.num_workers=4 +dataset.featurize_in_dataloader=true "${ORDER_ARGS[@]}" \
  optimizer.optimizer._target_=torch.optim.Adam optimizer.optimizer.lr=$LR optimizer.optimizer.weight_decay=1e-5 \
  '+optimizer.optimizer.betas=[0.9,0.99]' model.featuriser.cfg.precomputed_cfg.cache_dir=$RES \
  trainer.max_epochs=3 seed=1 exp_name=$NAME test=false hydra.run.dir=$OUT/$NAME > $OUT/$NAME.log 2>&1
echo "$(date '+%F %T') $NAME exit=$?" >> $OUT/status.txt
