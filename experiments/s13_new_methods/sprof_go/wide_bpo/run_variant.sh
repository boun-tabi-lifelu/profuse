#!/usr/bin/env bash
# Wider SPROF-GO-ESM1b on BPO, seed 1: train (v2 recipe), predict the full test set, score model-only (S13 protocol).
# usage: run_variant.sh GPU NAME HIDDEN HEADS
set -uo pipefail
GPU=$1; NAME=$2; H=$3; K=$4; D=$((H * K))
MAIN=/cta/users/guludogan/profuse; B=$MAIN/data/benchmarks; W=$MAIN/outputs/sprof_go_esm1b/wide_bpo
RES=/tmp/guludogan/profuse-cafa5-esm1b-residue-all-trimmed-memmap
RUN=sprof_go_esm1b_rand_bpo_${NAME}_seed1
OUT=$MAIN/models/profuse-cafa5-l-min10/BPO/$RUN
CSV=$MAIN/predictions/sprof_go_esm1b_rand/$RUN/test/predictions_BPO_$RUN.csv
cd /cta/users/guludogan/profuse-sprof-go
export PATH=$HOME/miniconda3/envs/profuse/bin:$PATH HYDRA_FULL_ERROR=1
log() { echo "$(date '+%F %T') [$NAME] $*" >> $W/logs/status.txt; }
log "train (hidden $H x heads $K = $D)"
CUDA_VISIBLE_DEVICES=$GPU python -m profuse.train \
  model=sprof_go_esm1b objective=mcloss dataset=profuse-cafa5 \
  dataset.source=$B/profuse-cafa5-l-min10 dataset.format=null dataset.dataset_name=profuse-cafa5-l-min10 \
  dataset.download_if_missing=false dataset.go_obo_path=$B/cafa5/go-basic.obo dataset.aspect=BPO \
  dataset.batch_size=16 dataset.num_workers=4 +dataset.featurize_in_dataloader=true dataset.shuffle_train=true \
  model.pooling.hidden_dim=$H model.pooling.num_heads=$K model.heads.input_dim=$D "model.heads.hidden_dims=[$D]" \
  optimizer.optimizer._target_=torch.optim.Adam optimizer.optimizer.lr=2e-4 optimizer.optimizer.weight_decay=1e-5 \
  '+optimizer.optimizer.betas=[0.9,0.99]' trainer.max_epochs=20 callbacks.early_stopping.patience=4 \
  model.featuriser.cfg.precomputed_cfg.cache_dir=$RES \
  seed=1 exp_name=$RUN test=false hydra.run.dir=$OUT > $W/logs/$RUN.log 2>&1 || { log "train FAILED"; exit 1; }
log "predict"
CUDA_VISIBLE_DEVICES=$GPU python -m profuse.inference \
  inference.model_source=local inference.model_dir=$OUT/checkpoints inference.model_filename=best_model.ckpt \
  inference.source=dataset inference.split=test inference.batch_size=64 inference.num_workers=4 \
  inference.enforce_label_space_match=false inference.output_csv=$CSV \
  +inference.dataset.source=$MAIN/outputs/cafa3_cafa5_drift/infer_dataset/profuse-cafa5-test +inference.dataset.format=null \
  +inference.dataset.dataset_name=null +inference.dataset.download_if_missing=false +inference.dataset.go_obo_path=$B/cafa5/go-basic.obo \
  +inference.dataset.aspect=BPO +inference.dataset.transform_labels=true +inference.dataset.dataset_type=sequence \
  hydra.run.dir=$W/hydra/infer_$NAME > $W/logs/infer_$NAME.log 2>&1 || { log "predict FAILED"; exit 1; }
log "score"
E=$W/eval/$NAME/BPO; mkdir -p $E
profuse benchmark run $B/profuse-cafa5 $CSV --split test --go-obo $B/cafa5/go-basic.obo --ia-file $B/cafa5/IA.txt \
  --test-subset-manifest $B/profuse-cafa5/test_trainvalref.csv --test-subset seq_30 \
  --th-step 0.001 --n-cpu 4 --save-dir $E > $E/eval.log 2>&1 || { log "score FAILED"; exit 1; }
log "done"
