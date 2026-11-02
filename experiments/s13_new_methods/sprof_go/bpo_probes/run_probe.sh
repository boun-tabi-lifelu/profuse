#!/usr/bin/env bash
# BPO probe, seed 1, v2 recipe: train, predict the full test set, score model-only (S13 protocol).
# usage: run_probe.sh GPU NAME BENCHMARK_ID OBJECTIVE [SOURCE_DIR (default data/benchmarks/BENCHMARK_ID)]
set -uo pipefail
GPU=$1; NAME=$2; BENCH=$3; OBJ=$4; SRC=${5:-}
MAIN=/cta/users/guludogan/profuse; B=$MAIN/data/benchmarks; P=$MAIN/outputs/sprof_go_esm1b/bpo_probes
SRC=${SRC:-$B/$BENCH}
RES=/tmp/guludogan/profuse-cafa5-esm1b-residue-all-trimmed-memmap
RUN=sprof_go_esm1b_rand_bpo_${NAME}_seed1
OUT=$MAIN/models/$BENCH/BPO/$RUN
CSV=$MAIN/predictions/sprof_go_esm1b_rand/$RUN/test/predictions_BPO_$RUN.csv
cd /cta/users/guludogan/profuse-sprof-go
export PATH=$HOME/miniconda3/envs/profuse/bin:$PATH HYDRA_FULL_ERROR=1
log() { echo "$(date '+%F %T') [$NAME] $*" >> $P/logs/status.txt; }
log "train ($BENCH, objective=$OBJ)"
CUDA_VISIBLE_DEVICES=$GPU python -m profuse.train \
  model=sprof_go_esm1b objective=$OBJ dataset=profuse-cafa5 \
  dataset.source=$SRC dataset.format=null dataset.dataset_name=$BENCH \
  dataset.download_if_missing=false dataset.go_obo_path=$B/cafa5/go-basic.obo dataset.aspect=BPO \
  dataset.batch_size=16 dataset.num_workers=4 +dataset.featurize_in_dataloader=true dataset.shuffle_train=true \
  optimizer.optimizer._target_=torch.optim.Adam optimizer.optimizer.lr=2e-4 optimizer.optimizer.weight_decay=1e-5 \
  '+optimizer.optimizer.betas=[0.9,0.99]' trainer.max_epochs=20 callbacks.early_stopping.patience=4 \
  model.featuriser.cfg.precomputed_cfg.cache_dir=$RES \
  seed=1 exp_name=$RUN test=false hydra.run.dir=$OUT > $P/logs/$RUN.log 2>&1 || { log "train FAILED"; exit 1; }
log "predict"
CUDA_VISIBLE_DEVICES=$GPU python -m profuse.inference \
  inference.model_source=local inference.model_dir=$OUT/checkpoints inference.model_filename=best_model.ckpt \
  inference.source=dataset inference.split=test inference.batch_size=64 inference.num_workers=4 \
  inference.enforce_label_space_match=false inference.output_csv=$CSV \
  +inference.dataset.source=$MAIN/outputs/cafa3_cafa5_drift/infer_dataset/profuse-cafa5-test +inference.dataset.format=null \
  +inference.dataset.dataset_name=null +inference.dataset.download_if_missing=false +inference.dataset.go_obo_path=$B/cafa5/go-basic.obo \
  +inference.dataset.aspect=BPO +inference.dataset.transform_labels=true +inference.dataset.dataset_type=sequence \
  hydra.run.dir=$P/hydra/infer_$NAME > $P/logs/infer_$NAME.log 2>&1 || { log "predict FAILED"; exit 1; }
log "score"
E=$P/eval/$NAME/BPO; mkdir -p $E
profuse benchmark run $B/profuse-cafa5 $CSV --split test --go-obo $B/cafa5/go-basic.obo --ia-file $B/cafa5/IA.txt \
  --test-subset-manifest $B/profuse-cafa5/test_trainvalref.csv --test-subset seq_30 \
  --th-step 0.001 --n-cpu 4 --save-dir $E > $E/eval.log 2>&1 || { log "score FAILED"; exit 1; }
log "done"
