#!/usr/bin/env bash
# One ProteinCNN seed: train, predict the full test set, score like Table S13.
# usage: job.sh VARIANT BENCH ASPECT SEED GPU     VARIANT = esm | onehot, BENCH = min10 | min50
# Settings are those of the S13 ProteinCNN (ESM) checkpoint (models/profuse-cafa5-l-min10/<A>/
# deepgoplus_w_esm1b_pcafa5_bce_s10_<a>/config.json), which are also the train.yaml defaults: batch 16, AdamW lr 1e-3,
# weight decay 0, 10 epochs, early stopping patience 10, best val_loss checkpoint, linear head over the 8192-d CNN
# features. The S13 runs set no seed; these use seed=1..5. Code: the profuse-sprof-go worktree (featurize-in-
# dataloader and inference label-map fixes), as for the SPROF-GO and PFresGO seed runs.
# SMOKE=1 trains 30 batches for one epoch into a *_smoke run, to check the pipeline end to end.
# Early stopping: patience 3 for runs started from 2026-10-26 13:30 (the user agreed). In the 25 runs finished
# with patience 10, val_loss was lowest at epoch 3-5 and then rose every epoch; patience 3 would have kept the same
# checkpoint in all 25 while training 6.4 instead of 10 epochs. Earlier runs used patience 10 (all 10 epochs).
set -uo pipefail
VARIANT=$1; BENCH=$2; ASPECT=$3; SEED=$4; GPU=$5
MAIN=/cta/users/guludogan/profuse
T=$MAIN/outputs/proteincnn_seeds
B=$MAIN/data/benchmarks
GO_OBO=$B/cafa5/go-basic.obo; IA=$B/cafa5/IA.txt
INFER_DS=$MAIN/outputs/cafa3_cafa5_drift/infer_dataset/profuse-cafa5-test   # full test, X_1 ids restored
# NVMe copy of data/embedding_store/profuse-cafa5-esm1b-residue-all-trimmed-memmap (the residue store the S13 run read,
# trimmed to sequence length as its featurizer did by default)
RES_STORE=/tmp/guludogan/profuse-cafa5-esm1b-residue-all-trimmed-memmap
cd /cta/users/guludogan/profuse-sprof-go
export PATH=$HOME/miniconda3/envs/profuse/bin:$PATH HYDRA_FULL_ERROR=1 WANDB_MODE=disabled
# cap CPU threads per run (PyTorch defaults to one per core; four One-Hot runs took ~10 cores each while the
# machine was at load ~300 on 256 cores, 2026-10-26); training runs on the GPU, so this only limits CPU-side ops
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8

case $BENCH in
  min10) BENCHMARK_ID=profuse-cafa5-l-min10; SRC=$B/profuse-cafa5-l-min10 ;;
  min50) BENCHMARK_ID=profuse-cafa5-l-min50
         SRC=$MAIN/outputs/sprof_go_esm1b/bpo_probes/data/profuse-cafa5-L-min50 ;;  # fixed test FASTA ids, cut test GT
  *) echo "unknown bench $BENCH"; exit 2 ;;
esac
case $VARIANT in
  esm)    MODEL_ARGS=(model=deepgoplus_w_esm1b +dataset.featurize_in_dataloader=true
                      model.featuriser.cfg.precomputed_cfg.cache_dir=$RES_STORE) ;;
  onehot) MODEL_ARGS=(model=deepgoplus) ;;
  *) echo "unknown variant $VARIANT"; exit 2 ;;
esac
RUN=proteincnn_${VARIANT}_${BENCH}_${ASPECT,,}_seed${SEED}
EXTRA=()
if [[ ${SMOKE:-0} == 1 ]]; then
  RUN=${RUN}_smoke
  EXTRA=(trainer.max_epochs=1 +trainer.limit_train_batches=30 +trainer.limit_val_batches=10)
fi
OUT=$MAIN/models/$BENCHMARK_ID/$ASPECT/$RUN
CSV=$MAIN/predictions/proteincnn_seeds/$RUN/test/predictions_${ASPECT}_${RUN}.csv
EVAL=$T/eval/s13/$RUN
mkdir -p $T/logs $T/hydra
log() { echo "$(date '+%F %T') $*" >> $T/logs/status.txt; }

if [[ ! -f $OUT/.done ]]; then
  log "train $RUN gpu=$GPU"
  CUDA_VISIBLE_DEVICES=$GPU python -m profuse.train "${MODEL_ARGS[@]}" dataset=profuse-cafa5 \
    dataset.source=$SRC dataset.format=null dataset.dataset_name=$BENCHMARK_ID \
    dataset.download_if_missing=false dataset.go_obo_path=$GO_OBO dataset.aspect=$ASPECT \
    dataset.batch_size=16 dataset.num_workers=4 dataset.shuffle_train=true \
    callbacks.early_stopping.patience=3 \
    seed=$SEED exp_name=$RUN test=false hydra.run.dir=$OUT "${EXTRA[@]}" \
    >> $T/logs/train_$RUN.log 2>&1 || { log "FAILED train $RUN"; exit 1; }
  # Lightning exits 0 on SIGTERM, so require the checkpoint before marking the run done
  [[ -f $OUT/checkpoints/best_model.ckpt ]] || { log "FAILED train $RUN (no checkpoint)"; exit 1; }
  touch $OUT/.done
fi

if [[ ! -f ${CSV%.csv}.go_terms_to_ids.json ]]; then
  log "predict $RUN gpu=$GPU"
  CUDA_VISIBLE_DEVICES=$GPU python -m profuse.inference \
    inference.model_source=local inference.model_dir=$OUT/checkpoints \
    inference.model_filename=best_model.ckpt inference.source=dataset inference.split=test \
    inference.batch_size=16 inference.num_workers=4 inference.enforce_label_space_match=false \
    inference.output_csv=$CSV \
    +inference.dataset.source=$INFER_DS +inference.dataset.format=null +inference.dataset.dataset_name=null \
    +inference.dataset.download_if_missing=false +inference.dataset.go_obo_path=$GO_OBO \
    +inference.dataset.aspect=$ASPECT +inference.dataset.transform_labels=true \
    +inference.dataset.dataset_type=sequence \
    hydra.run.dir=$T/hydra/infer_$RUN >> $T/logs/infer_$RUN.log 2>&1 || { log "FAILED predict $RUN"; exit 1; }
fi

if [[ ! -f $EVAL/All/metrics_best.csv || ! -f $EVAL/subset_seq_30/metrics_best.csv ]]; then
  log "score $RUN"
  mkdir -p $EVAL
  # Table S13 protocol: profuse-cafa5 directory GT (unrestricted), IA-weighted, All + Low-hom (seq_30)
  profuse benchmark run $B/profuse-cafa5 "$CSV" --split test --go-obo $GO_OBO --ia-file $IA \
    --test-subset-manifest $B/profuse-cafa5/test_trainvalref.csv --test-subset seq_30 \
    --th-step 0.001 --n-cpu 4 --save-dir $EVAL > $EVAL/eval.log 2>&1 || { log "FAILED score $RUN"; exit 1; }
fi
log "done $RUN"
