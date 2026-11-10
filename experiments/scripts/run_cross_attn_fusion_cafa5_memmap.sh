#!/usr/bin/env bash
# Train, predict and evaluate CrossAttnFusion (model=cross_attn_fusion_esm1b_anc2vec)
# on the ESM-1b residue memmap. See experiments/cross_attn_fusion_esm1b.md.
#
#   ASPECTS="MFO BPO CCO" SEED=1 bash experiments/scripts/run_cross_attn_fusion_cafa5_memmap.sh
#
# Select the GPU with CUDA_VISIBLE_DEVICES; PYTHON_BIN (default: python on PATH)
# and ROOT (default: the repository root) can be set in the environment.
#
# Defaults are the PFresGO-derived recipe of the reported runs
# (experiments/paper/README.md, Section 3.6): Adam lr 1e-4, betas (0.95, 0.95),
# BCE, batch size 16, <= 20 epochs, early stopping on val_loss with patience 5,
# bf16 mixed precision, 2 decoder layers (1 for BPO).
set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
ASPECTS=(${ASPECTS:-${ASPECT:-MFO}})

BENCHMARK_DIR="${BENCHMARK_DIR:-$ROOT/data/benchmarks/profuse-cafa5-l-min10}"
BENCHMARK_ID="${BENCHMARK_ID:-$(basename "$BENCHMARK_DIR")}"
GO_OBO="${GO_OBO:-$ROOT/data/benchmarks/cafa5/go-basic.obo}"
IA_FILE="${IA_FILE:-$ROOT/data/benchmarks/cafa5/IA.txt}"

MEMMAP_STORE="${MEMMAP_STORE:-$ROOT/data/embedding_store/profuse-cafa5-esm1b-residue-all-trimmed-memmap}"

ACTION="${ACTION:-all}"          # train | infer | evaluate | all
SPLIT="${SPLIT:-test}"           # val | test
SEED="${SEED:-1}"
EPOCHS="${EPOCHS:-20}"
PATIENCE="${PATIENCE:-5}"
BATCH_SIZE="${BATCH_SIZE:-16}"
PRECISION="${PRECISION:-bf16-mixed}"
LR="${LR:-1e-4}"
NUM_LAYERS="${NUM_LAYERS:-}"     # empty: 1 for BPO, 2 otherwise
NUM_WORKERS="${NUM_WORKERS:-2}"
INFER_BATCH_SIZE="${INFER_BATCH_SIZE:-32}"
INFER_NUM_WORKERS="${INFER_NUM_WORKERS:-4}"
BENCHMARK_CPUS="${BENCHMARK_CPUS:-8}"
DEVICE="${DEVICE:-cuda}"            # inference.device
MAP_LOCATION="${MAP_LOCATION:-auto}" # auto: the first visible GPU, else cpu
RUN_PREFIX="${RUN_PREFIX:-cross_attn_fusion_esm1b_anc2vec}"
EXTRA_TRAIN_ARGS=(${EXTRA_TRAIN_ARGS:-})  # e.g. "+trainer.limit_train_batches=20"

cd "$ROOT"
export PYTHONUNBUFFERED=1

die() {
  echo "ERROR: $*" >&2
  exit 1
}

run_step() {
  case "$ACTION" in
    all) return 0 ;;
    "$1") return 0 ;;
    *) return 1 ;;
  esac
}

command -v "$PYTHON_BIN" >/dev/null 2>&1 || die "Python not found: $PYTHON_BIN"
[[ -d "$BENCHMARK_DIR" ]] || die "Missing benchmark dir: $BENCHMARK_DIR"
[[ -f "$GO_OBO" ]] || die "Missing GO OBO: $GO_OBO"
[[ -f "$MEMMAP_STORE/embeddings_index.json" ]] || die "Missing memmap index: $MEMMAP_STORE/embeddings_index.json"

IA_ARGS=()
if [[ -n "$IA_FILE" ]]; then
  IA_ARGS=(--ia-file "$IA_FILE")
fi

TEST_SUBSET_ARGS=()
if [[ -f "$BENCHMARK_DIR/${SPLIT}.csv" ]]; then
  TEST_SUBSET_ARGS=(--test-subset-manifest "$BENCHMARK_DIR/${SPLIT}.csv")
fi

for ASPECT in "${ASPECTS[@]}"; do
  LAYERS="$NUM_LAYERS"
  if [[ -z "$LAYERS" ]]; then
    [[ "$ASPECT" == "BPO" ]] && LAYERS=1 || LAYERS=2
  fi
  RUN="${RUN_PREFIX}_${ASPECT,,}_seed${SEED}"
  MODEL_DIR="$ROOT/models/$BENCHMARK_ID/$ASPECT/$RUN"
  PRED_DIR="$ROOT/predictions/$BENCHMARK_ID/$RUN/$SPLIT"
  PRED_CSV="$PRED_DIR/predictions_${ASPECT}_${RUN}.csv"
  RESULT_DIR="$ROOT/results/$BENCHMARK_ID/$RUN/$SPLIT/${ASPECT,,}"

  echo
  echo "=== $BENCHMARK_ID / $ASPECT / $RUN (num_layers=$LAYERS) ==="

  if run_step train; then
    echo "--- Train ---"
    "$PYTHON_BIN" -m profuse.train \
      model=cross_attn_fusion_esm1b_anc2vec \
      model.fusion.num_layers="$LAYERS" \
      dataset=profuse-cafa5 \
      dataset.source="$BENCHMARK_DIR" \
      dataset.format=null \
      dataset.dataset_name="$BENCHMARK_ID" \
      dataset.download_if_missing=false \
      dataset.go_obo_path="$GO_OBO" \
      dataset.aspect="$ASPECT" \
      dataset.batch_size="$BATCH_SIZE" \
      dataset.num_workers="$NUM_WORKERS" \
      dataset.pin_memory=true \
      +dataset.featurize_in_dataloader=true \
      dataset.persistent_workers=true \
      dataset.prefetch_factor=2 \
      +dataset.offset_sampler_index_path="$MEMMAP_STORE/embeddings_index.json" \
      +dataset.offset_sampler_drop_missing=true \
      +dataset.offset_sampler_chunk_size=4096 \
      +dataset.offset_sampler_shuffle_chunks=true \
      +dataset.offset_sampler_shuffle_within_chunks=true \
      +dataset.offset_sampler_seed="$SEED" \
      model.featuriser.cfg.precomputed_cfg.cache_dir="$MEMMAP_STORE" \
      optimizer.optimizer._target_=torch.optim.Adam \
      optimizer.optimizer.lr="$LR" \
      optimizer.optimizer.weight_decay=0.0 \
      '+optimizer.optimizer.betas=[0.95,0.95]' \
      trainer.max_epochs="$EPOCHS" \
      callbacks.early_stopping.patience="$PATIENCE" \
      +trainer.precision="$PRECISION" \
      hydra.run.dir="$MODEL_DIR" \
      exp_name="$RUN" \
      objective=bce \
      seed="$SEED" \
      test=false \
      "${EXTRA_TRAIN_ARGS[@]}"
  fi

  if run_step infer; then
    echo "--- Inference: $SPLIT ---"
    mkdir -p "$PRED_DIR"

    "$PYTHON_BIN" -m profuse.inference \
      inference.model_source=local \
      inference.model_dir="$MODEL_DIR" \
      inference.model_filename=checkpoints/best_model.ckpt \
      inference.source=dataset \
      inference.split="$SPLIT" \
      +inference.dataset.source="$BENCHMARK_DIR" \
      +inference.dataset.format=null \
      +inference.dataset.dataset_name="$BENCHMARK_ID" \
      +inference.dataset.download_if_missing=false \
      +inference.dataset.go_obo_path="$GO_OBO" \
      +inference.dataset.aspect="$ASPECT" \
      +inference.dataset.batch_size="$INFER_BATCH_SIZE" \
      +inference.dataset.num_workers="$INFER_NUM_WORKERS" \
      +inference.dataset.offset_sampler_index_path="$MEMMAP_STORE/embeddings_index.json" \
      +inference.dataset.offset_sampler_drop_missing=true \
      +inference.dataset.pin_memory=true \
      +inference.dataset.featurize_in_dataloader=true \
      +inference.dataset.input_featuriser._target_=profuse.features.featurizer.ProteinFeaturizer \
      +inference.dataset.input_featuriser.cfg._target_=profuse.features.featurizer.ProteinFeaturizerConfig \
      +inference.dataset.input_featuriser.cfg.mode=sequence \
      +inference.dataset.input_featuriser.cfg.trim_residue_to_sequence=true \
      +inference.dataset.input_featuriser.cfg.precomputed_cfg._target_=profuse.features.precomputed_config.PrecomputedEmbeddingConfig \
      +inference.dataset.input_featuriser.cfg.precomputed_cfg.feature_key=esm1b \
      +inference.dataset.input_featuriser.cfg.precomputed_cfg.level=residue \
      +inference.dataset.input_featuriser.cfg.precomputed_cfg.backend=memmap \
      +inference.dataset.input_featuriser.cfg.precomputed_cfg.cache_dir="$MEMMAP_STORE" \
      +inference.dataset.input_featuriser.cfg.precomputed_cfg.base_name=embeddings \
      +inference.dataset.input_featuriser.cfg.precomputed_cfg.build_if_missing=false \
      inference.device="$DEVICE" \
      inference.map_location="$MAP_LOCATION" \
      inference.batch_size="$INFER_BATCH_SIZE" \
      inference.num_workers="$INFER_NUM_WORKERS" \
      inference.output_csv="$PRED_CSV"
  fi

  if run_step evaluate; then
    echo "--- Evaluate: $SPLIT ---"
    [[ -f "$PRED_CSV" ]] || die "Missing predictions CSV: $PRED_CSV"

    "$PYTHON_BIN" -m profuse.cli benchmark run \
      "$BENCHMARK_DIR" \
      "$PRED_CSV" \
      --split "$SPLIT" \
      --n-cpu "$BENCHMARK_CPUS" \
      --go-obo "$GO_OBO" \
      "${IA_ARGS[@]}" \
      "${TEST_SUBSET_ARGS[@]}" \
      --save-dir "$RESULT_DIR"
  fi
done
