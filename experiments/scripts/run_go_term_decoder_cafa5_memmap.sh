#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/cta/users/guludogan/profuse}"
PYTHON_BIN="${PYTHON_BIN:-/cta/users/guludogan/miniconda3/envs/profuse/bin/python}"
GPU="${GPU:-1}"
ASPECT="${ASPECT:-MFO}"


BENCHMARK_DIR="${BENCHMARK_DIR:-$ROOT/data/benchmarks/profuse-cafa5-l-min10}"
BENCHMARK_ID="${BENCHMARK_ID:-$(basename "$BENCHMARK_DIR")}"
GO_OBO="${GO_OBO:-$ROOT/data/benchmarks/cafa5/go-basic.obo}"
IA_FILE="${IA_FILE:-$ROOT/data/benchmarks/cafa5/IA.txt}"

MEMMAP_STORE="${MEMMAP_STORE:-$ROOT/data/embedding_store/profuse-cafa5-esm1b-residue-all-trimmed-memmap}"

ACTION="${ACTION:-all}"          # train | infer | evaluate | all
SPLIT="${SPLIT:-test}"           # val | test
EPOCHS="${EPOCHS:-5}"
SEED="${SEED:-1}"
BATCH_SIZE="${BATCH_SIZE:-4}"
NUM_WORKERS="${NUM_WORKERS:-2}"
INFER_BATCH_SIZE="${INFER_BATCH_SIZE:-4}"
INFER_NUM_WORKERS="${INFER_NUM_WORKERS:-4}"
BENCHMARK_CPUS="${BENCHMARK_CPUS:-8}"
OBJECTIVE="${OBJECTIVE:-bce}"
TRAINER_ACCELERATOR="${TRAINER_ACCELERATOR:-auto}"

if [[ -n "${ASPECT:-}" ]]; then
  ASPECTS=("$ASPECT")
else
  ASPECTS=(${ASPECTS:-MFO BPO CCO})
fi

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

[[ -x "$PYTHON_BIN" ]] || die "Python not executable: $PYTHON_BIN"
[[ -d "$BENCHMARK_DIR" ]] || die "Missing benchmark dir: $BENCHMARK_DIR"
[[ -f "$GO_OBO" ]] || die "Missing GO OBO: $GO_OBO"
[[ -d "$MEMMAP_STORE" ]] || die "Missing residue memmap store: $MEMMAP_STORE"
[[ -f "$MEMMAP_STORE/embeddings_index.json" ]] || die "Missing memmap index: $MEMMAP_STORE/embeddings_index.json"

# IA_FILE=""
# for candidate in "$BENCHMARK_DIR/IA_computed.txt" "$BENCHMARK_DIR/IA.txt" "$BENCHMARK_DIR/ia.txt"; do
#   if [[ -f "$candidate" ]]; then
#     IA_FILE="$candidate"
#     break
#   fi
# done

IA_ARGS=()
if [[ -n "$IA_FILE" ]]; then
  IA_ARGS=(--ia-file "$IA_FILE")
fi

TEST_SUBSET_ARGS=()
if [[ -f "$BENCHMARK_DIR/${SPLIT}.csv" ]]; then
  TEST_SUBSET_ARGS=(--test-subset-manifest "$BENCHMARK_DIR/${SPLIT}.csv")
fi

for ASPECT in "${ASPECTS[@]}"; do
  RUN="protein_go_term_bert_decoder_anc2vec_${OBJECTIVE}_${BENCHMARK_ID}_${ASPECT,,}_seed${SEED}"
  MODEL_DIR="$ROOT/models/$BENCHMARK_ID/$ASPECT/$RUN"
  PRED_DIR="$ROOT/predictions/$BENCHMARK_ID/$RUN/$SPLIT"
  PRED_CSV="$PRED_DIR/predictions_${ASPECT}_${RUN}.csv"
  RESULT_DIR="$ROOT/results/$BENCHMARK_ID/$RUN/$SPLIT/${ASPECT,,}"

  echo
  echo "=== $BENCHMARK_ID / $ASPECT / $RUN ==="
  echo "memmap_store=$MEMMAP_STORE"

  if run_step train; then
    echo "--- Train ---"
    CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON_BIN" -m profuse.train \
      model=protein_go_term_decoder_anc2vec \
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
      model.featuriser.cfg.precomputed_cfg.backend=memmap \
      model.featuriser.cfg.precomputed_cfg.cache_dir="$MEMMAP_STORE" \
      model.featuriser.cfg.precomputed_cfg.base_name=embeddings \
      model.featuriser.cfg.precomputed_cfg.build_if_missing=false \
      optimizer.optimizer.lr=1e-4 \
      trainer.max_epochs="$EPOCHS" \
      trainer.accelerator="$TRAINER_ACCELERATOR" \
      +trainer.accumulate_grad_batches=4 \
      +trainer.gradient_clip_val=0.5 \
      hydra.run.dir="$MODEL_DIR" \
      exp_name="$RUN" \
      objective="$OBJECTIVE" \
      seed="$SEED" \
      test=false
  fi

  if run_step infer; then
    echo "--- Inference: $SPLIT ---"
    mkdir -p "$PRED_DIR"

    CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON_BIN" -m profuse.inference \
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
      inference.device=cuda \
      inference.map_location=cuda:0 \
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
