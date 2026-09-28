#!/usr/bin/env bash
set -euo pipefail

# GO representation ablation on profuse-cafa5-l-min10 with the latent
# protein-GO fusion model. Defaults reproduce the 3 x 2 matrix:
#   anc2vec / index / SBERT  x  BCE / BCEClass
#
# Examples:
#   DRY_RUN=1 ASPECTS=MFO SEED=1 bash experiments/scripts/run_profuse_cafa5_go_component_ablation.sh
#   GPU=0 SEED=1 ASPECTS="BPO CCO MFO" bash experiments/scripts/run_profuse_cafa5_go_component_ablation.sh

ROOT="${ROOT:-$(pwd)}"
cd "$ROOT"

export PYTHONUNBUFFERED=1

PYTHON_BIN="${PYTHON_BIN:-python3}"
GPU="${GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
DRY_RUN="${DRY_RUN:-0}"

RUN_TRAIN="${RUN_TRAIN:-1}"
RUN_INFER="${RUN_INFER:-1}"
RUN_EVAL="${RUN_EVAL:-1}"

EPOCHS="${EPOCHS:-50}"
SEED="${SEED:-}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-128}"
INFERENCE_BATCH_SIZE="${INFERENCE_BATCH_SIZE:-128}"
NUM_WORKERS="${NUM_WORKERS:-4}"
TRAINER_ACCELERATOR="${TRAINER_ACCELERATOR:-auto}"
DEVICE="${DEVICE:-auto}"
MAP_LOCATION="${MAP_LOCATION:-auto}"
BENCHMARK_CPUS="${BENCHMARK_CPUS:-8}"

ASPECTS="${ASPECTS:-${ASPECT:-MFO}}"
GO_EMBEDDINGS="${GO_EMBEDDINGS:-${GO_EMBS:-anc2vec index sbert}}"
OBJECTIVES="${OBJECTIVES:-bce bceclass}"
SPLITS="${SPLITS:-val test}"

BENCHMARK_ID="${BENCHMARK_ID:-profuse-cafa5-l-min10}"
BENCHMARK_DIR="${BENCHMARK_DIR:-$ROOT/data/benchmarks/$BENCHMARK_ID}"

CAFA5_EMBED_DIR="${CAFA5_EMBED_DIR:-$ROOT/data/embeddings/profuse-cafa5-esm1b-all}"
ANC2VEC_GO_EMBED_DIR="${ANC2VEC_GO_EMBED_DIR:-$ROOT/data/embeddings/profuse-cafa5-anc2vec-go}"
CAFA5_OBO="${CAFA5_OBO:-$ROOT/data/benchmarks/cafa5/go-basic.obo}"
CAFA5_IA="${CAFA5_IA:-$ROOT/data/benchmarks/cafa5/IA.txt}"

MODELS_ROOT="${MODELS_ROOT:-$ROOT/models}"
PREDICTIONS_ROOT="${PREDICTIONS_ROOT:-$ROOT/predictions}"
RESULTS_ROOT="${RESULTS_ROOT:-$ROOT/results}"

# frequency = training proteins per term (benchmark train split); ia:0-0 selects IA == 0.
TERM_FILTERS="${TERM_FILTERS:-frequency:0-10;frequency:10-20;frequency:20-50;frequency:50-100;frequency:100-max;ia:0-0;ia:0-1;ia:1-2;ia:2-4;ia:4-max;depth:0-4;depth:4-7;depth:7-10;depth:10-max}"

run_cmd() {
  if [[ "$DRY_RUN" == "1" ]]; then
    printf 'DRY_RUN:'
    printf ' %q' "$@"
    printf '\n'
  else
    "$@"
  fi
}

require_file() {
  [[ "$DRY_RUN" == "1" || -f "$1" ]] || { echo "Missing file: $1" >&2; exit 1; }
}

require_dir() {
  [[ "$DRY_RUN" == "1" || -d "$1" ]] || { echo "Missing dir: $1" >&2; exit 1; }
}

normalise_aspect() {
  case "${1^^}" in
    BPO|CCO|MFO) printf '%s\n' "${1^^}" ;;
    *) echo "ASPECT must be BPO, CCO, or MFO; got: $1" >&2; exit 1 ;;
  esac
}

normalise_go_embedding() {
  case "${1,,}" in
    anc2vec|fusion_anc2vec|protein_go_fusion_anc2vec)
      printf 'anc2vec\n'
      ;;
    index|indices|precomputed|onehot|learned|learned_index|protein_go_fusion|fusion)
      printf 'precomputed\n'
      ;;
    sbert|fusion_sbert|protein_go_fusion_sbert)
      printf 'sbert\n'
      ;;
    all)
      printf 'anc2vec precomputed sbert\n'
      ;;
    *)
      echo "Unknown GO embedding: $1" >&2
      echo "Use one of: anc2vec, index, precomputed, sbert, all" >&2
      exit 1
      ;;
  esac
}

model_for_go_embedding() {
  case "$1" in
    anc2vec) printf 'protein_go_fusion_anc2vec\n' ;;
    precomputed) printf 'protein_go_fusion_precomputed\n' ;;
    sbert) printf 'protein_go_fusion_sbert\n' ;;
    *) echo "Unknown normalized GO embedding: $1" >&2; exit 1 ;;
  esac
}

validate_objective() {
  case "${1,,}" in
    bce|bceclass) printf '%s\n' "${1,,}" ;;
    *) echo "OBJECTIVES supports bce and bceclass for this ablation; got: $1" >&2; exit 1 ;;
  esac
}

echo "ROOT=$ROOT"
echo "BENCHMARK_ID=$BENCHMARK_ID"
echo "ASPECTS=$ASPECTS"
echo "GO_EMBEDDINGS=$GO_EMBEDDINGS"
echo "OBJECTIVES=$OBJECTIVES"
echo "SPLITS=$SPLITS"
echo "SEED=${SEED:-none}"
echo "EPOCHS=$EPOCHS"
echo "GPU=$GPU"
echo "MODELS_ROOT=$MODELS_ROOT"
echo "PREDICTIONS_ROOT=$PREDICTIONS_ROOT"
echo "RESULTS_ROOT=$RESULTS_ROOT"

require_dir "$BENCHMARK_DIR"
require_dir "$CAFA5_EMBED_DIR"
require_file "$CAFA5_EMBED_DIR/manifest.json"
require_file "$CAFA5_OBO"
require_file "$CAFA5_IA"

TRAIN_SEED_ARGS=()
SEED_TAG=""
if [[ -n "$SEED" ]]; then
  TRAIN_SEED_ARGS=(seed="$SEED")
  SEED_TAG="_seed${SEED}"
fi

EXPANDED_GO_EMBEDDINGS=()
for RAW_GO_EMB in $GO_EMBEDDINGS; do
  for NORMALIZED in $(normalise_go_embedding "$RAW_GO_EMB"); do
    EXPANDED_GO_EMBEDDINGS+=("$NORMALIZED")
  done
done

for RAW_OBJECTIVE in $OBJECTIVES; do
  OBJECTIVE="$(validate_objective "$RAW_OBJECTIVE")"

  for GO_EMBEDDING in "${EXPANDED_GO_EMBEDDINGS[@]}"; do
    MODEL_CONFIG="$(model_for_go_embedding "$GO_EMBEDDING")"
    FEATURISER_PREFIX="model.featuriser.cfg.precomputed_cfg"
    MODEL_EXTRA_ARGS=()

    if [[ "$GO_EMBEDDING" == "anc2vec" ]]; then
      require_dir "$ANC2VEC_GO_EMBED_DIR"
      require_file "$ANC2VEC_GO_EMBED_DIR/embeddings.parquet"
      require_file "$ANC2VEC_GO_EMBED_DIR/term2id.json"
      MODEL_EXTRA_ARGS=(
        "model.go_featuriser.local_dir=$ANC2VEC_GO_EMBED_DIR"
        "model.go_featuriser.term2id=$ANC2VEC_GO_EMBED_DIR/term2id.json"
      )
    fi

    for RAW_ASPECT in $ASPECTS; do
      ASPECT="$(normalise_aspect "$RAW_ASPECT")"
      ASPECT_DIR="${ASPECT,,}"
      RUN="go_protein_go_fusion_${GO_EMBEDDING}_${OBJECTIVE}_${ASPECT_DIR}${SEED_TAG}"
      MODEL_DIR="$MODELS_ROOT/$BENCHMARK_ID/$ASPECT/$RUN"

      echo
      echo "=== go_embedding=$GO_EMBEDDING objective=$OBJECTIVE aspect=$ASPECT run=$RUN ==="

      if [[ "$RUN_TRAIN" == "1" ]]; then
        run_cmd env CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON_BIN" -m profuse.train \
          model="$MODEL_CONFIG" \
          dataset=profuse-cafa5 \
          dataset.source="$BENCHMARK_DIR" \
          dataset.format=null \
          dataset.dataset_name="$BENCHMARK_ID" \
          dataset.download_if_missing=false \
          dataset.go_obo_path="$CAFA5_OBO" \
          dataset.aspect="$ASPECT" \
          dataset.batch_size="$TRAIN_BATCH_SIZE" \
          dataset.num_workers="$NUM_WORKERS" \
          "$FEATURISER_PREFIX.manifest_path=$CAFA5_EMBED_DIR/manifest.json" \
          "$FEATURISER_PREFIX.cache_dir=$CAFA5_EMBED_DIR" \
          "$FEATURISER_PREFIX.local_dir=$CAFA5_EMBED_DIR" \
          trainer.max_epochs="$EPOCHS" \
          trainer.accelerator="$TRAINER_ACCELERATOR" \
          scheduler=plateau \
          hydra.run.dir="$MODEL_DIR" \
          exp_name="$RUN" \
          test=false \
          objective="$OBJECTIVE" \
          "${TRAIN_SEED_ARGS[@]}" \
          "${MODEL_EXTRA_ARGS[@]}"
      fi

      for SPLIT in $SPLITS; do
        PRED_CSV="$PREDICTIONS_ROOT/$RUN/$SPLIT/predictions_${ASPECT}_${RUN}.csv"

        if [[ "$RUN_INFER" == "1" ]]; then
          echo "--- Inference: split=$SPLIT output=$PRED_CSV ---"
          run_cmd env CUDA_VISIBLE_DEVICES="$GPU" HYDRA_FULL_ERROR=1 "$PYTHON_BIN" -m profuse.inference \
            inference.model_source=local \
            inference.model_dir="$MODEL_DIR/checkpoints" \
            inference.model_filename=best_model.ckpt \
            inference.source=dataset \
            inference.split="$SPLIT" \
            inference.map_location="$MAP_LOCATION" \
            inference.device="$DEVICE" \
            inference.batch_size="$INFERENCE_BATCH_SIZE" \
            inference.num_workers="$NUM_WORKERS" \
            inference.output_csv="$PRED_CSV"
        fi

        if [[ "$RUN_EVAL" == "1" ]]; then
          RESULT_DIR="$RESULTS_ROOT/$RUN/$SPLIT/$ASPECT_DIR"
          echo "--- Evaluate: split=$SPLIT save_dir=$RESULT_DIR ---"
          run_cmd profuse benchmark run \
            "$BENCHMARK_DIR" \
            "$PRED_CSV" \
            --split "$SPLIT" \
            --go-obo "$CAFA5_OBO" \
            --ia-file "$CAFA5_IA" \
            --n-cpu "$BENCHMARK_CPUS" \
            --term-filters "$TERM_FILTERS" \
            --save-dir "$RESULT_DIR"
        fi
      done
    done
  done
done
