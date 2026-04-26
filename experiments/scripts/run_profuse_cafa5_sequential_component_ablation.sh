#!/usr/bin/env bash

# Sequential component ablation runner for profuse-cafa5 min10 data.
# Set variables, optionally prepare datasets, train, infer, evaluate.
#
# Examples:
#   ASPECT=MFO DRY_RUN=1 bash experiments/scripts/run_profuse_cafa5_sequential_component_ablation.bash
#   ASPECTS="MFO BPO CCO" GPU=0 bash experiments/scripts/run_profuse_cafa5_sequential_component_ablation.bash
#   BENCHMARKS=min10 COMPONENTS=protein_go_fusion RUN_INFER=0 RUN_EVAL=0 bash experiments/scripts/run_profuse_cafa5_sequential_component_ablation.bash

set -euo pipefail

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
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-128}"
INFERENCE_BATCH_SIZE="${INFERENCE_BATCH_SIZE:-128}"
NUM_WORKERS="${NUM_WORKERS:-4}"
TRAINER_ACCELERATOR="${TRAINER_ACCELERATOR:-auto}"
DEVICE="${DEVICE:-auto}"
MAP_LOCATION="${MAP_LOCATION:-auto}"
BENCHMARK_CPUS="${BENCHMARK_CPUS:-8}"

ASPECTS="${ASPECTS:-${ASPECT:-MFO}}"

BENCHMARK_ID="${BENCHMARK_ID:-profuse-cafa5-l-min10}"
BENCHMARK_DIR="${BENCHMARK_DIR:-$ROOT/data/benchmarks/$BENCHMARK_ID}"
COMPONENTS="${COMPONENTS:-${COMPONENT_SET:-protein_embedding_mlp protein_go_fusion}}"

OBJECTIVES="${OBJECTIVES:-bce zlpr}"

CAFA5_BASE_DIR="${CAFA5_BASE_DIR:-$ROOT/data/benchmarks/profuse-cafa5}"

CAFA5_EMBED_DIR="${CAFA5_EMBED_DIR:-$ROOT/data/embeddings/profuse-cafa5-esm1b-all}"
ANC2VEC_GO_EMBED_DIR="${ANC2VEC_GO_EMBED_DIR:-$ROOT/data/embeddings/profuse-cafa5-anc2vec-go}"
CAFA5_OBO="${CAFA5_OBO:-$ROOT/data/benchmarks/cafa5/go-basic.obo}"
CAFA5_IA="${CAFA5_IA:-$ROOT/data/benchmarks/cafa5/IA.txt}"
TERM_FILTERS="${TERM_FILTERS:-frequency:10-20;frequency:20-50;frequency:50-100;frequency:100-max;depth:0-4;depth:4-7;depth:7-10;depth:10-max}"

run_cmd() {
  if [[ "$DRY_RUN" == "1" ]]; then
    printf 'DRY_RUN: '
    printf '%q ' "$@"
    printf '\n'
  else
    "$@"
  fi
}

[[ "$COMPONENTS" == "all" ]] && COMPONENTS="protein_embedding_mlp protein_go_fusion protein_go_fusion_sbert protein_go_fusion_anc2vec protein_go_residual_fusion_anc2vec"

echo "ROOT=$ROOT"
echo "ASPECTS=$ASPECTS"
echo "COMPONENTS=$COMPONENTS"
echo "OBJECTIVES=$OBJECTIVES"
echo "EPOCHS=$EPOCHS"
echo "GPU=$GPU"
echo "RUN_TRAIN=$RUN_TRAIN"
echo "RUN_INFER=$RUN_INFER"
echo "RUN_EVAL=$RUN_EVAL"
echo "CAFA5_EMBED_DIR=$CAFA5_EMBED_DIR"
echo "ANC2VEC_GO_EMBED_DIR=$ANC2VEC_GO_EMBED_DIR"
echo "CAFA5_OBO=$CAFA5_OBO"
echo "CAFA5_IA=$CAFA5_IA"

if [[ "$DRY_RUN" != "1" ]]; then
  [[ -d "$CAFA5_EMBED_DIR" ]] || { echo "Missing embedding dir: $CAFA5_EMBED_DIR" >&2; exit 1; }
  [[ -f "$CAFA5_EMBED_DIR/manifest.json" ]] || { echo "Missing embedding manifest: $CAFA5_EMBED_DIR/manifest.json" >&2; exit 1; }
  [[ -f "$CAFA5_OBO" ]] || { echo "Missing GO OBO: $CAFA5_OBO" >&2; exit 1; }
fi


for OBJECTIVE in $OBJECTIVES; do
  for COMPONENT in $COMPONENTS; do
    MODEL_EXTRA_ARGS=()
    case "$COMPONENT" in
      protein_embedding_mlp|mlp)
        COMPONENT=protein_embedding_mlp
        MODEL_CONFIG=protein_embedding_mlp
        FEATURISER_PREFIX=model.featuriser.cfg.precomputed_cfg
        ;;
      protein_go_fusion|fusion)
        COMPONENT=protein_go_fusion
        MODEL_CONFIG=protein_go_fusion_precomputed
        FEATURISER_PREFIX=model.featuriser.cfg.precomputed_cfg
        ;;
      protein_go_fusion_matched_head|fusion_matched_head|fusion_matched)
        COMPONENT=protein_go_fusion_matched_head
        MODEL_CONFIG=protein_go_fusion_precomputed_matched_head
        FEATURISER_PREFIX=model.featuriser.cfg.precomputed_cfg
        ;;
      protein_go_fusion_sbert|fusion_sbert|sbert)
        COMPONENT=protein_go_fusion_sbert
        MODEL_CONFIG=protein_go_fusion_sbert
        FEATURISER_PREFIX=model.featuriser.cfg.precomputed_cfg
        ;;
      protein_go_fusion_anc2vec|fusion_anc2vec|anc2vec)
        COMPONENT=protein_go_fusion_anc2vec
        MODEL_CONFIG=protein_go_fusion_anc2vec
        FEATURISER_PREFIX=model.featuriser.cfg.precomputed_cfg
        MODEL_EXTRA_ARGS=(
          "model.go_featuriser.local_dir=$ANC2VEC_GO_EMBED_DIR"
          "model.go_featuriser.term2id=$ANC2VEC_GO_EMBED_DIR/term2id.json"
        )
        if [[ "$DRY_RUN" != "1" ]]; then
          [[ -d "$ANC2VEC_GO_EMBED_DIR" ]] || { echo "Missing anc2vec GO embedding dir: $ANC2VEC_GO_EMBED_DIR" >&2; exit 1; }
          [[ -f "$ANC2VEC_GO_EMBED_DIR/embeddings.parquet" ]] || { echo "Missing anc2vec GO parquet: $ANC2VEC_GO_EMBED_DIR/embeddings.parquet" >&2; exit 1; }
          [[ -f "$ANC2VEC_GO_EMBED_DIR/term2id.json" ]] || { echo "Missing anc2vec GO term2id: $ANC2VEC_GO_EMBED_DIR/term2id.json" >&2; exit 1; }
        fi
        ;;
      protein_go_residual_fusion_anc2vec|residual_fusion_anc2vec|residual_anc2vec)
        COMPONENT=protein_go_residual_fusion_anc2vec
        MODEL_CONFIG=protein_go_residual_fusion_anc2vec
        FEATURISER_PREFIX=model.featuriser.cfg.precomputed_cfg
        MODEL_EXTRA_ARGS=(
          "model.go_featuriser.local_dir=$ANC2VEC_GO_EMBED_DIR"
          "model.go_featuriser.term2id=$ANC2VEC_GO_EMBED_DIR/term2id.json"
        )
        if [[ "$DRY_RUN" != "1" ]]; then
          [[ -d "$ANC2VEC_GO_EMBED_DIR" ]] || { echo "Missing anc2vec GO embedding dir: $ANC2VEC_GO_EMBED_DIR" >&2; exit 1; }
          [[ -f "$ANC2VEC_GO_EMBED_DIR/embeddings.parquet" ]] || { echo "Missing anc2vec GO parquet: $ANC2VEC_GO_EMBED_DIR/embeddings.parquet" >&2; exit 1; }
          [[ -f "$ANC2VEC_GO_EMBED_DIR/term2id.json" ]] || { echo "Missing anc2vec GO term2id: $ANC2VEC_GO_EMBED_DIR/term2id.json" >&2; exit 1; }
        fi
        ;;
      *)
        echo "Unknown COMPONENT: $COMPONENT" >&2
        echo "Use: protein_embedding_mlp, protein_go_fusion, protein_go_fusion_matched_head, protein_go_fusion_sbert, protein_go_fusion_anc2vec, protein_go_residual_fusion_anc2vec, mlp, fusion, fusion_matched_head, fusion_sbert, sbert, fusion_anc2vec, anc2vec, residual_fusion_anc2vec, residual_anc2vec, or all" >&2
        exit 1
        ;;
    esac

    for ASPECT in $ASPECTS; do
      case "$ASPECT" in
        MFO) ASPECT_DIR=mfo ;;
        BPO) ASPECT_DIR=bpo ;;
        CCO) ASPECT_DIR=cco ;;
        *) echo "ASPECT must be MFO, BPO, or CCO; got: $ASPECT" >&2; exit 1 ;;
      esac

      RUN="${COMPONENT}_${OBJECTIVE}_${ASPECT_DIR}"

      [[ "$OBJECTIVE" == "zlpr" ]] && RUN="${RUN}_zlpr"


      MODEL_DIR="$ROOT/models/$RUN"

      echo
      echo "=== model=$MODEL_CONFIG objective=$OBJECTIVE benchmark=$BENCHMARK_ID aspect=$ASPECT run=$RUN ==="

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
          "${MODEL_EXTRA_ARGS[@]}"
      fi

      for SPLIT in val test; do
        PRED_CSV="$ROOT/predictions/$RUN/$SPLIT/predictions_${ASPECT}_${RUN}.csv"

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
          RESULT_DIR="$ROOT/results/$RUN/$SPLIT/$ASPECT_DIR"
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
