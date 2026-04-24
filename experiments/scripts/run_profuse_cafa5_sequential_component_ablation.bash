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

RUN_PREPARE_DATA="${RUN_PREPARE_DATA:-${PREPARE_DATA:-0}}"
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
BENCHMARKS="${BENCHMARKS:-${BENCHMARK_SET:-min10 random_tv}}"
COMPONENTS="${COMPONENTS:-${COMPONENT_SET:-protein_embedding_mlp protein_go_fusion}}"

MIN10_ID="${MIN10_ID:-profuse-cafa5-l-min10}"
RANDOM_TV_ID="${RANDOM_TV_ID:-${MIN10_ID}_random_tv}"

MIN10_DIR="${MIN10_DIR:-$ROOT/data/benchmarks/$MIN10_ID}"
RANDOM_TV_DIR="${RANDOM_TV_DIR:-$ROOT/data/benchmarks/$RANDOM_TV_ID}"
CAFA5_BASE_DIR="${CAFA5_BASE_DIR:-$ROOT/data/benchmarks/profuse-cafa5}"

CAFA5_EMBED_DIR="${CAFA5_EMBED_DIR:-$ROOT/data/embeddings/profuse-cafa5-esm1b-all}"
CAFA5_OBO="${CAFA5_OBO:-$ROOT/data/benchmarks/cafa5/Train/go-basic.obo}"
CAFA5_IA="${CAFA5_IA:-$ROOT/data/benchmarks/cafa5/IA.txt}"

run_cmd() {
  if [[ "$DRY_RUN" == "1" ]]; then
    printf 'DRY_RUN: '
    printf '%q ' "$@"
    printf '\n'
  else
    "$@"
  fi
}

[[ "$BENCHMARKS" == "all" ]] && BENCHMARKS="min10 random_tv"
[[ "$COMPONENTS" == "all" ]] && COMPONENTS="protein_embedding_mlp protein_go_fusion"

echo "ROOT=$ROOT"
echo "ASPECTS=$ASPECTS"
echo "BENCHMARKS=$BENCHMARKS"
echo "COMPONENTS=$COMPONENTS"
echo "EPOCHS=$EPOCHS"
echo "GPU=$GPU"
echo "RUN_PREPARE_DATA=$RUN_PREPARE_DATA"
echo "RUN_TRAIN=$RUN_TRAIN"
echo "RUN_INFER=$RUN_INFER"
echo "RUN_EVAL=$RUN_EVAL"
echo "CAFA5_EMBED_DIR=$CAFA5_EMBED_DIR"
echo "CAFA5_OBO=$CAFA5_OBO"
echo "CAFA5_IA=$CAFA5_IA"

if [[ "$RUN_PREPARE_DATA" == "1" || "$DRY_RUN" == "1" ]]; then
  if [[ "$DRY_RUN" == "1" || ! -d "$CAFA5_BASE_DIR" ]]; then
    run_cmd "$PYTHON_BIN" -m profuse.data_pipeline pipeline=cafa5
  fi

  if [[ "$DRY_RUN" == "1" || ! -d "$MIN10_DIR" ]]; then
    run_cmd profuse create-dataset \
      --benchmark profuse-cafa5 \
      --name "$MIN10_ID" \
      --support-threshold 10 \
      --output-dir "$ROOT/data" \
      --output-format hdf5
  fi

  if [[ "$DRY_RUN" == "1" || ! -d "$RANDOM_TV_DIR" ]]; then
    run_cmd profuse create-split random \
      --dataset "$MIN10_DIR" \
      --preserve-test \
      --seed 42 \
      --output "$RANDOM_TV_DIR"
  fi
fi

if [[ "$DRY_RUN" != "1" ]]; then
  [[ -d "$CAFA5_EMBED_DIR" ]] || { echo "Missing embedding dir: $CAFA5_EMBED_DIR" >&2; exit 1; }
  [[ -f "$CAFA5_EMBED_DIR/manifest.json" ]] || { echo "Missing embedding manifest: $CAFA5_EMBED_DIR/manifest.json" >&2; exit 1; }
  [[ -f "$CAFA5_OBO" ]] || { echo "Missing GO OBO: $CAFA5_OBO" >&2; exit 1; }
fi

for BENCHMARK in $BENCHMARKS; do
  case "$BENCHMARK" in
    min10)
      BENCHMARK_ID="$MIN10_ID"
      BENCHMARK_DIR="$MIN10_DIR"
      OBJECTIVE="bce"
      ;;
    random_tv|random)
      BENCHMARK_ID="$RANDOM_TV_ID"
      BENCHMARK_DIR="$RANDOM_TV_DIR"
      OBJECTIVE="zlpr"
      ;;
    *)
      echo "Unknown BENCHMARK: $BENCHMARK" >&2
      echo "Use: min10, random_tv, or all" >&2
      exit 1
      ;;
  esac

  if [[ "$DRY_RUN" != "1" ]]; then
    [[ -d "$BENCHMARK_DIR" ]] || { echo "Missing benchmark dir: $BENCHMARK_DIR" >&2; exit 1; }
  fi

  for COMPONENT in $COMPONENTS; do
    case "$COMPONENT" in
      protein_embedding_mlp|mlp)
        COMPONENT=protein_embedding_mlp
        MODEL_CONFIG=protein_embedding_mlp
        FEATURISER_PREFIX=model.featuriser.precomputed_cfg
        ;;
      protein_go_fusion|fusion)
        COMPONENT=protein_go_fusion
        MODEL_CONFIG=protein_go_fusion_precomputed
        FEATURISER_PREFIX=model.featuriser.cfg.precomputed_cfg
        ;;
      *)
        echo "Unknown COMPONENT: $COMPONENT" >&2
        echo "Use: protein_embedding_mlp, protein_go_fusion, mlp, fusion, or all" >&2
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

      RUN="$COMPONENT"
      [[ "$OBJECTIVE" == "zlpr" ]] && RUN="${RUN}_zlpr"
      RUN="${RUN}_${BENCHMARK_ID}_${ASPECT_DIR}"

      MODEL_DIR="$ROOT/models/$BENCHMARK_ID/$ASPECT/$RUN"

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
          hydra.run.dir="$MODEL_DIR" \
          exp_name="$RUN" \
          test=false \
          objective="$OBJECTIVE"
      fi

      for SPLIT in val test; do
        PRED_CSV="$ROOT/predictions/$BENCHMARK_ID/$RUN/$SPLIT/predictions_${ASPECT}_${RUN}.csv"

        if [[ "$RUN_INFER" == "1" ]]; then
          echo "--- Inference: split=$SPLIT output=$PRED_CSV ---"
          run_cmd env CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON_BIN" -m profuse.inference \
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
          RESULT_DIR="$ROOT/results/$BENCHMARK_ID/$RUN/$SPLIT/$ASPECT_DIR"
          echo "--- Evaluate: split=$SPLIT save_dir=$RESULT_DIR ---"
          run_cmd profuse benchmark run \
            "$BENCHMARK_DIR" \
            "$PRED_CSV" \
            --split "$SPLIT" \
            --go-obo "$CAFA5_OBO" \
            --ia-file "$CAFA5_IA" \
            --n-cpu "$BENCHMARK_CPUS" \
            --save-dir "$RESULT_DIR"
        fi
      done
    done
  done
done
