#!/usr/bin/env bash

# 2×2 ablation: architecture (MLP vs Fusion) × loss (BCE vs ZLPR).
#
# Tests the hypothesis that ZLPR's benefit is conditional on the architecture
# leaving the ranking problem unsolved (fusion models) rather than solving it
# implicitly (per-term MLP classifiers).
#
# Both conditions use the same split (random_tv) so the loss is the only
# variable that changes between rows of each architecture group.
#
# Examples:
#   DRY_RUN=1 bash experiments/scripts/run_ranking_loss_arch_ablation.sh
#   ASPECT=MFO GPU=0 bash experiments/scripts/run_ranking_loss_arch_ablation.sh
#   ASPECTS="MFO BPO CCO" GPU=1 bash experiments/scripts/run_ranking_loss_arch_ablation.sh
#   OBJECTIVES=bce bash experiments/scripts/run_ranking_loss_arch_ablation.sh
#   COMPONENTS=fusion bash experiments/scripts/run_ranking_loss_arch_ablation.sh

set -euo pipefail

ROOT="${ROOT:-$(pwd)}"
cd "$ROOT"

export PYTHONUNBUFFERED=1

PYTHON_BIN="${PYTHON_BIN:-python3}"
GPU="${GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
DRY_RUN="${DRY_RUN:-0}"

RUN_PREPARE_DATA="${RUN_PREPARE_DATA:-0}"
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
OBJECTIVES="${OBJECTIVES:-bce zlpr}"
COMPONENTS="${COMPONENTS:-mlp fusion}"

MIN10_ID="${MIN10_ID:-profuse-cafa5-l-min10}"
BENCHMARK_ID="${BENCHMARK_ID:-${MIN10_ID}_random_tv}"
BENCHMARK_DIR="${BENCHMARK_DIR:-$ROOT/data/benchmarks/$BENCHMARK_ID}"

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

[[ "$COMPONENTS" == "all" ]] && COMPONENTS="mlp fusion"
[[ "$OBJECTIVES" == "all" ]] && OBJECTIVES="bce zlpr"

echo "ROOT=$ROOT"
echo "ASPECTS=$ASPECTS"
echo "OBJECTIVES=$OBJECTIVES"
echo "COMPONENTS=$COMPONENTS"
echo "BENCHMARK_ID=$BENCHMARK_ID"
echo "EPOCHS=$EPOCHS"
echo "GPU=$GPU"
echo "RUN_PREPARE_DATA=$RUN_PREPARE_DATA"
echo "RUN_TRAIN=$RUN_TRAIN"
echo "RUN_INFER=$RUN_INFER"
echo "RUN_EVAL=$RUN_EVAL"
echo "CAFA5_EMBED_DIR=$CAFA5_EMBED_DIR"

# --------------------------------------------------------------------------- #
# Optional data preparation
# --------------------------------------------------------------------------- #

if [[ "$RUN_PREPARE_DATA" == "1" || "$DRY_RUN" == "1" ]]; then
  if [[ "$DRY_RUN" == "1" || ! -d "$CAFA5_BASE_DIR" ]]; then
    run_cmd "$PYTHON_BIN" -m profuse.data_pipeline pipeline=cafa5
  fi

  MIN10_DIR="$ROOT/data/benchmarks/$MIN10_ID"
  if [[ "$DRY_RUN" == "1" || ! -d "$MIN10_DIR" ]]; then
    run_cmd profuse create-dataset \
      --benchmark profuse-cafa5 \
      --name "$MIN10_ID" \
      --support-threshold 10 \
      --output-dir "$ROOT/data" \
      --output-format hdf5
  fi

  if [[ "$DRY_RUN" == "1" || ! -d "$BENCHMARK_DIR" ]]; then
    run_cmd profuse create-split random \
      --dataset "$MIN10_DIR" \
      --preserve-test \
      --seed 42 \
      --output "$BENCHMARK_DIR"
  fi
fi

if [[ "$DRY_RUN" != "1" ]]; then
  [[ -d "$BENCHMARK_DIR" ]]              || { echo "Missing benchmark dir: $BENCHMARK_DIR" >&2; exit 1; }
  [[ -d "$CAFA5_EMBED_DIR" ]]            || { echo "Missing embedding dir: $CAFA5_EMBED_DIR" >&2; exit 1; }
  [[ -f "$CAFA5_EMBED_DIR/manifest.json" ]] || { echo "Missing manifest: $CAFA5_EMBED_DIR/manifest.json" >&2; exit 1; }
  [[ -f "$CAFA5_OBO" ]]                  || { echo "Missing GO OBO: $CAFA5_OBO" >&2; exit 1; }
fi

# --------------------------------------------------------------------------- #
# Main grid: OBJECTIVE × COMPONENT × ASPECT
# --------------------------------------------------------------------------- #

for OBJECTIVE in $OBJECTIVES; do
  case "$OBJECTIVE" in
    bce|zlpr) ;;
    *) echo "Unknown OBJECTIVE: $OBJECTIVE (use bce or zlpr)" >&2; exit 1 ;;
  esac

  for COMPONENT in $COMPONENTS; do
    case "$COMPONENT" in
      mlp|protein_esm1b_mlp)
        COMPONENT_KEY=protein_esm1b_mlp
        MODEL_CONFIG=component_protein_esm1b
        ;;
      fusion|protein_esm1b_go_fusion)
        COMPONENT_KEY=protein_esm1b_go_fusion
        MODEL_CONFIG=component_protein_esm1b_go_latent
        ;;
      *)
        echo "Unknown COMPONENT: $COMPONENT (use mlp or fusion)" >&2; exit 1
        ;;
    esac

    for ASPECT in $ASPECTS; do
      case "$ASPECT" in
        MFO) ASPECT_DIR=mfo ;;
        BPO) ASPECT_DIR=bpo ;;
        CCO) ASPECT_DIR=cco ;;
        *) echo "ASPECT must be MFO, BPO, or CCO; got: $ASPECT" >&2; exit 1 ;;
      esac

      RUN="${COMPONENT_KEY}_${OBJECTIVE}_${BENCHMARK_ID}_${ASPECT_DIR}"
      MODEL_DIR="$ROOT/models/$BENCHMARK_ID/$ASPECT/$RUN"

      echo
      echo "=== component=$COMPONENT_KEY objective=$OBJECTIVE aspect=$ASPECT run=$RUN ==="

      # ------------------------------------------------------------------ #
      # Train
      # ------------------------------------------------------------------ #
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
          model.featuriser.cfg.precomputed_cfg.manifest_path="$CAFA5_EMBED_DIR/manifest.json" \
          model.featuriser.cfg.precomputed_cfg.cache_dir="$CAFA5_EMBED_DIR" \
          model.featuriser.cfg.precomputed_cfg.local_dir="$CAFA5_EMBED_DIR" \
          trainer.max_epochs="$EPOCHS" \
          trainer.accelerator="$TRAINER_ACCELERATOR" \
          hydra.run.dir="$MODEL_DIR" \
          exp_name="$RUN" \
          objective="$OBJECTIVE" \
          test=false
      fi

      # ------------------------------------------------------------------ #
      # Infer + Eval
      # ------------------------------------------------------------------ #
      for SPLIT in val test; do
        PRED_CSV="$ROOT/predictions/$BENCHMARK_ID/$RUN/$SPLIT/predictions_${ASPECT}_${RUN}.csv"

        if [[ "$RUN_INFER" == "1" ]]; then
          echo "--- Inference: split=$SPLIT ---"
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
