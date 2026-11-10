#!/usr/bin/env bash

# One-condition ESM1b-MLP runner for CAFA3/CAFA5 min10 data-ontology drift.
# Set variables, train, infer, evaluate.
#
# Examples:
#   CONDITION=ref_d3o3_min10 ASPECT=MFO bash experiments/scripts/meanpoolmlp/run_meanpoolmlp_cafa3_cafa5_drift.sh
#   CONDITION=ref_d5o5_min10 ASPECT=BPO bash experiments/scripts/meanpoolmlp/run_meanpoolmlp_cafa3_cafa5_drift.sh
#   CONDITION=d3o3_to_d5o5_min10 ASPECT=CCO DRY_RUN=1 bash experiments/scripts/meanpoolmlp/run_meanpoolmlp_cafa3_cafa5_drift.sh
#   CONDITION=ref_d3o3_min10 ASPECT=MFO SEED=1 bash experiments/scripts/meanpoolmlp/run_meanpoolmlp_cafa3_cafa5_drift.sh
#
# The protein embeddings are the per-protein means over the ESM-1b residue
# embeddings (experiments/paper_reproduction.md, Section 2).

set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"   # default: the repository root
cd "$ROOT"

CONDITION="${CONDITION:-${1:-ref_d3o3_min10}}"
ASPECT="${ASPECT:-${2:-MFO}}"
EPOCHS="${EPOCHS:-50}"
SEED="${SEED:-}"
DRY_RUN="${DRY_RUN:-0}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

RUN_TRAIN="${RUN_TRAIN:-1}"
RUN_INFER="${RUN_INFER:-1}"
RUN_EVAL="${RUN_EVAL:-1}"

TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-128}"
INFERENCE_BATCH_SIZE="${INFERENCE_BATCH_SIZE:-128}"
NUM_WORKERS="${NUM_WORKERS:-4}"
TRAINER_ACCELERATOR="${TRAINER_ACCELERATOR:-auto}"
DEVICE="${DEVICE:-auto}"
MAP_LOCATION="${MAP_LOCATION:-auto}"
BENCHMARK_CPUS="${BENCHMARK_CPUS:-8}"

CAFA3_DATASET_ID="${CAFA3_DATASET_ID:-profuse-cafa3-l-min10}"
CAFA5_DATASET_ID="${CAFA5_DATASET_ID:-profuse-cafa5-l-min10}"

CAFA3_DIR="${CAFA3_DIR:-$ROOT/data/benchmarks/$CAFA3_DATASET_ID}"
CAFA5_DIR="${CAFA5_DIR:-$ROOT/data/benchmarks/$CAFA5_DATASET_ID}"
CAFA5_BASE_DIR="${CAFA5_BASE_DIR:-$ROOT/data/benchmarks/profuse-cafa5}"

CAFA3_OBO="${CAFA3_OBO:-$ROOT/data/benchmarks/cafa3/go.obo}"
CAFA5_OBO="${CAFA5_OBO:-$ROOT/data/benchmarks/cafa5/go-basic.obo}"

CAFA3_IA="${CAFA3_IA:-$ROOT/data/benchmarks/cafa3/IA_computed.txt}"
CAFA5_IA="${CAFA5_IA:-$ROOT/data/benchmarks/cafa5/IA.txt}"

CAFA3_EMBED_DIR="${CAFA3_EMBED_DIR:-$ROOT/data/embeddings/cafa3-esm1b-all-residuemean}"
CAFA5_EMBED_DIR="${CAFA5_EMBED_DIR:-$ROOT/data/embeddings/profuse-cafa5-esm1b-all-residuemean}"

run_cmd() {
  if [[ "$DRY_RUN" == "1" ]]; then
    printf 'DRY_RUN: '
    printf '%q ' "$@"
    printf '\n'
  else
    "$@"
  fi
}

case "$ASPECT" in
  MFO) ASPECT_DIR=mfo ;;
  BPO) ASPECT_DIR=bpo ;;
  CCO) ASPECT_DIR=cco ;;
  *) echo "ASPECT must be MFO, BPO, or CCO; got: $ASPECT" >&2; exit 1 ;;
esac

# Prepare min10 datasets if they do not exist.
if [[ "$DRY_RUN" == "1" || ! -d "$CAFA3_DIR" ]]; then
  run_cmd profuse create-dataset \
    --benchmark cafa3 \
    --name "$CAFA3_DATASET_ID" \
    --support-threshold 10 \
    --test-targets annotated \
    --output-dir "$ROOT/data" \
    --output-format hdf5
fi

if [[ "$DRY_RUN" == "1" || ! -d "$CAFA5_BASE_DIR" ]]; then
  run_cmd "$PYTHON_BIN" -m profuse.data_pipeline pipeline=cafa5
fi

if [[ "$DRY_RUN" == "1" || ! -d "$CAFA5_DIR" ]]; then
  run_cmd profuse create-dataset \
    --benchmark profuse-cafa5 \
    --name "$CAFA5_DATASET_ID" \
    --support-threshold 10 \
    --test-targets annotated \
    --output-dir "$ROOT/data" \
    --output-format hdf5
fi

# Select the train/test dataset and ontology pair.
case "$CONDITION" in
  ref_d3o3_min10)
    TRAIN_DATASET_GROUP=cafa3
    TRAIN_DATASET_ID="$CAFA3_DATASET_ID"
    TRAIN_DIR="$CAFA3_DIR"
    TRAIN_OBO="$CAFA3_OBO"
    TRAIN_EMBED_DIR="$CAFA3_EMBED_DIR"

    TEST_DATASET_ID="$CAFA3_DATASET_ID"
    TEST_DIR="$CAFA3_DIR"
    TEST_OBO="$CAFA3_OBO"
    TEST_IA="$CAFA3_IA"
    TEST_EMBED_DIR="$CAFA3_EMBED_DIR"
    ENFORCE_LABEL_SPACE_MATCH=true
    ;;

  d3o5_min10)
    TRAIN_DATASET_GROUP=cafa3
    TRAIN_DATASET_ID="${CAFA3_DATASET_ID}_obo5"
    TRAIN_DIR="$CAFA3_DIR"
    TRAIN_OBO="$CAFA5_OBO"
    TRAIN_EMBED_DIR="$CAFA3_EMBED_DIR"

    TEST_DATASET_ID="$CAFA3_DATASET_ID"
    TEST_DIR="$CAFA3_DIR"
    TEST_OBO="$CAFA5_OBO"
    TEST_IA="$CAFA5_IA"
    TEST_EMBED_DIR="$CAFA3_EMBED_DIR"
    ENFORCE_LABEL_SPACE_MATCH=true
    ;;

  d3o3_to_d5o5_min10)
    TRAIN_DATASET_GROUP=cafa3
    TRAIN_DATASET_ID="$CAFA3_DATASET_ID"
    TRAIN_DIR="$CAFA3_DIR"
    TRAIN_OBO="$CAFA3_OBO"
    TRAIN_EMBED_DIR="$CAFA3_EMBED_DIR"

    TEST_DATASET_ID="$CAFA5_DATASET_ID"
    TEST_DIR="$CAFA5_DIR"
    TEST_OBO="$CAFA5_OBO"
    TEST_IA="$CAFA5_IA"
    TEST_EMBED_DIR="$CAFA5_EMBED_DIR"
    ENFORCE_LABEL_SPACE_MATCH=false
    ;;

  ref_d5o5_min10)
    TRAIN_DATASET_GROUP=profuse-cafa5
    TRAIN_DATASET_ID="$CAFA5_DATASET_ID"
    TRAIN_DIR="$CAFA5_DIR"
    TRAIN_OBO="$CAFA5_OBO"
    TRAIN_EMBED_DIR="$CAFA5_EMBED_DIR"

    TEST_DATASET_ID="$CAFA5_DATASET_ID"
    TEST_DIR="$CAFA5_DIR"
    TEST_OBO="$CAFA5_OBO"
    TEST_IA="$CAFA5_IA"
    TEST_EMBED_DIR="$CAFA5_EMBED_DIR"
    ENFORCE_LABEL_SPACE_MATCH=true
    ;;

  *)
    echo "Unknown CONDITION: $CONDITION" >&2
    echo "Use: ref_d3o3_min10, d3o5_min10, d3o3_to_d5o5_min10, ref_d5o5_min10" >&2
    exit 1
    ;;
esac

# Head selection:
# - CAFA3 min10: common_mlp_deep for all aspects.
# - CAFA5 min10: common_mlp_deep for MFO/CCO, common_mlp_large for BPO.
if [[ "$TRAIN_DATASET_ID" == "$CAFA5_DATASET_ID" && "$ASPECT" == "BPO" ]]; then
  HEAD_PRESET=common_mlp_large
  HEAD_HIDDEN_DIMS='[1024,512]'
  HEAD_DROPOUT=0.2
else
  HEAD_PRESET=common_mlp_deep
  HEAD_HIDDEN_DIMS='[512,512]'
  HEAD_DROPOUT=0.1
fi

SEED_TAG=""
if [[ -n "$SEED" ]]; then
  SEED_TAG="_seed${SEED}"
fi

RUN="esm1b_mlp_${HEAD_PRESET}_${CONDITION}${SEED_TAG}_${ASPECT_DIR}"
MODEL_DIR="$ROOT/models/$TRAIN_DATASET_ID/$ASPECT/$RUN/checkpoints"
PRED_FILE="$ROOT/predictions/$CONDITION/$RUN/test/predictions_${ASPECT}_${RUN}.csv"
RESULT_DIR="$ROOT/results/$CONDITION/$RUN/test/$ASPECT_DIR"

echo "CONDITION=$CONDITION"
echo "ASPECT=$ASPECT"
echo "TRAIN_DATASET_ID=$TRAIN_DATASET_ID"
echo "TRAIN_OBO=$TRAIN_OBO"
echo "TEST_DATASET_ID=$TEST_DATASET_ID"
echo "TEST_OBO=$TEST_OBO"
echo "TEST_IA=$TEST_IA"
echo "HEAD_PRESET=$HEAD_PRESET"
echo "SEED=${SEED:-none}"
echo "RUN=$RUN"
echo "RUN_TRAIN=$RUN_TRAIN"
echo "RUN_INFER=$RUN_INFER"
echo "RUN_EVAL=$RUN_EVAL"

TRAIN_SEED_ARGS=()
if [[ -n "$SEED" ]]; then
  TRAIN_SEED_ARGS=(seed="$SEED")
fi

# Train.
if [[ "$RUN_TRAIN" == "1" ]]; then
  run_cmd "$PYTHON_BIN" -m profuse.train \
    model=esm_precomputed_preset \
    dataset="$TRAIN_DATASET_GROUP" \
    dataset.source="$TRAIN_DIR" \
    dataset.format=null \
    dataset.dataset_name=null \
    dataset.download_if_missing=false \
    dataset.go_obo_path="$TRAIN_OBO" \
    dataset.aspect="$ASPECT" \
    dataset.batch_size="$TRAIN_BATCH_SIZE" \
    dataset.num_workers="$NUM_WORKERS" \
    model.aspect="$ASPECT" \
    model.featuriser.precomputed_cfg.manifest_path="$TRAIN_EMBED_DIR/manifest.json" \
    model.featuriser.precomputed_cfg.cache_dir="$TRAIN_EMBED_DIR" \
    model.featuriser.precomputed_cfg.local_dir="$TRAIN_EMBED_DIR" \
    model.head.hidden_dims="$HEAD_HIDDEN_DIMS" \
    model.head.dropout="$HEAD_DROPOUT" \
    trainer.max_epochs="$EPOCHS" \
    trainer.accelerator="$TRAINER_ACCELERATOR" \
    "${TRAIN_SEED_ARGS[@]}" \
    hydra.run.dir="$ROOT/models/$TRAIN_DATASET_ID/$ASPECT/$RUN" \
    exp_name="$RUN" \
    test=false
fi

# Cross-dataset inference needs the checkpoint config to use the target
# embedding manifest. This keeps the original checkpoint untouched.
INFERENCE_MODEL_DIR="$MODEL_DIR"
if [[ "$RUN_INFER" == "1" && "$TRAIN_EMBED_DIR" != "$TEST_EMBED_DIR" ]]; then
  INFERENCE_MODEL_DIR="$ROOT/.runtime_model_configs/$CONDITION/$ASPECT/$RUN"
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "DRY_RUN: patch config $MODEL_DIR -> $INFERENCE_MODEL_DIR with $TEST_EMBED_DIR"
  else
    mkdir -p "$INFERENCE_MODEL_DIR"
    ln -sfn "$(realpath "$MODEL_DIR/best_model.ckpt")" "$INFERENCE_MODEL_DIR/best_model.ckpt"
    "$PYTHON_BIN" - "$MODEL_DIR/config.yaml" "$INFERENCE_MODEL_DIR/config.yaml" "$TEST_EMBED_DIR" <<'PY'
import sys
from omegaconf import OmegaConf

src, dst, embed_dir = sys.argv[1:4]
cfg = OmegaConf.load(src)
pcfg = cfg.model.featuriser.precomputed_cfg
pcfg.manifest_path = f"{embed_dir}/manifest.json"
pcfg.cache_dir = embed_dir
pcfg.local_dir = embed_dir
OmegaConf.save(cfg, dst)
PY
  fi
fi

# Inference.
if [[ "$RUN_INFER" == "1" ]]; then
  run_cmd "$PYTHON_BIN" -m profuse.inference \
    inference.model_source=local \
    inference.model_dir="$INFERENCE_MODEL_DIR" \
    inference.model_filename=best_model.ckpt \
    inference.source=dataset \
    inference.split=test \
    inference.map_location="$MAP_LOCATION" \
    inference.device="$DEVICE" \
    inference.batch_size="$INFERENCE_BATCH_SIZE" \
    inference.num_workers="$NUM_WORKERS" \
    inference.enforce_label_space_match="$ENFORCE_LABEL_SPACE_MATCH" \
    inference.output_csv="$PRED_FILE" \
    +inference.dataset.source="$TEST_DIR" \
    +inference.dataset.format=null \
    +inference.dataset.dataset_name=null \
    +inference.dataset.download_if_missing=false \
    +inference.dataset.go_obo_path="$TEST_OBO" \
    +inference.dataset.aspect="$ASPECT" \
    +inference.dataset.transform_labels=true \
    +inference.dataset.report_stats=true \
    +inference.dataset.dataset_type=sequence
fi

# Evaluation.
if [[ "$RUN_EVAL" == "1" ]]; then
  run_cmd profuse benchmark run \
    "$TEST_DIR" \
    "$PRED_FILE" \
    --split test \
    --go-obo "$TEST_OBO" \
    --ia-file "$TEST_IA" \
    --n-cpu "$BENCHMARK_CPUS" \
    --save-dir "$RESULT_DIR"
fi
