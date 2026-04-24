#!/usr/bin/env bash
set -euo pipefail

ROOT="/cta/users/guludogan/profuse"
cd "$ROOT"

export PYTHONUNBUFFERED=1
GPU="${GPU:-2}"
EPOCHS="${EPOCHS:-50}"
CAFA3_EMBED_DIR="${CAFA3_EMBED_DIR:-$ROOT/data/embeddings/cafa3-esm1b-all}"

ASPECTS=("MFO" "BPO" "CCO")
SPLIT="test"


BENCHMARK_DIRS=(
  "$ROOT/data/benchmarks/profuse-cafa3-l-min10_random_tv"
  "$ROOT/data/benchmarks/profuse-cafa3-l-min10_seqsim_s30_tv"
  "$ROOT/data/benchmarks/profuse-cafa3-l-min50_random_tv"
  "$ROOT/data/benchmarks/profuse-cafa3-l-min50_seqsim_s30_tv"
)

pick_head() {
  local bench_id="$1"
  case "$bench_id" in
    *min10*)
      HEAD_PRESET="common_mlp_deep"
      HEAD_HIDDEN_DIMS='[512,512]'
      HEAD_DROPOUT="0.1"
      ;;
    *min50*)
      HEAD_PRESET="common_mlp"
      HEAD_HIDDEN_DIMS='[512]'
      HEAD_DROPOUT="0.1"
      ;;
    *)
      echo "Unknown benchmark type for head selection: $bench_id" >&2
      exit 1
      ;;
  esac
}

for BENCHMARK_DIR in "${BENCHMARK_DIRS[@]}"; do
  if [[ ! -d "$BENCHMARK_DIR" ]]; then
    echo "Missing benchmark dir: $BENCHMARK_DIR" >&2
    exit 1
  fi

  BENCHMARK_ID="$(basename "$BENCHMARK_DIR")"
  GO_OBO="$BENCHMARK_DIR/go.obo"
  IA_FILE="$BENCHMARK_DIR/IA_computed.txt"

  [[ -f "$GO_OBO" ]] || { echo "Missing OBO: $GO_OBO" >&2; exit 1; }
  [[ -f "$IA_FILE" ]] || { echo "Missing IA file: $IA_FILE" >&2; exit 1; }

  pick_head "$BENCHMARK_ID"

  echo
  echo "=== Benchmark: $BENCHMARK_ID ==="
  echo "head=$HEAD_PRESET hidden_dims=$HEAD_HIDDEN_DIMS dropout=$HEAD_DROPOUT"

  for ASPECT in "${ASPECTS[@]}"; do
    RUN="esm1b_mlp_preset_${HEAD_PRESET}_${BENCHMARK_ID}_${ASPECT,,}"

    echo
    echo "--- Train: $BENCHMARK_ID / $ASPECT ---"

    CUDA_VISIBLE_DEVICES="$GPU" python -m profuse.train \
      model=esm_precomputed_preset \
      dataset=cafa3 \
      dataset.source="$BENCHMARK_DIR" \
      dataset.format=null \
      dataset.dataset_name="$BENCHMARK_ID" \
      dataset.download_if_missing=false \
      dataset.go_obo_path="$GO_OBO" \
      dataset.aspect="$ASPECT" \
      model.aspect="$ASPECT" \
      model.featuriser.precomputed_cfg.manifest_path="$CAFA3_EMBED_DIR/manifest.json" \
      model.featuriser.precomputed_cfg.cache_dir="$CAFA3_EMBED_DIR" \
      model.featuriser.precomputed_cfg.local_dir="$CAFA3_EMBED_DIR" \
      model.head.hidden_dims="$HEAD_HIDDEN_DIMS" \
      model.head.dropout="$HEAD_DROPOUT" \
      trainer.max_epochs="$EPOCHS" \
      exp_name="$RUN" \
      test=false

    OUT_CSV="$ROOT/predictions/$BENCHMARK_ID/$RUN/$SPLIT/predictions_${ASPECT}_${RUN}.csv"
    mkdir -p "$(dirname "$OUT_CSV")"

    echo "--- Inference: $BENCHMARK_ID / $ASPECT / $SPLIT ---"

    CUDA_VISIBLE_DEVICES="$GPU" python -m profuse.inference \
    inference.model_dir="$ROOT/models/$BENCHMARK_ID/$ASPECT/$RUN" \
    inference.model_filename=checkpoints/best_model.ckpt \
    inference.source=dataset \
    inference.split="$SPLIT" \
    inference.output_csv="$OUT_CSV"

    TEST_CSV="$ROOT/predictions/$BENCHMARK_ID/$RUN/test/predictions_${ASPECT}_${RUN}.csv"
    TEST_SAVE_DIR="$ROOT/results/$BENCHMARK_ID/$RUN/test/${ASPECT,,}"

    echo "--- Evaluate test: $BENCHMARK_ID / $ASPECT ---"

    profuse benchmark run \
      "$BENCHMARK_DIR" \
      "$TEST_CSV" \
      --split test \
      --go-obo "$GO_OBO" \
      --ia-file "$IA_FILE" \
      --test-subset-manifest "$BENCHMARK_DIR/test.csv" \
      --save-dir "$TEST_SAVE_DIR"
  done
done
