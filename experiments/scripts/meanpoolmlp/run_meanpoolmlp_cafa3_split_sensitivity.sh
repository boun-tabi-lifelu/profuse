#!/usr/bin/env bash
set -euo pipefail

# Train MeanPoolMLP (ESM-1b residue means) on the four CAFA3 repartitions, predict
# the test proteins and score them (experiments/paper_reproduction.md, Sections 3.8, 4, 5).
#
#   [SEED=1] bash experiments/scripts/meanpoolmlp/run_meanpoolmlp_cafa3_split_sensitivity.sh
#
# Select the GPU with CUDA_VISIBLE_DEVICES. ROOT (default: the repository root)
# and PYTHON_BIN (default: python) can be set in the environment.

ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
cd "$ROOT"

export PYTHONUNBUFFERED=1
EPOCHS="${EPOCHS:-50}"
CAFA3_EMBED_DIR="${CAFA3_EMBED_DIR:-$ROOT/data/embeddings/cafa3-esm1b-all-residuemean}"
SEED="${SEED:-}"   # empty: no seed= (seed null, the paper's "seed 0" run); N: seed=N
# Prediction and scoring as in experiments/paper_reproduction.md, Sections 4-5 (CAFA3):
# predict the unrestricted release of each repartition, score against the
# unrestricted CAFA3 test set with the seq_30 view.
RELEASE_ROOT="${RELEASE_ROOT:-$ROOT/data/releases_unrestricted/staging}"
CAFA3_OBO="${CAFA3_OBO:-$ROOT/data/benchmarks/cafa3/go.obo}"
CAFA3_IA="${CAFA3_IA:-$ROOT/data/benchmarks/cafa3/IA_computed.txt}"
SCORE_GT="${SCORE_GT:-$RELEASE_ROOT/profuse-cafa3-L-min10/test_annotations.tsv}"
SCORE_MANIFEST="${SCORE_MANIFEST:-$ROOT/data/scoring/cafa3_manifest.csv}"
N_CPU="${N_CPU:-4}"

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

[[ -f "$SCORE_GT" ]] || { echo "Missing CAFA3 test annotations: $SCORE_GT" >&2; exit 1; }
[[ -f "$SCORE_MANIFEST" ]] || { echo "Missing $SCORE_MANIFEST (build it as in experiments/paper_reproduction.md, Section 5)" >&2; exit 1; }

for BENCHMARK_DIR in "${BENCHMARK_DIRS[@]}"; do
  if [[ ! -d "$BENCHMARK_DIR" ]]; then
    echo "Missing benchmark dir: $BENCHMARK_DIR" >&2
    exit 1
  fi

  BENCHMARK_ID="$(basename "$BENCHMARK_DIR")"
  GO_OBO="$BENCHMARK_DIR/go.obo"
  RELEASE_DIR="$RELEASE_ROOT/${BENCHMARK_ID/-l-min/-L-min}"   # e.g. profuse-cafa3-L-min10_random_tv

  [[ -f "$GO_OBO" ]] || { echo "Missing OBO: $GO_OBO" >&2; exit 1; }
  [[ -d "$RELEASE_DIR" ]] || { echo "Missing unrestricted release: $RELEASE_DIR" >&2; exit 1; }

  pick_head "$BENCHMARK_ID"

  echo
  echo "=== Benchmark: $BENCHMARK_ID ==="
  echo "head=$HEAD_PRESET hidden_dims=$HEAD_HIDDEN_DIMS dropout=$HEAD_DROPOUT"

  for ASPECT in "${ASPECTS[@]}"; do
    RUN="esm1b_mlp_preset_${HEAD_PRESET}_${BENCHMARK_ID}_${ASPECT,,}${SEED:+_seed$SEED}"

    echo
    echo "--- Train: $BENCHMARK_ID / $ASPECT ---"

    "$PYTHON_BIN" -m profuse.train \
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
      ${SEED:+seed="$SEED"} \
      exp_name="$RUN" \
      test=false

    OUT_CSV="$ROOT/predictions/$BENCHMARK_ID/$RUN/$SPLIT/predictions_${ASPECT}_${RUN}.csv"
    mkdir -p "$(dirname "$OUT_CSV")"

    echo "--- Inference: $BENCHMARK_ID / $ASPECT / $SPLIT ---"

    "$PYTHON_BIN" -m profuse.inference \
    inference.model_dir="$ROOT/models/$BENCHMARK_ID/$ASPECT/$RUN" \
    inference.model_filename=checkpoints/best_model.ckpt \
    inference.source=dataset \
    inference.split="$SPLIT" \
    inference.enforce_label_space_match=false \
    inference.output_csv="$OUT_CSV" \
    +inference.dataset.source="$RELEASE_DIR" \
    +inference.dataset.format=null \
    +inference.dataset.dataset_name=null \
    +inference.dataset.download_if_missing=false \
    +inference.dataset.go_obo_path="$CAFA3_OBO" \
    +inference.dataset.aspect="$ASPECT" \
    +inference.dataset.transform_labels=true \
    +inference.dataset.dataset_type=sequence

    TEST_SAVE_DIR="$ROOT/results/$BENCHMARK_ID/$RUN/test/${ASPECT,,}"

    echo "--- Evaluate test: $BENCHMARK_ID / $ASPECT ---"

    profuse evaluate \
      "$SCORE_GT" \
      "$OUT_CSV" \
      --go-obo "$CAFA3_OBO" \
      --ia-file "$CAFA3_IA" \
      --test-subset-manifest "$SCORE_MANIFEST" \
      --test-subset seq_30 \
      --th-step 0.001 \
      --exclude-generic True \
      --allow-orphans False \
      --n-cpu "$N_CPU" \
      --save-dir "$TEST_SAVE_DIR"
  done
done
