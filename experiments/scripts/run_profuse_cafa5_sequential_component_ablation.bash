#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Run profuse-cafa5 sequential component ablations.

Environment:
  ROOT              Repository root. Defaults to git root or current directory.
  ASPECTS           Space-separated aspects. Default: MFO.
  EPOCHS            Trainer max epochs. Default: 50.
  CAFA5_EMBED_DIR   Pooled ESM1b embedding directory.
  CAFA5_OBO         CAFA5 GO OBO path.
  PREPARE_DATA      Set to 1 to create min10 and random_tv datasets first.
  BENCHMARK_SET     all, min10, or random_tv. Default: all.
  COMPONENT_SET     all, protein_embedding_mlp, or protein_go_fusion. Default: all.
  STAGES            Space-separated stages: train infer eval. Default: train infer eval.

Options:
  --dry-run         Print commands without running them.
  -h, --help        Show this help.
EOF
}

DRY_RUN=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "${ROOT:-}" ]]; then
  if git rev-parse --show-toplevel >/dev/null 2>&1; then
    ROOT=$(git rev-parse --show-toplevel)
  else
    ROOT=$PWD
  fi
fi

ASPECTS=${ASPECTS:-MFO}
EPOCHS=${EPOCHS:-50}
PREPARE_DATA=${PREPARE_DATA:-0}
BENCHMARK_SET=${BENCHMARK_SET:-all}
COMPONENT_SET=${COMPONENT_SET:-all}
STAGES=${STAGES:-"train infer eval"}

CAFA5_EMBED_DIR=${CAFA5_EMBED_DIR:-$ROOT/data/embeddings/profuse-cafa5-esm1b-all}
CAFA5_OBO=${CAFA5_OBO:-$ROOT/data/benchmarks/cafa5/Train/go-basic.obo}

MIN10_ID=${MIN10_ID:-profuse-cafa5-l-min10}
RANDOM_TV_ID=${RANDOM_TV_ID:-${MIN10_ID}_random_tv}
MIN10_DIR=$ROOT/data/benchmarks/$MIN10_ID
RANDOM_TV_DIR=$ROOT/data/benchmarks/$RANDOM_TV_ID

run_cmd() {
  printf '+'
  printf ' %q' "$@"
  printf '\n'
  if [[ "$DRY_RUN" == 0 ]]; then
    "$@"
  fi
}

contains_word() {
  local needle=$1
  local haystack=$2
  [[ " $haystack " == *" $needle "* ]]
}

prepare_data() {
  run_cmd profuse create-dataset \
    --benchmark profuse-cafa5 \
    --name "$MIN10_ID" \
    --support-threshold 10 \
    --output-dir "$ROOT/data" \
    --output-format hdf5

  run_cmd profuse create-split random \
    --dataset "$MIN10_DIR" \
    --preserve-test \
    --seed 42 \
    --output "$RANDOM_TV_DIR"
}

component_config() {
  case "$1" in
    protein_embedding_mlp)
      printf '%s\n' protein_embedding_mlp
      ;;
    protein_go_fusion)
      printf '%s\n' protein_go_fusion_precomputed
      ;;
    *)
      echo "Unknown component: $1" >&2
      exit 2
      ;;
  esac
}

selected_components() {
  case "$COMPONENT_SET" in
    all)
      printf '%s\n' protein_embedding_mlp protein_go_fusion
      ;;
    protein_embedding_mlp|protein_go_fusion)
      printf '%s\n' "$COMPONENT_SET"
      ;;
    *)
      echo "Unknown COMPONENT_SET: $COMPONENT_SET" >&2
      exit 2
      ;;
  esac
}

selected_benchmarks() {
  case "$BENCHMARK_SET" in
    all)
      printf '%s\n' min10 random_tv
      ;;
    min10|random_tv)
      printf '%s\n' "$BENCHMARK_SET"
      ;;
    *)
      echo "Unknown BENCHMARK_SET: $BENCHMARK_SET" >&2
      exit 2
      ;;
  esac
}

benchmark_values() {
  case "$1" in
    min10)
      printf '%s\t%s\t%s\n' "$MIN10_ID" "$MIN10_DIR" bce
      ;;
    random_tv)
      printf '%s\t%s\t%s\n' "$RANDOM_TV_ID" "$RANDOM_TV_DIR" zlpr
      ;;
    *)
      echo "Unknown benchmark key: $1" >&2
      exit 2
      ;;
  esac
}

run_name_for() {
  local component_name=$1
  local objective_name=$2
  local benchmark_id=$3
  local aspect=$4

  local run_name=$component_name
  if [[ "$objective_name" == "zlpr" ]]; then
    run_name=${run_name}_zlpr
  fi
  printf '%s\n' "${run_name}_${benchmark_id}_${aspect,,}"
}

train_one() {
  local benchmark_id=$1
  local benchmark_dir=$2
  local component_name=$3
  local model_config=$4
  local objective_name=$5
  local aspect=$6
  local run_name
  run_name=$(run_name_for "$component_name" "$objective_name" "$benchmark_id" "$aspect")

  local cmd=(
    python -m profuse.train
    "model=$model_config"
    dataset=profuse-cafa5
    "dataset.source=$benchmark_dir"
    dataset.format=null
    "dataset.dataset_name=$benchmark_id"
    dataset.download_if_missing=false
    "dataset.go_obo_path=$CAFA5_OBO"
    "dataset.aspect=$aspect"
    "model.featuriser.precomputed_cfg.manifest_path=$CAFA5_EMBED_DIR/manifest.json"
    "model.featuriser.precomputed_cfg.cache_dir=$CAFA5_EMBED_DIR"
    "model.featuriser.precomputed_cfg.local_dir=$CAFA5_EMBED_DIR"
    "trainer.max_epochs=$EPOCHS"
    "exp_name=$run_name"
    test=false
  )

  if [[ "$component_name" == "protein_go_fusion" ]]; then
    cmd=(
      python -m profuse.train
      "model=$model_config"
      dataset=profuse-cafa5
      "dataset.source=$benchmark_dir"
      dataset.format=null
      "dataset.dataset_name=$benchmark_id"
      dataset.download_if_missing=false
      "dataset.go_obo_path=$CAFA5_OBO"
      "dataset.aspect=$aspect"
      "model.featuriser.cfg.precomputed_cfg.manifest_path=$CAFA5_EMBED_DIR/manifest.json"
      "model.featuriser.cfg.precomputed_cfg.cache_dir=$CAFA5_EMBED_DIR"
      "model.featuriser.cfg.precomputed_cfg.local_dir=$CAFA5_EMBED_DIR"
      "trainer.max_epochs=$EPOCHS"
      "exp_name=$run_name"
      test=false
    )
  fi

  if [[ "$objective_name" == "zlpr" ]]; then
    cmd+=(objective=zlpr)
  fi

  run_cmd "${cmd[@]}"
}

infer_one() {
  local benchmark_id=$1
  local component_name=$2
  local objective_name=$3
  local aspect=$4
  local split=$5
  local run_name
  run_name=$(run_name_for "$component_name" "$objective_name" "$benchmark_id" "$aspect")

  run_cmd python -m profuse.inference \
    "inference.model_dir=$ROOT/models/$benchmark_id/$aspect/$run_name" \
    inference.model_filename=checkpoints/best_model.ckpt \
    inference.source=dataset \
    "inference.split=$split" \
    "inference.output_csv=$ROOT/predictions/$benchmark_id/$run_name/$split/predictions_${aspect}_${run_name}.csv"
}

eval_one() {
  local benchmark_id=$1
  local benchmark_dir=$2
  local component_name=$3
  local objective_name=$4
  local aspect=$5
  local split=$6
  local run_name
  run_name=$(run_name_for "$component_name" "$objective_name" "$benchmark_id" "$aspect")

  run_cmd profuse benchmark run \
    "$benchmark_dir" \
    "$ROOT/predictions/$benchmark_id/$run_name/$split/predictions_${aspect}_${run_name}.csv" \
    --split "$split" \
    --go-obo "$CAFA5_OBO" \
    --test-subset-manifest "$benchmark_dir/test.csv" \
    --save-dir "$ROOT/results/$benchmark_id/$run_name/$split/${aspect,,}"
}

cd "$ROOT"

if [[ "$PREPARE_DATA" == 1 ]]; then
  prepare_data
fi

for benchmark_key in $(selected_benchmarks); do
  IFS=$'\t' read -r benchmark_id benchmark_dir objective_name < <(benchmark_values "$benchmark_key")
  for component_name in $(selected_components); do
    model_config=$(component_config "$component_name")
    for aspect in $ASPECTS; do
      if contains_word train "$STAGES"; then
        train_one "$benchmark_id" "$benchmark_dir" "$component_name" "$model_config" "$objective_name" "$aspect"
      fi
      if contains_word infer "$STAGES"; then
        infer_one "$benchmark_id" "$component_name" "$objective_name" "$aspect" val
        infer_one "$benchmark_id" "$component_name" "$objective_name" "$aspect" test
      fi
      if contains_word eval "$STAGES"; then
        eval_one "$benchmark_id" "$benchmark_dir" "$component_name" "$objective_name" "$aspect" test
      fi
    done
  done
done
