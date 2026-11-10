#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNNER="${SCRIPT_DIR}/../../../run/train_and_benchmark_splits.sh"

exec "${RUNNER}" \
  --model deepgoplus \
  --dataset cafa3 \
  --benchmark-task cafa3 \
  --benchmark-id cafa3 \
  --run-tag deepgoplus_s10 \
  --exp-prefix deepgoplus_onehot_cafa3_bce_s10 \
  --train-override "dataset.source=${PROFUSE_DATA_DIR:-data}/benchmarks/profuse-cafa3-l-min10" \
  --train-override dataset.format=split_proteins \
  --train-override dataset.dataset_name=profuse-cafa3-l-min10 \
  --train-override dataset.download_if_missing=false \
  --train-override dataset.num_classes=null \
  --train-override dataset.go_obo_path=go.obo \
  "$@"
