#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNNER="${SCRIPT_DIR}/../../../run/train_and_benchmark_splits.sh"

exec "${RUNNER}" \
  --model structgnn \
  --dataset pdb \
  --benchmark-task pdbch \
  --benchmark-id pdbch \
  --run-tag structgnn \
  --exp-prefix structgnn_pdbch \
  --max-epochs 100 \
  --batch-size 32 \
  --go-obo data/raw/go/2020-06-01/go-basic.obo \
  --train-override-bpo dataset.num_classes=1943 \
  --train-override-cco dataset.num_classes=320 \
  "$@"
