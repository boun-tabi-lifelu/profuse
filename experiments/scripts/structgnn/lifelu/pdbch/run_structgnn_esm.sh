#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNNER="${SCRIPT_DIR}/../../../run/train_and_benchmark_splits.sh"

exec "${RUNNER}" \
  --model structgnn_esm \
  --dataset pdb \
  --benchmark-task pdbch \
  --benchmark-id pdbch \
  --run-tag structgnn_esm1b \
  --exp-prefix structgnn_esm1b_pdbch \
  --max-epochs 100 \
  --batch-size 32 \
  --go-obo data/raw/go/2020-06-01/go-basic.obo \
  --train-override +dataset.featurize_in_dataloader=true \
  --train-override dataset.num_workers=8 \
  --train-override-bpo dataset.num_classes=1943 \
  --train-override-cco dataset.num_classes=320 \
  "$@"
