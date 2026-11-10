#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNNER="${SCRIPT_DIR}/../../../run/ensemble_and_benchmark_splits.sh"

exec "${RUNNER}" \
  --dataset cafa3 \
  --benchmark-task cafa3 \
  --benchmark-id cafa3 \
  --run-tag deepgoplus_mmseqs2_ensemble_s50 \
  --exp-prefix deepgoplus_s50_mmseqs2_ensemble_cafa3 \
  --ensemble-members-prefix cafa3_deepgoplus_mmseqs2_s50 \
  --ensemble-override +dataset.support_threshold=50 \
  --ensemble-override-mfo ensemble_members.members.0.model.load_dir=models/profuse-cafa3-l-min50/MFO/deepgoplus_onehot_cafa3_bce_s50_mfo/checkpoints \
  --ensemble-override-bpo ensemble_members.members.0.model.load_dir=models/profuse-cafa3-l-min50/BPO/deepgoplus_onehot_cafa3_bce_s50_bpo/checkpoints \
  --ensemble-override-cco ensemble_members.members.0.model.load_dir=models/profuse-cafa3-l-min50/CCO/deepgoplus_onehot_cafa3_bce_s50_cco/checkpoints \
  "$@"
