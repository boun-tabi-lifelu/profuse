#!/usr/bin/env bash

# DeepGOPlus on CAFA3: the weighted-sum combination of ProteinCNN (one-hot)
# with an alignment baseline (DIAMOND, as in DeepGOPlus, or MMseqs2) across
# MFO/BPO/CCO, then benchmark each aspect (run/ensemble_and_benchmark_splits.sh;
# members in experiments/configs/ensemble_members/cafa3_deepgoplus_<homology>[_s50]_<aspect>.yaml).
#
# Usage: run_deepgoplus_cafa3.sh <diamond|mmseqs2> [support_threshold] [runner args...]
#   bash experiments/scripts/deepgoplus/run_deepgoplus_cafa3.sh diamond
#   bash experiments/scripts/deepgoplus/run_deepgoplus_cafa3.sh mmseqs2 50 --dry-run
#
# Inputs: the ProteinCNN runs of proteincnn/run_proteincnn_onehot.sh (cafa3
# deepgoplus_vanilla, or deepgoplus_s50 50, which trains on
# profuse-cafa3-l-min50) and the baseline predictions of
# diamond/run_diamond_cafa3.sh or mmseqs2/run_mmseqs2_cafa3.sh. Member configs
# exist for no threshold and 50.

set -euo pipefail

usage() {
  echo "Usage: $0 <diamond|mmseqs2> [support_threshold: 50] [runner args...]" >&2
}

HOMOLOGY="${1:-}"
case "${HOMOLOGY}" in
  diamond|mmseqs2) shift ;;
  *) usage; exit 1 ;;
esac

SUPPORT_THRESHOLD=""
if [[ $# -gt 0 && "${1:-}" != -* ]]; then
  SUPPORT_THRESHOLD="$1"
  shift 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNNER="${SCRIPT_DIR}/../run/ensemble_and_benchmark_splits.sh"

EXTRA=()
case "${SUPPORT_THRESHOLD}" in
  "")
    RUN_TAG="deepgoplus_${HOMOLOGY}_ensemble"
    EXP_PREFIX="deepgoplus_${HOMOLOGY}_ensemble_cafa3"
    MEMBERS_PREFIX="cafa3_deepgoplus_${HOMOLOGY}"
    ;;
  50)
    RUN_TAG="deepgoplus_${HOMOLOGY}_ensemble_s50"
    EXP_PREFIX="deepgoplus_s50_${HOMOLOGY}_ensemble_cafa3"
    MEMBERS_PREFIX="cafa3_deepgoplus_${HOMOLOGY}_s50"
    EXTRA+=(--ensemble-override +dataset.support_threshold=50)
    # ProteinCNN member: the run of `proteincnn/run_proteincnn_onehot.sh cafa3 deepgoplus_s50 50`
    for aspect in MFO BPO CCO; do
      a="${aspect,,}"
      EXTRA+=(--ensemble-override-"${a}"
        "ensemble_members.members.0.model.load_dir=models/profuse-cafa3-l-min50/${aspect}/deepgoplus_onehot_cafa3_bce_s50_${a}/checkpoints")
    done
    ;;
  *)
    echo "No ensemble member configs for support threshold ${SUPPORT_THRESHOLD} (use none or 50)" >&2
    exit 1
    ;;
esac

exec "${RUNNER}" \
  --dataset cafa3 \
  --benchmark-task cafa3 \
  --benchmark-id cafa3 \
  --run-tag "${RUN_TAG}" \
  --exp-prefix "${EXP_PREFIX}" \
  --ensemble-members-prefix "${MEMBERS_PREFIX}" \
  "${EXTRA[@]}" \
  "$@"
