#!/bin/bash
#SBATCH --job-name=profuse_data
#SBATCH --mail-type=ALL
#SBATCH --output=logs/%j.log
#SBATCH --time=7-00:00:00

# Run one dataset generation step of this directory as a SLURM job. This is the
# only script with #SBATCH directives; options given to sbatch override them.
#
#   mkdir -p logs   # the default --output directory, relative to the submit directory
#   DATA_DIR=<data root> [FILTERED=1] sbatch [sbatch options] \
#     experiments/scripts/generate_dataset/slurm_launcher.sh <step.sh> [step arguments]
#
# Submit from the repository root: the step is looked up in
# $SLURM_SUBMIT_DIR/experiments/scripts/generate_dataset/ (or given as a path).
# The job inherits the environment (DATA_DIR, FILTERED, XDG_CACHE_HOME, ...).
# On clusters with container support (pyxis), add for example
#   --container-image <profuse image, containers/README.md> --container-mounts <data root>:<data root>
# Shorter jobs: e.g. --time=05:00:00 for pdbch_structural_split.sh.

set -euo pipefail

STEP="${1:-}"
[[ -n "${STEP}" ]] || { echo "Usage: sbatch [options] $(basename "$0") <step.sh> [arguments]" >&2; exit 1; }
shift

SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
if [[ "${STEP}" != */* ]]; then
  STEP="${SUBMIT_DIR}/experiments/scripts/generate_dataset/${STEP}"
fi
[[ -f "${STEP}" ]] || { echo "Step script not found: ${STEP}" >&2; exit 1; }

echo "[$(date +'%F %T')] job ${SLURM_JOB_ID:-<none>}: ${STEP} $*"
bash "${STEP}" "$@"
