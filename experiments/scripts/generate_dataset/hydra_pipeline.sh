#!/usr/bin/env bash
# Run a Hydra data pipeline (experiments/configs/pipeline/<name>.yaml):
# cafa5, cafa6 or blastknn.
#
#   [DATA_DIR=<dir>] bash experiments/scripts/generate_dataset/hydra_pipeline.sh <cafa5|cafa6|blastknn> [hydra overrides]

set -euo pipefail
# shellcheck source=common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

PIPELINE="${1:-}"
case "${PIPELINE}" in
  cafa5|cafa6|blastknn) shift ;;
  *) die "Usage: $(basename "$0") <cafa5|cafa6|blastknn> [hydra overrides]" ;;
esac

run_cmd "${PYTHON_BIN}" -m profuse.data_pipeline "pipeline=${PIPELINE}" "$@"
