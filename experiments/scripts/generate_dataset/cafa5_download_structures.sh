#!/usr/bin/env bash
# Download AlphaFold DB structures (CIF) for the proteins of the three-way
# temporal split (run cafa5_three_way_temporal.sh first).
#
#   [FILTERED=1] [DATA_DIR=<dir>] bash experiments/scripts/generate_dataset/cafa5_download_structures.sh
#
# Environment: THREE_WAY_OUT (as in cafa5_three_way_temporal.sh),
# DOWNLOAD_WORKERS (16), AFDB_VERSION (6).

set -euo pipefail
# shellcheck source=common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

THREE_WAY_OUT="${THREE_WAY_OUT:-${BENCHMARKS_DIR}/cafa_t0_t1_t2_three_way_temporal${SUFFIX}}"
DOWNLOAD_WORKERS="${DOWNLOAD_WORKERS:-16}"
AFDB_VERSION="${AFDB_VERSION:-6}"

require_dir "${THREE_WAY_OUT}" "Run cafa5_three_way_temporal.sh (FILTERED=${FILTERED}) first."

run_cmd "${PROFUSE_CMD[@]}" download-dataset \
  --dataset-file "${THREE_WAY_OUT}" \
  --download-structures \
  --structure-source afdb \
  --structure-format cif \
  --afdb-version "${AFDB_VERSION}" \
  --max-workers "${DOWNLOAD_WORKERS}" \
  --output-dir "${THREE_WAY_OUT}"
