#!/usr/bin/env bash
# Download PDBch and create its structural-similarity test subsets (test chains
# against the training chains), written to $DATA_DIR/benchmarks/pdbch_struct_subsets.
#
#   [DATA_DIR=<dir>] bash experiments/scripts/generate_dataset/pdbch_structural_split.sh
#
# The split is first written to a temporary directory (under $TMPDIR, default
# /tmp; also used as TMPDIR by the tools) and then copied. See common.sh for
# DATA_DIR, DRY_RUN, PYTHON_BIN.

set -euo pipefail
# shellcheck source=common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

WORK_TMP="$(mktemp -d "${TMPDIR:-/tmp}/profuse_pdbch_struct.XXXXXX")"
trap 'rm -rf "${WORK_TMP}"' EXIT
export TMPDIR="${WORK_TMP}" TEMP="${WORK_TMP}" TMP="${WORK_TMP}"

OUTPUT_TMP="${WORK_TMP}/pdbch_struct_subsets"
FINAL_OUTPUT="${BENCHMARKS_DIR}/pdbch_struct_subsets"

run_cmd mkdir -p "${OUTPUT_TMP}" "${FINAL_OUTPUT}"

# Download PDBch
run_cmd "${PROFUSE_CMD[@]}" download-dataset --benchmark pdbch

# Create the structural similarity split for PDBch
run_cmd "${PROFUSE_CMD[@]}" create-split structural_similarity \
  --dataset pdbch \
  --dataset-partition test \
  --dataset-similarity-partition train \
  --structures-dir "${BENCHMARKS_DIR}/pdbch/pdb" \
  --output "${OUTPUT_TMP}"

# Copy the generated subsets to the final output directory
run_cmd cp -r "${OUTPUT_TMP}/." "${FINAL_OUTPUT}/"
