#!/usr/bin/env bash
# Create the CAFA5 temporal datasets cafa5_t0, cafa5_t1, cafa5_t2 (train, val and
# test references: GOA 2022-11-17, 2023-07-12, 2023-12-04; GO 2023-01-01) and
# their temporal split.
#
#   [FILTERED=1] [DATA_DIR=<dir>] bash experiments/scripts/generate_dataset/cafa5_temporal.sh
#
# FILTERED=1 adds --filter-cafa5 and the _filtered suffix (cafa5_t0_filtered, ...).
# See common.sh for DATA_DIR, DRY_RUN, PYTHON_BIN.

set -euo pipefail
# shellcheck source=common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

EVIDENCE_CODES="EXP,IDA,IPI,IMP,IGI,IEP,HTP,HDA,HMP,HGI,HEP,TAS,IC"
FILTER_ARGS=()
[[ "${FILTERED}" == "1" ]] && FILTER_ARGS=(--filter-cafa5)

create() {  # name goa_version
  run_cmd "${PROFUSE_CMD[@]}" create-dataset \
    --name "$1" \
    --goa-version "$2" \
    --evidence-codes "${EVIDENCE_CODES}" \
    --seq-sources current-swissprot,cafa5 \
    --go-version 2023-01-01 \
    "${FILTER_ARGS[@]}" \
    --max-workers 8
}

# TRAIN reference (GOA 212 - 2022-11-17)
create "cafa5_t0${SUFFIX}" 2022-11-17
# VAL reference (GOA 216 - 2023-07-12; cumulative, covers 213-216)
create "cafa5_t1${SUFFIX}" 2023-07-12
# TEST reference (GOA 218 - 2023-12-04; cumulative, covers 217-218)
create "cafa5_t2${SUFFIX}" 2023-12-04

run_cmd "${PROFUSE_CMD[@]}" create-split temporal \
  --dataset "cafa5_t0${SUFFIX}" --dataset-2 "cafa5_t1${SUFFIX}" --dataset-3 "cafa5_t2${SUFFIX}"
