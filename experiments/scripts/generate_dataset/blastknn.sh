#!/usr/bin/env bash
# Create the BLAST-kNN temporal datasets blastknn_t0 (GOA 2022-11-17) and
# blastknn_t1 (GOA 2023-07-12), GO 2023-01-01, and their temporal split.
#
#   [DATA_DIR=<dir>] bash experiments/scripts/generate_dataset/blastknn.sh

set -euo pipefail
# shellcheck source=common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

EVIDENCE_CODES="EXP,IDA,IPI,IMP,IGI,IEP,TAS,IC,HTP,HDA,HMP,HGI,HEP"

# t0
run_cmd "${PROFUSE_CMD[@]}" create-dataset --name blastknn_t0 \
  --goa-version 2022-11-17 \
  --evidence-codes "${EVIDENCE_CODES}" \
  --go-version 2023-01-01 \
  --seq-sources current-swissprot,cafa5

# t1
run_cmd "${PROFUSE_CMD[@]}" create-dataset --name blastknn_t1 \
  --goa-version 2023-07-12 \
  --evidence-codes "${EVIDENCE_CODES}" \
  --go-version 2023-01-01 \
  --seq-sources current-swissprot,cafa5

run_cmd "${PROFUSE_CMD[@]}" create-split temporal --dataset blastknn_t0 --dataset-2 blastknn_t1
