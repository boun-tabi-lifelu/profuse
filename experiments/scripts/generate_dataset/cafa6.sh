#!/usr/bin/env bash
# Create the CAFA6 temporal datasets cafa6_t0 (UniProt 2025_03) and cafa6_t1
# (UniProt 2026_01), GO 2025-06-01, and their temporal split.
#
#   [DATA_DIR=<dir>] bash experiments/scripts/generate_dataset/cafa6.sh

set -euo pipefail
# shellcheck source=common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

EVIDENCE_CODES="EXP,IDA,IPI,IMP,IGI,IEP,TAS,IC,HTP,HDA,HMP,HGI,HEP"

# t0
run_cmd "${PROFUSE_CMD[@]}" create-dataset --name cafa6_t0 \
  --uniprot-version 2025_03 \
  --go-version 2025-06-01 \
  --evidence-codes "${EVIDENCE_CODES}"

# t1
run_cmd "${PROFUSE_CMD[@]}" create-dataset --name cafa6_t1 \
  --uniprot-version 2026_01 \
  --go-version 2025-06-01 \
  --evidence-codes "${EVIDENCE_CODES}"

run_cmd "${PROFUSE_CMD[@]}" create-split temporal --dataset cafa6_t0 --dataset-2 cafa6_t1
