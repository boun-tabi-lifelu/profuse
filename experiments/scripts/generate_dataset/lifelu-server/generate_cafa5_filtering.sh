#!/bin/bash

set -euo pipefail

export PROFUSE_DATA_DIR=~/profuse/profuse_data

mkdir -p "$PROFUSE_DATA_DIR"

cd ~/profuse
python -m pip install -U pip
pip install -e .


# TRAIN reference (GOA 212 — 2022-11-17)
profuse create-dataset \
  --name cafa5_t0_filtered \
  --goa-version 2022-11-17 \
  --evidence-codes EXP,IDA,IPI,IMP,IGI,IEP,HTP,HDA,HMP,HGI,HEP,TAS,IC \
  --seq-sources current-swissprot,cafa5 \
  --go-version 2023-01-01 \
  --filter-cafa5 \
  --max-workers 8

# VAL reference (GOA 216 — 2023-07-12; cumulative, covers 213–216)
profuse create-dataset \
  --name cafa5_t1_filtered \
  --goa-version 2023-07-12 \
  --evidence-codes EXP,IDA,IPI,IMP,IGI,IEP,HTP,HDA,HMP,HGI,HEP,TAS,IC \
  --seq-sources current-swissprot,cafa5 \
  --go-version 2023-01-01 \
    --filter-cafa5 \
  --max-workers 8

# TEST reference (GOA 218 — 2023-12-04; cumulative, covers 217–218)
profuse create-dataset \
  --name cafa5_t2_filtered \
  --goa-version 2023-12-04 \
  --evidence-codes EXP,IDA,IPI,IMP,IGI,IEP,HTP,HDA,HMP,HGI,HEP,TAS,IC \
  --seq-sources current-swissprot,cafa5 \
  --go-version 2023-01-01 \
    --filter-cafa5 \
  --max-workers 8

profuse create-split temporal --dataset cafa5_t0_filtered --dataset-2 cafa5_t1_filtered --dataset-3 cafa5_t2_filtered
