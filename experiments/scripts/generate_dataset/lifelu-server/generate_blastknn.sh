#!/bin/bash

set -euo pipefail

export PROFUSE_DATA_DIR=~/profuse/profuse_data

mkdir -p "$PROFUSE_DATA_DIR"

cd ~/profuse
python -m pip install -U pip
pip install -e .

# t0
profuse create-dataset --name blastknn_t0 \
  --goa-version 2022-11-17 \
  --evidence-codes EXP,IDA,IPI,IMP,IGI,IEP,TAS,IC,HTP,HDA,HMP,HGI,HEP \
  --go-version 2023-01-01 \
  --seq-sources current-swissprot,cafa5

# t1
profuse create-dataset --name blastknn_t1 \
  --goa-version 2023-07-12 \
  --evidence-codes EXP,IDA,IPI,IMP,IGI,IEP,TAS,IC,HTP,HDA,HMP,HGI,HEP \
  --go-version 2023-01-01 \
  --seq-sources current-swissprot,cafa5

profuse create-split temporal --dataset blastknn_t0 --dataset-2 blastknn_t1 
