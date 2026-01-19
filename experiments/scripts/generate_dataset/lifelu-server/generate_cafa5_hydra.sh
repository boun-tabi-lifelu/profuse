#!/bin/bash

set -euo pipefail

export PROFUSE_DATA_DIR=~/profuse/profuse_data

mkdir -p "$PROFUSE_DATA_DIR"

cd ~/profuse
python -m pip install -U pip
pip install -e .

# Run the hydra pipeline to generate CAFA5 datasets
python -m profuse.data_pipeline pipeline=cafa5
