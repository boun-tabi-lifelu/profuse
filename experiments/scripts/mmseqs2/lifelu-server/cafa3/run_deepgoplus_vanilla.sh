#!/bin/bash

# 1. Stop on errors
set -euo pipefail

# 2. Go to project folder
cd ~/profuse

# 3. Install/Update dependencies
python -m pip install -U pip
pip install -e .

# 4. SET DATA DIRECTORY (Fixed)
export PROFUSE_DATA_DIR=~/profuse/profuse_data/

# 5. SET TEMP DIRECTORY (Fixed)
export TMPDIR=/tmp/profuse_tmp_$$
export TEMP=$TMPDIR
export TMP=$TMPDIR
mkdir -p $TMPDIR
chmod 755 $TMPDIR

# 6. Cleanup Trap
trap "rm -rf $TMPDIR" EXIT

echo "========================================"
echo "Starting DeepGOPlus (Vanilla) training on CAFA3"
echo "Date: $(date)"
echo "========================================"

echo "========================================"
echo "Training DeepGOPlus (Vanilla) - MFO"
echo "Date: $(date)"
echo "========================================"

python profuse/train.py \
    model=deepgoplus \
    dataset=cafa3 \
    dataset.aspect=MFO \
    dataset.go_obo_path=go.obo \
    exp_name=deepgoplus_onehot_cafa3_bce_mfo \
    trainer.max_epochs=20 \
    dataset.batch_size=128

echo "MFO training completed, date: $(date)"

echo "========================================"
echo "Benchmarking DeepGOPlus (Vanilla) - MFO"
echo "Date: $(date)"
echo "========================================"

profuse benchmark run cafa3 \
    models/cafa3/MFO/deepgoplus_onehot_cafa3_bce_mfo/checkpoints/predictions.csv \
    --n-cpu 8 \
    --go-obo data/benchmarks/cafa3/go.obo \
    --save-dir models/cafa3/MFO/deepgoplus_onehot_cafa3_bce_mfo/

echo "MFO benchmarking completed, date: $(date)"

echo "========================================"
echo "Training DeepGOPlus (Vanilla) - BPO"
echo "Date: $(date)"
echo "========================================"

python profuse/train.py \
    model=deepgoplus \
    dataset=cafa3 \
    dataset.aspect=BPO \
    dataset.go_obo_path=go.obo \
    exp_name=deepgoplus_onehot_cafa3_bce_bpo \
    trainer.max_epochs=20 \
    dataset.batch_size=128

echo "BPO training completed, date: $(date)"

echo "========================================"
echo "Benchmarking DeepGOPlus (Vanilla) - BPO"
echo "Date: $(date)"
echo "========================================"

profuse benchmark run cafa3 \
    models/cafa3/BPO/deepgoplus_onehot_cafa3_bce_bpo/checkpoints/predictions.csv \
    --n-cpu 8 \
    --go-obo data/benchmarks/cafa3/go.obo \
    --save-dir models/cafa3/BPO/deepgoplus_onehot_cafa3_bce_bpo/

echo "BPO benchmarking completed, date: $(date)"

echo "========================================"
echo "Training DeepGOPlus (Vanilla) - CCO"
echo "Date: $(date)"
echo "========================================"

python profuse/train.py \
    model=deepgoplus \
    dataset=cafa3 \
    dataset.aspect=CCO \
    dataset.go_obo_path=go.obo \
    exp_name=deepgoplus_onehot_cafa3_bce_cco \
    trainer.max_epochs=20 \
    dataset.batch_size=128

echo "CCO training completed, date: $(date)"

echo "========================================"
echo "Benchmarking DeepGOPlus (Vanilla) - CCO"
echo "Date: $(date)"
echo "========================================"

profuse benchmark run cafa3 \
    models/cafa3/CCO/deepgoplus_onehot_cafa3_bce_cco/checkpoints/predictions.csv \
    --n-cpu 8 \
    --go-obo data/benchmarks/cafa3/go.obo \
    --save-dir models/cafa3/CCO/deepgoplus_onehot_cafa3_bce_cco/

echo "CCO benchmarking completed, date: $(date)"

echo "========================================"
echo "DeepGOPlus (Vanilla) training completed successfully!"
echo "Date: $(date)"
echo "========================================"
