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
echo "Starting Ensemble DeepGOPlus (Support=50) + Diamond on CAFA3"
echo "Date: $(date)"
echo "========================================"
echo "Using DeepGOPlus alpha weights:"
echo "  MFO: alpha = 0.55 (Diamond weight)"
echo "  BPO: alpha = 0.59 (Diamond weight)"
echo "  CCO: alpha = 0.46 (Diamond weight)"
echo "========================================"

echo "========================================"
echo "Running Ensemble - MFO (alpha=0.55)"
echo "Date: $(date)"
echo "========================================"

# Note: Create ensemble_members/cafa3_deepgoplus_s50_diamond_mfo.yaml with:
# - Neural model weight: 0.45 (1 - 0.55)
# - Diamond weight: 0.55
# Paths:
# - neural: models/cafa3/MFO/deepgoplus_onehot_cafa3_bce_s50_mfo/checkpoints
# - diamond: models/cafa3/MFO/diamond/predictions.csv

python profuse/ensemble.py \
    exp_name=deepgoplus_s50_diamond_ensemble_cafa3_mfo \
    ensemble_members=cafa3_deepgoplus_diamond_s50_mfo \
    dataset=cafa3 \
    dataset.aspect=MFO \
    +dataset.support_threshold=50 \
    dataset.go_obo_path=$PROFUSE_DATA_DIR/benchmarks/cafa3/go.obo \
    output_dir=predictions/cafa3/deepgoplus_diamond_ensemble_s50

echo "MFO ensemble completed, date: $(date)"

echo "========================================"
echo "Benchmarking Ensemble - MFO"
echo "Date: $(date)"
echo "========================================"

profuse benchmark run cafa3 \
    predictions/cafa3/deepgoplus_diamond_ensemble_s50/predictions_MFO_deepgoplus_s50_diamond_ensemble_cafa3_mfo.csv \
    --n-cpu 8 \
    --go-obo $PROFUSE_DATA_DIR/benchmarks/cafa3/go.obo \
    --save-dir results/cafa3/deepgoplus_diamond_ensemble_s50/mfo/

echo "MFO benchmarking completed, date: $(date)"

echo "========================================"
echo "Running Ensemble - BPO (alpha=0.59)"
echo "Date: $(date)"
echo "========================================"

# Note: Create ensemble_members/cafa3_deepgoplus_s50_diamond_bpo.yaml with:
# - Neural model weight: 0.41 (1 - 0.59)
# - Diamond weight: 0.59

python profuse/ensemble.py \
    exp_name=deepgoplus_s50_diamond_ensemble_cafa3_bpo \
    ensemble_members=cafa3_deepgoplus_diamond_s50_bpo \
    dataset=cafa3 \
    dataset.aspect=BPO \
    +dataset.support_threshold=50 \
    dataset.go_obo_path=$PROFUSE_DATA_DIR/benchmarks/cafa3/go.obo \
    output_dir=predictions/cafa3/deepgoplus_diamond_ensemble_s50

echo "BPO ensemble completed, date: $(date)"

echo "========================================"
echo "Benchmarking Ensemble - BPO"
echo "Date: $(date)"
echo "========================================"

profuse benchmark run cafa3 \
    predictions/cafa3/deepgoplus_diamond_ensemble_s50/predictions_BPO_deepgoplus_s50_diamond_ensemble_cafa3_bpo.csv \
    --n-cpu 8 \
    --go-obo $PROFUSE_DATA_DIR/benchmarks/cafa3/go.obo \
    --save-dir results/cafa3/deepgoplus_diamond_ensemble_s50/bpo/

echo "BPO benchmarking completed, date: $(date)"

echo "========================================"
echo "Running Ensemble - CCO (alpha=0.46)"
echo "Date: $(date)"
echo "========================================"

# Note: Create ensemble_members/cafa3_deepgoplus_s50_diamond_cco.yaml with:
# - Neural model weight: 0.54 (1 - 0.46)
# - Diamond weight: 0.46

python profuse/ensemble.py \
    exp_name=deepgoplus_s50_diamond_ensemble_cafa3_cco \
    ensemble_members=cafa3_deepgoplus_diamond_s50_cco \
    dataset=cafa3 \
    dataset.aspect=CCO \
    +dataset.support_threshold=50 \
    dataset.go_obo_path=$PROFUSE_DATA_DIR/benchmarks/cafa3/go.obo \
    output_dir=predictions/cafa3/deepgoplus_diamond_ensemble_s50

echo "CCO ensemble completed, date: $(date)"

echo "========================================"
echo "Benchmarking Ensemble - CCO"
echo "Date: $(date)"
echo "========================================"

profuse benchmark run cafa3 \
    predictions/cafa3/deepgoplus_diamond_ensemble_s50/predictions_CCO_deepgoplus_s50_diamond_ensemble_cafa3_cco.csv \
    --n-cpu 8 \
    --go-obo $PROFUSE_DATA_DIR/benchmarks/cafa3/go.obo \
    --save-dir results/cafa3/deepgoplus_diamond_ensemble_s50/cco/

echo "CCO benchmarking completed, date: $(date)"

echo "========================================"
echo "Ensemble DeepGOPlus (Support=50) + Diamond completed successfully!"
echo "Date: $(date)"
echo "========================================"
echo ""
echo "NOTE: You need to create ensemble_members configuration files with:"
echo "  MFO: Neural weight=0.45, Diamond weight=0.55"
echo "    - Neural: models/cafa3/MFO/deepgoplus_onehot_cafa3_bce_s50_mfo/checkpoints"
echo "    - Diamond: models/cafa3/MFO/diamond/predictions.csv"
echo ""
echo "  BPO: Neural weight=0.41, Diamond weight=0.59"
echo "    - Neural: models/cafa3/BPO/deepgoplus_onehot_cafa3_bce_s50_bpo/checkpoints"
echo "    - Diamond: models/cafa3/BPO/diamond/predictions.csv"
echo ""
echo "  CCO: Neural weight=0.54, Diamond weight=0.46"
echo "    - Neural: models/cafa3/CCO/deepgoplus_onehot_cafa3_bce_s50_cco/checkpoints"
echo "    - Diamond: models/cafa3/CCO/diamond/predictions.csv"
