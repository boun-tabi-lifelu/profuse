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
echo "Starting Ensemble DeepGOPlus (Support=50) + MMseqs2 on CAFA3"
echo "Date: $(date)"
echo "========================================"

echo "========================================"
echo "Running Ensemble - MFO"
echo "Date: $(date)"
echo "========================================"

# Note: Create ensemble_members/cafa3_deepgoplus_s50_mmseqs2_mfo.yaml with appropriate paths
# neural: models/cafa3/MFO/deepgoplus_onehot_cafa3_bce_s50_mfo/checkpoints
# mmseqs2: models/cafa3/MFO/mmseqs2_bitscore_identity

python profuse/ensemble.py \
    exp_name=deepgoplus_s50_mmseqs2_ensemble_cafa3_mfo \
    ensemble_members=cafa3_deepgoplus_mmseqs2_s50_mfo \
    dataset=cafa3 \
    dataset.aspect=MFO \
    +dataset.support_threshold=50 \
    dataset.go_obo_path=$PROFUSE_DATA_DIR/benchmarks/cafa3/go.obo \
    output_dir=predictions/cafa3/deepgoplus_mmseqs2_ensemble_s50

echo "MFO ensemble completed, date: $(date)"

echo "========================================"
echo "Benchmarking Ensemble - MFO"
echo "Date: $(date)"
echo "========================================"

profuse benchmark run cafa3 \
    predictions/cafa3/deepgoplus_mmseqs2_ensemble_s50/predictions_MFO_deepgoplus_s50_mmseqs2_ensemble_cafa3_mfo.csv \
    --n-cpu 8 \
    --go-obo $PROFUSE_DATA_DIR/benchmarks/cafa3/go.obo \
    --save-dir results/cafa3/deepgoplus_mmseqs2_ensemble_s50/mfo/

echo "MFO benchmarking completed, date: $(date)"

echo "========================================"
echo "Running Ensemble - BPO"
echo "Date: $(date)"
echo "========================================"

python profuse/ensemble.py \
    exp_name=deepgoplus_s50_mmseqs2_ensemble_cafa3_bpo \
    ensemble_members=cafa3_deepgoplus_mmseqs2_s50_bpo \
    dataset=cafa3 \
    dataset.aspect=BPO \
    +dataset.support_threshold=50 \
    dataset.go_obo_path=$PROFUSE_DATA_DIR/benchmarks/cafa3/go.obo \
    output_dir=predictions/cafa3/deepgoplus_mmseqs2_ensemble_s50

echo "BPO ensemble completed, date: $(date)"

echo "========================================"
echo "Benchmarking Ensemble - BPO"
echo "Date: $(date)"
echo "========================================"

profuse benchmark run cafa3 \
    predictions/cafa3/deepgoplus_mmseqs2_ensemble_s50/predictions_BPO_deepgoplus_s50_mmseqs2_ensemble_cafa3_bpo.csv \
    --n-cpu 8 \
    --go-obo $PROFUSE_DATA_DIR/benchmarks/cafa3/go.obo \
    --save-dir results/cafa3/deepgoplus_mmseqs2_ensemble_s50/bpo/

echo "BPO benchmarking completed, date: $(date)"

echo "========================================"
echo "Running Ensemble - CCO"
echo "Date: $(date)"
echo "========================================"

python profuse/ensemble.py \
    exp_name=deepgoplus_s50_mmseqs2_ensemble_cafa3_cco \
    ensemble_members=cafa3_deepgoplus_mmseqs2_s50_cco \
    dataset=cafa3 \
    dataset.aspect=CCO \
    +dataset.support_threshold=50 \
    dataset.go_obo_path=$PROFUSE_DATA_DIR/benchmarks/cafa3/go.obo \
    output_dir=predictions/cafa3/deepgoplus_mmseqs2_ensemble_s50

echo "CCO ensemble completed, date: $(date)"

echo "========================================"
echo "Benchmarking Ensemble - CCO"
echo "Date: $(date)"
echo "========================================"

profuse benchmark run cafa3 \
    predictions/cafa3/deepgoplus_mmseqs2_ensemble_s50/predictions_CCO_deepgoplus_s50_mmseqs2_ensemble_cafa3_cco.csv \
    --n-cpu 8 \
    --go-obo $PROFUSE_DATA_DIR/benchmarks/cafa3/go.obo \
    --save-dir results/cafa3/deepgoplus_mmseqs2_ensemble_s50/cco/

echo "CCO benchmarking completed, date: $(date)"

echo "========================================"
echo "Ensemble DeepGOPlus (Support=50) + MMseqs2 completed successfully!"
echo "Date: $(date)"
echo "========================================"
echo ""
echo "NOTE: You need to create/update ensemble_members configuration files with:"
echo "  - Neural model: models/cafa3/{ASPECT}/deepgoplus_onehot_cafa3_bce_s50_{aspect}/checkpoints"
echo "  - MMseqs2: models/cafa3/{ASPECT}/mmseqs2_bitscore_identity"
