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
echo "Starting Diamond baseline on CAFA3"
echo "Date: $(date)"
echo "========================================"

echo "========================================"
echo "Running Diamond baseline - MFO"
echo "Date: $(date)"
echo "========================================"

python profuse/baseline.py \
    baseline.baseline_type=diamond \
    baseline.scoring_scheme=bitscore \
    dataset.aspect=MFO \
    baseline.num_workers=20 \
    dataset.dataset_name=cafa3 \
    dataset.go_obo_path=go.obo \
    exp_name=diamond \
    mode=train_eval \
    baseline.work_dir=models/cafa3/MFO/diamond \
    output_dir=predictions/cafa3/diamond

echo "MFO completed, date: $(date)"

echo "========================================"
echo "Benchmarking Diamond - MFO"
echo "Date: $(date)"
echo "========================================"

profuse benchmark run cafa3 \
    predictions/cafa3/diamond/predictions_MFO_diamond.csv \
    --n-cpu 8 \
    --go-obo $PROFUSE_DATA_DIR/benchmarks/cafa3/go.obo \
    --save-dir results/cafa3/diamond/mfo/

echo "MFO benchmarking completed, date: $(date)"

echo "========================================"
echo "Running Diamond baseline - BPO"
echo "Date: $(date)"
echo "========================================"

python profuse/baseline.py \
    baseline.baseline_type=diamond \
    baseline.scoring_scheme=bitscore \
    dataset.aspect=BPO \
    baseline.num_workers=20 \
    dataset.dataset_name=cafa3 \
    dataset.go_obo_path=go.obo \
    exp_name=diamond \
    mode=train_eval \
    baseline.work_dir=models/cafa3/BPO/diamond \
    output_dir=predictions/cafa3/diamond

echo "BPO completed, date: $(date)"

echo "========================================"
echo "Benchmarking Diamond - BPO"
echo "Date: $(date)"
echo "========================================"

profuse benchmark run cafa3 \
    predictions/cafa3/diamond/predictions_BPO_diamond.csv \
    --n-cpu 8 \
    --go-obo $PROFUSE_DATA_DIR/benchmarks/cafa3/go.obo \
    --save-dir results/cafa3/diamond/bpo/

echo "BPO benchmarking completed, date: $(date)"

echo "========================================"
echo "Running Diamond baseline - CCO"
echo "Date: $(date)"
echo "========================================"

python profuse/baseline.py \
    baseline.baseline_type=diamond \
    baseline.scoring_scheme=bitscore \
    dataset.aspect=CCO \
    baseline.num_workers=20 \
    dataset.dataset_name=cafa3 \
    dataset.go_obo_path=go.obo \
    exp_name=diamond \
    mode=train_eval \
    baseline.work_dir=models/cafa3/CCO/diamond \
    output_dir=predictions/cafa3/diamond

echo "CCO completed, date: $(date)"

echo "========================================"
echo "Benchmarking Diamond - CCO"
echo "Date: $(date)"
echo "========================================"

profuse benchmark run cafa3 \
    predictions/cafa3/diamond/predictions_CCO_diamond.csv \
    --n-cpu 8 \
    --go-obo $PROFUSE_DATA_DIR/benchmarks/cafa3/go.obo \
    --save-dir results/cafa3/diamond/cco/

echo "CCO benchmarking completed, date: $(date)"

echo "========================================"
echo "Diamond baseline completed successfully!"
echo "Date: $(date)"
echo "========================================"
