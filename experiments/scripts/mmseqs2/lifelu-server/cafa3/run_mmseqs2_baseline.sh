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
echo "Starting MMseqs2 baseline on CAFA3"
echo "Date: $(date)"
echo "========================================"

echo "========================================"
echo "Running MMseqs2 baseline - MFO"
echo "Date: $(date)"
echo "========================================"

# CAFA3 — Build DB (train-eval) - MFO
python profuse/baseline.py \
    dataset.dataset_name=cafa3 \
    dataset.aspect=MFO \
    dataset.go_obo_path=go.obo \
    mode=train_eval \
    exp_name=mmseqs2_bitscore_identity \
    baseline.baseline_type=mmseqs2 \
    baseline.scoring_scheme=bitscore_identity \
    baseline.work_dir=models/cafa3/MFO/mmseqs2_bitscore_identity \
    baseline.num_workers=20 \
    output_dir=predictions/cafa3/mmseqs2

echo "MFO completed, date: $(date)"

echo "========================================"
echo "Benchmarking MMseqs2 - MFO"
echo "Date: $(date)"
echo "========================================"

profuse benchmark run cafa3 \
    predictions/cafa3/mmseqs2/predictions_MFO_mmseqs2.csv \
    --n-cpu 8 \
    --go-obo $PROFUSE_DATA_DIR/benchmarks/cafa3/go.obo \
    --save-dir results/cafa3/mmseqs2/mfo/

echo "MFO benchmarking completed, date: $(date)"

echo "========================================"
echo "Running MMseqs2 baseline - BPO"
echo "Date: $(date)"    
echo "========================================"

# CAFA3 — Build DB (train-eval) - BPO
python profuse/baseline.py \
    dataset.dataset_name=cafa3 \
    dataset.aspect=BPO \
    dataset.go_obo_path=go.obo \
    mode=train_eval \
    exp_name=mmseqs2_bitscore_identity \
    baseline.baseline_type=mmseqs2 \
    baseline.scoring_scheme=bitscore_identity \
    baseline.work_dir=models/cafa3/BPO/mmseqs2_bitscore_identity \
    baseline.num_workers=20 \
    output_dir=predictions/cafa3/mmseqs2

echo "BPO completed, date: $(date)"

echo "========================================"
echo "Benchmarking MMseqs2 - BPO"
echo "Date: $(date)"
echo "========================================"

profuse benchmark run cafa3 \
    predictions/cafa3/mmseqs2/predictions_BPO_mmseqs2.csv \
    --n-cpu 8 \
    --go-obo $PROFUSE_DATA_DIR/benchmarks/cafa3/go.obo \
    --save-dir results/cafa3/mmseqs2/bpo/

echo "BPO benchmarking completed, date: $(date)"

echo "========================================"
echo "Running MMseqs2 baseline - CCO"
echo "Date: $(date)"    
echo "========================================"

# CAFA3 — Build DB (train-eval) - CCO
python profuse/baseline.py \
    dataset.dataset_name=cafa3 \
    dataset.aspect=CCO \
    dataset.go_obo_path=go.obo \
    mode=train_eval \
    exp_name=mmseqs2_bitscore_identity \
    baseline.baseline_type=mmseqs2 \
    baseline.scoring_scheme=bitscore_identity \
    baseline.work_dir=models/cafa3/CCO/mmseqs2_bitscore_identity \
    baseline.num_workers=20 \
    output_dir=predictions/cafa3/mmseqs2

echo "CCO completed, date: $(date)"

echo "========================================"
echo "Benchmarking MMseqs2 - CCO"
echo "Date: $(date)"
echo "========================================"

profuse benchmark run cafa3 \
    predictions/cafa3/mmseqs2/predictions_CCO_mmseqs2.csv \
    --n-cpu 8 \
    --go-obo $PROFUSE_DATA_DIR/benchmarks/cafa3/go.obo \
    --save-dir results/cafa3/mmseqs2/cco/

echo "CCO benchmarking completed, date: $(date)"

echo "========================================"
echo "MMseqs2 baseline completed successfully!"
echo "Date: $(date)"
echo "========================================"
