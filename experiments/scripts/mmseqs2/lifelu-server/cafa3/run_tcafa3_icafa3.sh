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
echo "Starting MMseqs2 baseline Train on CAFA3, inference on CAFA3"
echo "Date: $(date)"
echo "========================================"

echo "========================================"
echo "Starting MMseqs2 baseline - Inference for MFO"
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
    output_dir=predictions/mmseqs2/tcafa3_icafa3

echo "MFO inference completed, date: $(date)"

echo "========================================"
echo "Starting MMseqs2 baseline - Inference for BPO"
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
    output_dir=predictions/mmseqs2/tcafa3_icafa3

echo "BPO inference completed, date: $(date)"

echo "========================================"
echo "Starting MMseqs2 baseline - Inference for CCO"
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
    output_dir=predictions/mmseqs2/tcafa3_icafa3

echo "CCO inference completed, date: $(date)"
echo "========================================"
echo "Collecting predictions for all aspects..."
echo "Date: $(date)"
echo "========================================"

profuse collect-predictions \
    --aspects MFO,BPO,CCO \
    --predictions-dir predictions/mmseqs2/tcafa3_icafa3 \
    --output-dir predictions/mmseqs2/tcafa3_icafa3 \
    --baseline-type mmseqs2 \
    --output tcafa3-icafa3.csv

echo "========================================"
echo "MMseqs2 baseline - Train on CAFA3, inference on CAFA3 completed successfully!"
echo "Date: $(date)"
echo "========================================"
