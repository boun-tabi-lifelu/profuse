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
echo "Starting MMseqs2 baseline Train on Profuse CAFA5, inference on CAFA5"
echo "Date: $(date)"
echo "========================================"

echo "========================================"
echo "Starting MMseqs2 baseline - Inference for MFO"
echo "Date: $(date)"
echo "========================================"

# Profuse CAFA5 — Build DB (inference) - MFO
python profuse/baseline.py \
    dataset.dataset_name=profuse-cafa5 \
    dataset.aspect=MFO \
    mode=inference \
    dataset.fasta_path="$PROFUSE_DATA_DIR/benchmarks/testsuperset.fasta" \
    exp_name=mmseqs2_bitscore_identity \
    baseline.baseline_type=mmseqs2 \
    baseline.scoring_scheme=bitscore_identity \
    baseline.work_dir=models/profuse-cafa5/MFO/mmseqs2_bitscore_identity \
    baseline.num_workers=20 \
    output_dir=predictions/mmseqs2/tpcafa5_icafa5

echo "MFO inference completed, date: $(date)"

echo "========================================"
echo "Starting MMseqs2 baseline - Inference for BPO"
echo "Date: $(date)"    
echo "========================================"

# Profuse CAFA5 — Build DB (inference) - BPO
python profuse/baseline.py \
    dataset.dataset_name=profuse-cafa5 \
    dataset.aspect=BPO \
    mode=inference \
    dataset.fasta_path="$PROFUSE_DATA_DIR/benchmarks/testsuperset.fasta" \
    exp_name=mmseqs2_bitscore_identity \
    baseline.baseline_type=mmseqs2 \
    baseline.scoring_scheme=bitscore_identity \
    baseline.work_dir=models/profuse-cafa5/BPO/mmseqs2_bitscore_identity \
    baseline.num_workers=20 \
    output_dir=predictions/mmseqs2/tpcafa5_icafa5

echo "BPO inference completed, date: $(date)"

echo "========================================"
echo "Starting MMseqs2 baseline - Inference for CCO"
echo "Date: $(date)"    
echo "========================================"

# Profuse CAFA5 — Build DB (inference) - CCO
python profuse/baseline.py \
    dataset.dataset_name=profuse-cafa5 \
    dataset.aspect=CCO \
    mode=inference \
    dataset.fasta_path="$PROFUSE_DATA_DIR/benchmarks/testsuperset.fasta" \
    exp_name=mmseqs2_bitscore_identity \
    baseline.baseline_type=mmseqs2 \
    baseline.scoring_scheme=bitscore_identity \
    baseline.work_dir=models/profuse-cafa5/CCO/mmseqs2_bitscore_identity \
    baseline.num_workers=20 \
    output_dir=predictions/mmseqs2/tpcafa5_icafa5

echo "CCO inference completed, date: $(date)"
echo "========================================"
echo "Collecting predictions for all aspects..."
echo "Date: $(date)"
echo "========================================"

profuse collect-predictions \
    --aspects MFO,BPO,CCO \
    --predictions-dir predictions/mmseqs2/tpcafa5_icafa5 \
    --output-dir predictions/mmseqs2/tpcafa5_icafa5 \
    --baseline-type mmseqs2 \
    --output tpcafa5-icafa5.csv

echo "========================================"
echo "MMseqs2 baseline - Train on Profuse CAFA5, inference on CAFA5 completed successfully!"
echo "Date: $(date)"
echo "========================================"