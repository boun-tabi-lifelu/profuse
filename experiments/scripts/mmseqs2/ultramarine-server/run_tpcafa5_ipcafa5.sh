#!/bin/bash
#SBATCH --job-name=esm
#SBATCH --mail-type=ALL
#SBATCH --output=experiments/logs/%j.log
#SBATCH --time=7-00:00:00
#SBATCH --container-image gokceuludogan/profuse:latest-gpu-amd64
#SBATCH --gpus=1
#SBATCH --cpus-per-gpu=20
#SBATCH --mem-per-gpu=40G
#SBATCH --container-mounts /stratch/lifelu/:/stratch/lifelu/


cd ~/profuse
python -m pip install -U pip
pip install -e .

export PROFUSE_DATA_DIR=/stratch/lifelu/profuse_data/

# Use system temp directories that allow script execution
# MMSeqs2 needs to execute shell scripts, so use /tmp which has exec permissions
export TMPDIR=/tmp/profuse_${SLURM_JOB_ID}
export TEMP=$TMPDIR
export TMP=$TMPDIR
mkdir -p $TMPDIR
chmod 700 $TMPDIR

# Clean up temp on exit
trap "rm -rf $TMPDIR" EXIT

# Verify temp directory is set correctly and has exec permissions
echo "TMPDIR is set to: $TMPDIR"
ls -ld $TMPDIR

# Profuse-CAFA5 — train on ProFuse-CAFA5, inference on ProFuse-CAFA5

echo "========================================"
echo "Starting MMseqs2 baseline - Profuse CAFA5 train_eval - train on Profuse CAFA5, inference on Profuse CAFA5"
echo "Date: $(date)"
echo "========================================"

echo "========================================"
echo "Starting MMseqs2 baseline - Build DB (train_eval) for MFO"
echo "Date: $(date)"
echo "========================================"

# ProFuSE-CAFA5 — Build DB (train_eval) - MFO
python profuse/baseline.py \
    dataset.dataset_name=profuse-cafa5 \
    dataset.aspect=MFO \
    mode=train_eval \
    exp_name=mmseqs2_bitscore_identity \
    baseline.baseline_type=mmseqs2 \
    baseline.scoring_scheme=bitscore_identity \
    baseline.work_dir=models/profuse-cafa5/MFO/mmseqs2_bitscore_identity \
    baseline.num_workers=20

echo "MFO DB build and inference completed, date: $(date)"

echo "========================================"
echo "Starting MMseqs2 baseline - Build DB (train_eval) for BPO"
echo "Date: $(date)"    
echo "========================================"

# ProFuSE-CAFA5 — Build DB (train_eval) - BPO
python profuse/baseline.py \
    dataset.dataset_name=profuse-cafa5 \
    dataset.aspect=BPO \
    mode=train_eval \
    exp_name=mmseqs2_bitscore_identity \
    baseline.baseline_type=mmseqs2 \
    baseline.scoring_scheme=bitscore_identity \
    baseline.work_dir=models/profuse-cafa5/BPO/mmseqs2_bitscore_identity \
    baseline.num_workers=20

echo "BPO DB build and inference completed, date: $(date)"

echo "========================================"
echo "Starting MMseqs2 baseline - Build DB (train_eval) for CCO"
echo "Date: $(date)"    
echo "========================================"


# ProFuSE-CAFA5 — Build DB (train_eval) - CCO
python profuse/baseline.py \
    dataset.dataset_name=profuse-cafa5 \
    dataset.aspect=CCO \
    mode=train_eval \
    exp_name=mmseqs2_bitscore_identity \
    baseline.baseline_type=mmseqs2 \
    baseline.scoring_scheme=bitscore_identity \
    baseline.work_dir=models/profuse-cafa5/CCO/mmseqs2_bitscore_identity \
    baseline.num_workers=20

echo "CCO DB build and inference completed, date: $(date)"
echo "========================================"
echo "MMseqs2 baseline - Profuse CAFA5 train_eval completed successfully!"
echo "Date: $(date)"
echo "========================================"