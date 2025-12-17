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

# IMPORTANT: Use /tmp inside the container (allows script execution)
export TMPDIR=/tmp/profuse_tmp_${SLURM_JOB_ID}
export TEMP=$TMPDIR
export TMP=$TMPDIR
mkdir -p $TMPDIR
chmod 755 $TMPDIR

# Clean up temp on exit
trap "rm -rf $TMPDIR" EXIT

# Profuse-CAFA5 — train on ProFuse-CAFA5, inference on CAFA5

echo "========================================"
echo "Starting MMseqs2 baseline - Train on Profuse CAFA5, inference on CAFA5"
echo "Date: $(date)"
echo "========================================"

echo "========================================"
echo "Starting MMseqs2 baseline - Inference for MFO"
echo "Date: $(date)"
echo "========================================"


# ProFuSE-CAFA5 — inference on CAFA5 - MFO
python profuse/baseline.py \
    dataset.dataset_name=profuse-cafa5 \
    dataset.aspect=MFO \
    mode=inference \
    dataset.fasta_path=/stratch/lifelu/profuse_data/testsuperset.fasta \
    exp_name=mmseqs2_bitscore_identity \
    baseline.baseline_type=mmseqs2 \
    baseline.scoring_scheme=bitscore_identity \
    baseline.work_dir=models/profuse-cafa5/MFO/mmseqs2_bitscore_identity \
    baseline.num_workers=20

echo "MFO inference completed, date: $(date)"

echo "========================================"
echo "Starting MMseqs2 baseline - Inference for BPO"
echo "Date: $(date)"    
echo "========================================"

# ProFuSE-CAFA5 — inference on CAFA5 - BPO
python profuse/baseline.py \
    dataset.dataset_name=profuse-cafa5 \
    dataset.aspect=BPO \
    mode=inference \
    dataset.fasta_path=/stratch/lifelu/profuse_data/testsuperset.fasta \
    exp_name=mmseqs2_bitscore_identity \
    baseline.baseline_type=mmseqs2 \
    baseline.scoring_scheme=bitscore_identity \
    baseline.work_dir=models/profuse-cafa5/BPO/mmseqs2_bitscore_identity \
    baseline.num_workers=20

echo "BPO inference completed, date: $(date)"

echo "========================================"
echo "Starting MMseqs2 baseline - Inference for CCO"
echo "Date: $(date)"    
echo "========================================"

# ProFuSE-CAFA5 — inference on CAFA5 - CCO
python profuse/baseline.py \
    dataset.dataset_name=profuse-cafa5 \
    dataset.aspect=CCO \
    mode=inference \
    exp_name=mmseqs2_bitscore_identity \
    dataset.fasta_path=/stratch/lifelu/profuse_data/testsuperset.fasta \
    baseline.baseline_type=mmseqs2 \
    baseline.scoring_scheme=bitscore_identity \
    baseline.work_dir=models/profuse-cafa5/CCO/mmseqs2_bitscore_identity \
    baseline.num_workers=20

echo "CCO inference completed, date: $(date)"
echo "========================================"
echo "MMseqs2 baseline - Train on Profuse CAFA5 and inference on CAFA5 completed successfully!"
echo "Date: $(date)"
echo "========================================"