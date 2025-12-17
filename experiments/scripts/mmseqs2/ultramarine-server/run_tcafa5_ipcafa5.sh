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

# Set temporary directory to a location with execute permissions
export TMPDIR=/tmp/profuse_tmp_${SLURM_JOB_ID}
export TEMP=$TMPDIR
export TMP=$TMPDIR
mkdir -p $TMPDIR
chmod 755 $TMPDIR

# Clean up temp on exit
trap "rm -rf $TMPDIR" EXIT

echo "========================================"
echo "Starting MMseqs2 baseline Train on CAFA5, inference on Profuse CAFA5"
echo "Date: $(date)"
echo "========================================"

echo "========================================"
echo "Starting MMseqs2 baseline - Inference for MFO"
echo "Date: $(date)"
echo "========================================"

# CAFA5 — Build DB (train_eval) - MFO
python profuse/baseline.py \
    dataset.dataset_name=cafa5 \
    dataset.aspect=MFO \
    mode=inference \
    dataset.fasta_path=/stratch/lifelu/profuse_data/benchmarks/profuse-cafa5/test_sequences.fasta \
    exp_name=mmseqs2_bitscore_identity \
    baseline.baseline_type=mmseqs2 \
    baseline.scoring_scheme=bitscore_identity \
    baseline.work_dir=models/cafa5/MFO/mmseqs2_bitscore_identity \
    baseline.num_workers=20

echo "MFO inference completed, date: $(date)"

echo "========================================"
echo "Starting MMseqs2 baseline - Inference for BPO"
echo "Date: $(date)"    
echo "========================================"

# CAFA5 — Build DB (train_eval) - BPO
python profuse/baseline.py \
    dataset.dataset_name=cafa5 \
    dataset.aspect=BPO \
    mode=inference \
    dataset.fasta_path=/stratch/lifelu/profuse_data/benchmarks/profuse-cafa5/test_sequences.fasta \
    exp_name=mmseqs2_bitscore_identity \
    baseline.baseline_type=mmseqs2 \
    baseline.scoring_scheme=bitscore_identity \
    baseline.work_dir=models/cafa5/BPO/mmseqs2_bitscore_identity \
    baseline.num_workers=20

echo "BPO inference completed, date: $(date)"

echo "========================================"
echo "Starting MMseqs2 baseline - Inference for CCO"
echo "Date: $(date)"    
echo "========================================"

# CAFA5 — Build DB (train_eval) - CCO
python profuse/baseline.py \
    dataset.dataset_name=cafa5 \
    dataset.aspect=CCO \
    mode=inference \
    dataset.fasta_path=/stratch/lifelu/profuse_data/benchmarks/profuse-cafa5/test_sequences.fasta \
    exp_name=mmseqs2_bitscore_identity \
    baseline.baseline_type=mmseqs2 \
    baseline.scoring_scheme=bitscore_identity \
    baseline.work_dir=models/cafa5/CCO/mmseqs2_bitscore_identity \
    baseline.num_workers=20

echo "CCO inference completed, date: $(date)"
echo "========================================"
echo "MMseqs2 baseline - Train on CAFA5, inference on Profuse CAFA5 completed successfully!"
echo "Date: $(date)"
echo "========================================"