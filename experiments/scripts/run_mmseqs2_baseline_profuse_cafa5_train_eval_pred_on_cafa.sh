#!/bin/bash
#SBATCH --job-name=esm
#SBATCH --mail-type=ALL
#SBATCH --output=experiments/logs/%j.log
#SBATCH --time=7-00:00:00
#SBATCH --container-image gokceuludogan/profuse:latest-gpu-amd64
#SBATCH --gpus=1
#SBATCH --cpus-per-gpu=20
#SBATCH --mem-per-gpu=40G


cd ~/profuse
python -m pip install -U pip
pip install -e .

export PROFUSE_DATA_DIR=/stratch/lifelu/profuse_data/

# Set temporary directory to a location with execute permissions
export TMPDIR=/stratch/lifelu/profuse_data/tmp
export TEMP=/stratch/lifelu/profuse_data/tmp
export TMP=/stratch/lifelu/profuse_data/tmp
mkdir -p $TMPDIR
chmod 755 $TMPDIR

# Clean up temp on exit
trap "rm -rf $TMPDIR" EXIT

# Profuse-CAFA5 — train on ProFuse-CAFA5, inference on CAFA5

echo "=== DEBUG: Checking file access inside container ==="
ls -la /stratch/lifelu/profuse_data/
ls -la /stratch/lifelu/profuse_data/testsuperset.fasta
python -c "from pathlib import Path; p = Path('/stratch/lifelu/profuse_data/testsuperset.fasta'); print(f'exists: {p.exists()}, is_file: {p.is_file()}')"
echo "=== END DEBUG ==="


# ProFuSE-CAFA5 — inference on CAFA5 - MFO
python profuse/baseline.py \
    dataset.dataset_name=profuse-cafa5 \
    dataset.aspect=MFO \
    mode=inference \
    dataset.fasta_path=/stratch/lifelu/profuse_data/testsuperset.fasta \
    exp_name=mmseqs2_bitscore_identity \
    baseline.baseline_type=mmseqs2 \
    baseline.scoring_scheme=bitscore_identity \
    baseline.work_dir=models/profuse-cafa5/MFO/mmseqs2_bitscore_identity

# ProFuSE-CAFA5 — inference on CAFA5 - BPO
python profuse/baseline.py \
    dataset.dataset_name=profuse-cafa5 \
    dataset.aspect=BPO \
    mode=inference \
    dataset.fasta_path=/stratch/lifelu/profuse_data/testsuperset.fasta \
    exp_name=mmseqs2_bitscore_identity \
    baseline.baseline_type=mmseqs2 \
    baseline.scoring_scheme=bitscore_identity \
    baseline.work_dir=models/profuse-cafa5/BPO/mmseqs2_bitscore_identity

# ProFuSE-CAFA5 — inference on CAFA5 - CCO
python profuse/baseline.py \
    dataset.dataset_name=profuse-cafa5 \
    dataset.aspect=CCO \
    mode=inference \
    exp_name=mmseqs2_bitscore_identity \
    dataset.fasta_path=/stratch/lifelu/profuse_data/testsuperset.fasta \
    baseline.baseline_type=mmseqs2 \
    baseline.scoring_scheme=bitscore_identity \
    baseline.work_dir=models/profuse-cafa5/CCO/mmseqs2_bitscore_identity
