#!/bin/bash
#SBATCH --job-name=profuse_pdbch_structural_split
#SBATCH --mail-type=ALL
#SBATCH --output=experiments/logs/%j.log
#SBATCH --time=02:00:00
#SBATCH --container-image gokceuludogan/profuse:latest-gpu-amd64
#SBATCH --gpus=1
#SBATCH --cpus-per-gpu=20
#SBATCH --mem-per-gpu=40G
#SBATCH --container-mounts /stratch/lifelu/:/stratch/lifelu/

set -euo pipefail

export PROFUSE_DATA_DIR=/stratch/lifelu/profuse_data2
export XDG_CACHE_HOME=/users/alaaddin.namli

mkdir -p "$(dirname "${SLURM_JOB_OUTPUT:-logs/dummy.log}")" "$PROFUSE_DATA_DIR" "$XDG_CACHE_HOME"

cd ~/profuse
python -m pip install -U pip
pip install -e .

# Download the pdbch dataset
profuse download-dataset --benchmark pdbch

# Create structural-similarity split for pdbch
profuse create-split structural_similarity \
--dataset pdbch \
--thresholds 0.5,0.7,0.9 \
--structures-dir /stratch/lifelu/profuse_data2/benchmarks/pdbch/structures