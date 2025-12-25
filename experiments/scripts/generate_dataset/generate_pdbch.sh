#!/bin/bash
#SBATCH --job-name=profuse_generate_pdbch
#SBATCH --mail-type=ALL
#SBATCH --output=experiments/logs/%j.log
#SBATCH --time=02:00:00
#SBATCH --container-image gokceuludogan/profuse:latest-gpu-amd64
##SBATCH --gpus=1
##SBATCH --cpus-per-gpu=20
##SBATCH --mem-per-gpu=40G
#SBATCH --container-mounts /stratch/lifelu/:/stratch/lifelu/

set -euo pipefail

export PROFUSE_DATA_DIR=/stratch/lifelu/profuse_data
export XDG_CACHE_HOME=/stratch/lifelu/.cache/$USER

mkdir -p "$(dirname "${SLURM_JOB_OUTPUT:-logs/dummy.log}")" "$PROFUSE_DATA_DIR" "$XDG_CACHE_HOME"

cd ~/profuse
python -m pip install -U pip
pip install -e .

profuse download-dataset --benchmark pdbch 

unzip /stratch/lifelu/profuse_data/benchmarks/pdbch/pdbch.zip -d /stratch/lifelu/profuse_data/benchmarks/pdbch/