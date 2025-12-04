#!/bin/bash
#SBATCH --job-name=profuse_download
#SBATCH --mail-type=ALL
#SBATCH --output=logs/%j.log
#SBATCH --time=7-00:00:00
#SBATCH --container-image gokceuludogan/profuse:latest-cpu
#SBATCH --container-mounts /stratch/lifelu/:/stratch/lifelu/

set -euo pipefail

export PROFUSE_DATA_DIR=/stratch/lifelu/profuse_data
export XDG_CACHE_HOME=/stratch/lifelu/.cache/$USER

mkdir -p "$(dirname "${SLURM_JOB_OUTPUT:-logs/dummy.log}")" "$PROFUSE_DATA_DIR" "$XDG_CACHE_HOME"

cd ~/profuse
python -m pip install -U pip
pip install -e .

# Run the hydra pipeline to generate BLAST-KNN dataset
python -m profuse.data_pipeline pipeline=blastknn