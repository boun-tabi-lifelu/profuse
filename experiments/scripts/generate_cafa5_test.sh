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


# TEST reference (GOA 218 — 2023-12-04; cumulative, covers 217–218)
profuse create-dataset \
  --name cafa5_test_ref \
  --goa-version 2023-12-04 \
  --evidence-codes EXP,IDA,IPI,IMP,IGI,IEP,HTP,HDA,HMP,HGI,HEP,TAS,IC \
  --seq-sources current-swissprot,cafa5

profuse create-split temporal --dataset cafa5_val_ref --dataset-2 cafa5_test_ref 
