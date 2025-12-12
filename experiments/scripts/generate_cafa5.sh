#!/bin/bash
#SBATCH --job-name=profuse_download
#SBATCH --mail-type=ALL
#SBATCH --output=logs/%j.log
#SBATCH --time=7-00:00:00
#SBATCH --container-image gokceuludogan/profuse:latest-gpu-amd64
#SBATCH --container-mounts /stratch/lifelu/:/stratch/lifelu/

set -euo pipefail

export PROFUSE_DATA_DIR=/stratch/lifelu/profuse_data
export XDG_CACHE_HOME=/stratch/lifelu/.cache/$USER

mkdir -p "$(dirname "${SLURM_JOB_OUTPUT:-logs/dummy.log}")" "$PROFUSE_DATA_DIR" "$XDG_CACHE_HOME"

cd ~/profuse
python -m pip install -U pip
pip install -e .


# TRAIN reference (GOA 212 — 2022-11-17)
profuse create-dataset \
  --name cafa5_t0 \
  --goa-version 2022-11-17 \
  --evidence-codes EXP,IDA,IPI,IMP,IGI,IEP,HTP,HDA,HMP,HGI,HEP,TAS,IC \
  --seq-sources current-swissprot,cafa5 \
  --go-version 2023-01-01 \
  --max-workers 8

# VAL reference (GOA 216 — 2023-07-12; cumulative, covers 213–216)
profuse create-dataset \
  --name cafa5_t1 \
  --goa-version 2023-07-12 \
  --evidence-codes EXP,IDA,IPI,IMP,IGI,IEP,HTP,HDA,HMP,HGI,HEP,TAS,IC \
  --seq-sources current-swissprot,cafa5 \
  --go-version 2023-01-01 \
  --max-workers 8

# TEST reference (GOA 218 — 2023-12-04; cumulative, covers 217–218)
profuse create-dataset \
  --name cafa5_t2 \
  --goa-version 2023-12-04 \
  --evidence-codes EXP,IDA,IPI,IMP,IGI,IEP,HTP,HDA,HMP,HGI,HEP,TAS,IC \
  --seq-sources current-swissprot,cafa5 \
  --go-version 2023-01-01 \
  --max-workers 8

profuse create-split temporal --dataset cafa5_t0 --dataset-2 cafa5_t1 --dataset-3 cafa5_t2
