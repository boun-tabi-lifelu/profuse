#!/bin/bash
#SBATCH --job-name=esm
#SBATCH --mail-type=ALL
#SBATCH --output=experiments/logs/%j.log
#SBATCH --time=7-00:00:00
#SBATCH --container-image gokceuludogan/profuse:latest-gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=40G


cd ~/profuse

pip install -e .

export PROFUSE_DATA_DIR=/stratch/lifelu/profuse_data/
# Default ESM
python profuse/train.py dataset=blast_knn

# InterPLM
#python profuse/train.py model=interplm_classifier trainer.max_epochs=20 dataset.batch_size=16 


