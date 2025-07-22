#!/bin/bash
#SBATCH --job-name=esm
#SBATCH --mail-type=ALL
#SBATCH --output=experiments/logs/%j.log
#SBATCH --time=7-00:00:00
#SBATCH --container-image gokceuludogan/profuse:latest-gpu
##SBATCH --gpus=1
##SBATCH --cpus-per-gpu=8
##SBATCH --mem-per-gpu=40G


cd ~/profuse

pip install -e . 

python profuse/train.py 
# python profuse/train.py model=interplm_classifier trainer.max_epochs=20 dataset.batch_size=32 


