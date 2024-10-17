#!/bin/bash
#SBATCH --job-name=densegnn
#SBATCH --output=outs/%j-sum-bp-cgl.log
#SBATCH --container-image ghcr.io\#bouncmpe/cuda-python3
##SBATCH --container-mounts /home/user/:/home/user/
#SBATCH --time=7-00:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=80G


source /opt/python3/venv/base/bin/activate

# This is the directory my code is located. 
cd ~/bioinformatics/ProteinWorkshop
pip install -e .
pip install torch==2.1.2+cu118 torchvision==0.16.2+cu118 torchaudio==2.1.2+cu118 --index-url https://download.pytorch.org/whl/cu118


workshop install pyg
workshop download cath
python proteinworkshop/train.py dataset=cath encoder=gcn task=inverse_folding trainer=gpu # or trainer=gpu
