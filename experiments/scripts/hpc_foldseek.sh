#!/bin/bash
#SBATCH --job-name=protein
#SBATCH --mail-type=ALL
#SBATCH --output=outs/%j.log
#SBATCH --time=7-00:00:00
#SBATCH --container-image gokceuludogan/profuse:latest-gpu
##SBATCH --gpus=1
##SBATCH --cpus-per-gpu=8
##SBATCH --mem-per-gpu=40G

pip install -e . 

python profuse/train.py model=interplm_classifier trainer.max_epochs=20 dataset.batch_size=32 


profuse --help

rm -rf foldseek
pip install 

export PATH="/usr/local/foldseek/bin:${PATH}"
echo $PATH

ls -ltr /usr/local/
ls -la /usr/local/foldseek/bin
/usr/local/foldseek/bin/foldseek
foldseek

mkdir example 
wget https://github.com/steineggerlab/foldseek/blob/master/example/1tim.pdb.gz
wget https://github.com/steineggerlab/foldseek/blob/master/example/8tim.pdb.gz
mv *tim.pdb.gz example

foldseek createdb example/ targetDB
foldseek createindex targetDB tmp  #OPTIONAL generates and stores the index on disk
foldseek easy-search example/d1asha_ targetDB aln.m8 tmpFolder

foldseek easy-cluster example/ res tmp -c 0.9 
