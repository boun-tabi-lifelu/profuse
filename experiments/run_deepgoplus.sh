#!/bin/bash

# 1. DeepGOPlus (Vanilla)
echo "Running DeepGOPlus (Vanilla)..."
python profuse/train.py model=deepgoplus dataset=cafa3 exp_name=deepgoplus_onehot_cafa3_bce trainer.max_epochs=20 dataset.batch_size=128
profuse benchmark run cafa3 models/cafa3/MFO/deepgoplus_onehot_cafa3_bce/checkpoints/predictions.csv --n-cpu 8 --go-obo data/benchmarks/cafa3/go.obo --save-dir models/cafa3/MFO/deepgoplus_onehot_cafa3_bce/

# 2. DeepGOPlus (Support=50)
echo "Running DeepGOPlus (Support=50)..."
CUDA_VISIBLE_DEVICES=1 python profuse/train.py model=deepgoplus dataset=cafa3 exp_name=deepgoplus_onehot_cafa3_bce_s50 trainer.max_epochs=20 dataset.batch_size=128 +dataset.go_obo_path=data/benchmarks/cafa3/go-basic.obo +dataset.support_threshold=50 dataset.num_classes=203
profuse benchmark run cafa3 models/cafa3/MFO/deepgoplus_onehot_cafa3_bce_s50/checkpoints/predictions.csv --n-cpu 8 --go-obo data/benchmarks/cafa3/go.obo --save-dir models/cafa3/MFO/deepgoplus_onehot_cafa3_bce_s50/

# 3. MMseqs2 Baseline
echo "Running MMseqs2..."
python profuse/baseline.py baseline.baseline_type=mmseqs2 baseline.scoring_scheme=bitscore_identity dataset.aspect=MFO baseline.num_workers=20 dataset.dataset_name=cafa3 exp_name=mmseqs mode=train_eval
profuse benchmark run cafa3 models/cafa3/MFO/mmseqs/predictions.csv --n-cpu 8 --go-obo data/benchmarks/cafa3/go.obo --save-dir models/cafa3/MFO/mmseqs/

# 4. Ensemble
echo "Running Ensemble..."
python profuse/ensemble.py exp_name=deepgoplus_mmseqs2_ensemble_cafa3_mfo ensemble_members=file_dual.yaml dataset=cafa3 dataset.aspect=MFO
profuse benchmark run cafa3 models/cafa3/MFO/deepgoplus_mmseqs2_ensemble_cafa3_mfo/predictions/ensemble_fasta_predictions.csv --n-cpu 8 --go-obo data/benchmarks/cafa3/go.obo --save-dir models/cafa3/MFO/deepgoplus_mmseqs2_ensemble_cafa3_mfo

# 5. Diamond Baseline 
echo "Running Diamond..."
python profuse/baseline.py baseline.baseline_type=diamond baseline.scoring_scheme=bitscore dataset.aspect=MFO baseline.num_workers=20 dataset.dataset_name=cafa3 exp_name=diamond mode=train_eval
profuse benchmark run cafa3 models/cafa3/MFO/diamond/predictions.csv --n-cpu 8 --go-obo data/benchmarks/cafa3/go.obo --save-dir models/cafa3/MFO/diamond/

# 6. Ensemble with Diamond 
echo "Running Ensemble with Diamond..."

# change the ensemble member config to include diamond predictions
    # name: diamond
    # filepath: models/cafa3/MFO/diamond/predictions.csv 
python profuse/ensemble.py exp_name=deepgoplus_diamond_ensemble_cafa3_mfo ensemble_members=file_dual.yaml dataset=cafa3 dataset.aspect=MFO 
profuse benchmark run cafa3 models/cafa3/MFO/deepgoplus_diamond_ensemble_cafa3_mfo/predictions/ensemble_fasta_predictions.csv --n-cpu 8 --go-obo data/benchmarks/cafa3/go.obo --save-dir models/cafa3/MFO/deepgoplus_diamond_ensemble_cafa3_mfo