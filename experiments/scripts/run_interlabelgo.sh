# Interlabelgo 

python profuse/train.py model=esm_precomputed dataset=profuse-cafa5 exp_name=esm_precomputed_profuse_cafa5_interlabelgo trainer.max_epochs=10 dataset.batch_size=128 objective=interlabelgo 


profuse benchmark run profuse-cafa5 /cta/users/guludogan/profuse/outputs/profuse-cafa5/MFO/esm_precomputed_profuse_cafa5_interlabelgo/checkpoints/predictions.csv \
  --n-cpu 8 \
  --go-obo /cta/users/guludogan/profuse/data/benchmarks/cafa5/Train/go-basic.obo \
  --save-dir /cta/users/guludogan/profuse/models/profuse-cafa5/MFO/esm_precomputed_profuse_cafa5_interlabelgo/ \
  --ia-file /cta/users/guludogan/profuse/data/benchmarks/cafa5/IA.txt




python profuse/train.py model=esm_precomputed dataset=profuse-cafa5 exp_name=esm_precomputed_profuse_cafa5_bce trainer.max_epochs=10 dataset.batch_size=128 




profuse benchmark run profuse-cafa5 /cta/users/guludogan/profuse/models/profuse-cafa5/MFO/esm_precomputed_profuse_cafa5_bce/checkpoints/predictions.csv\
  --n-cpu 8 \
  --go-obo /cta/users/guludogan/profuse/data/benchmarks/cafa5/Train/go-basic.obo \
  --save-dir /cta/users/guludogan/profuse/models/profuse-cafa5/MFO/esm_precomputed_profuse_cafa5_bce/ \
  --ia-file /cta/users/guludogan/profuse/data/benchmarks/cafa5/IA.txt



python profuse/train.py model=esm_precomputed dataset=profuse-cafa5 exp_name=esm_precomputed_profuse_cafa5_interlabelgo_wo_go trainer.max_epochs=10 dataset.batch_size=128 \
  objective=interlabelgo objective.composite=mul objective.lambda_fbeta_go=0 


#   lambda_zlpr: 1.0
# lambda_fbeta_protein: 1.0   # protein-centric (1 - Fβ_protein)
# lambda_fbeta_go: 1.0        # go-centric (1 - Fβ_macro)



profuse benchmark run profuse-cafa5 /cta/users/guludogan/profuse/models/profuse-cafa5/MFO/esm_precomputed_profuse_cafa5_interlabelgo_wo_go/checkpoints/predictions.csv\
  --n-cpu 8 \
  --go-obo /cta/users/guludogan/profuse/data/benchmarks/cafa5/Train/go-basic.obo \
  --save-dir /cta/users/guludogan/profuse/models/profuse-cafa5/MFO/esm_precomputed_profuse_cafa5_interlabelgo_wo_go/ \
  --ia-file /cta/users/guludogan/profuse/data/benchmarks/cafa5/IA.txt



python profuse/train.py model=esm_precomputed dataset=profuse-cafa5 exp_name=esm_precomputed_profuse_cafa5_interlabelgo_wo_protein trainer.max_epochs=10 dataset.batch_size=128 \
  objective=interlabelgo objective.composite=mul objective.lambda_fbeta_protein=0 


profuse benchmark run profuse-cafa5 /cta/users/guludogan/profuse/models/profuse-cafa5/MFO/esm_precomputed_profuse_cafa5_interlabelgo_wo_protein/checkpoints/predictions.csv\
  --n-cpu 8 \
  --go-obo /cta/users/guludogan/profuse/data/benchmarks/cafa5/Train/go-basic.obo \
  --save-dir /cta/users/guludogan/profuse/models/profuse-cafa5/MFO/esm_precomputed_profuse_cafa5_interlabelgo_wo_protein/ \
  --ia-file /cta/users/guludogan/profuse/data/benchmarks/cafa5/IA.txt


python profuse/train.py model=esm_precomputed dataset=profuse-cafa5 exp_name=esm_precomputed_profuse_cafa5_interlabelgo_s10 trainer.max_epochs=20 dataset.batch_size=128 objective=interlabelgo \
 dataset.support_threshold=10 dataset.num_classes=2514


profuse benchmark run profuse-cafa5 /cta/users/guludogan/profuse/models/profuse-cafa5/MFO/esm_precomputed_profuse_cafa5_interlabelgo_s10/checkpoints/predictions.csv \
  --n-cpu 8 \
  --go-obo /cta/users/guludogan/profuse/data/benchmarks/cafa5/Train/go-basic.obo \
  --save-dir /cta/users/guludogan/profuse/models/profuse-cafa5/MFO/esm_precomputed_profuse_cafa5_interlabelgo_s10/ \
  --ia-file /cta/users/guludogan/profuse/data/benchmarks/cafa5/IA.txt
  


# Interlabelgo label differences: 
# t0, t1, t2: November 2022, March 2023, and February 2024
# support 10
# MFO: 2514, paper reported 2871


python profuse/train.py model=esm_precomputed dataset=profuse-cafa5 exp_name=esm_precomputed_profuse_cafa5_bce_s10 trainer.max_epochs=20 dataset.batch_size=128  \
 dataset.support_threshold=10 dataset.num_classes=2514


profuse benchmark run profuse-cafa5 /cta/users/guludogan/profuse/models/profuse-cafa5/MFO/esm_precomputed_profuse_cafa5_bce_s10/checkpoints/predictions.csv\
  --n-cpu 8 \
  --go-obo /cta/users/guludogan/profuse/data/benchmarks/cafa5/Train/go-basic.obo \
  --save-dir /cta/users/guludogan/profuse/models/profuse-cafa5/MFO/esm_precomputed_profuse_cafa5_bce_s10/ \
  --ia-file /cta/users/guludogan/profuse/data/benchmarks/cafa5/IA.txt


profuse benchmark run profuse-cafa5 /cta/users/guludogan/profuse/models/profuse-cafa5/MFO/esm_precomputed_profuse_cafa5_bce_s10/checkpoints/predictions.csv\
  --n-cpu 8 \
  --go-obo /cta/users/guludogan/profuse/data/benchmarks/cafa3/go.obo \
  --save-dir /cta/users/guludogan/profuse/models/profuse-cafa5/MFO/esm_precomputed_profuse_cafa5_bce_s10/go_cafa3/ 

profuse benchmark run profuse-cafa5 /cta/users/guludogan/profuse/models/profuse-cafa5/MFO/esm_precomputed_profuse_cafa5_bce_s10/checkpoints/predictions.csv\
  --n-cpu 8 \
  --go-obo /cta/users/guludogan/profuse/data/benchmarks/cafa3/go.obo \
  --save-dir /cta/users/guludogan/profuse/models/profuse-cafa5/MFO/esm_precomputed_profuse_cafa5_bce_s10/go_cafa3_ia5/ \
  --ia-file /cta/users/guludogan/profuse/data/benchmarks/cafa5/IA.txt 



python profuse/train.py model=esm_precomputed dataset=profuse-cafa5 exp_name=esm_precomputed_profuse_cafa5_interlabelgoadd_s10 trainer.max_epochs=20 dataset.batch_size=128 objective=interlabelgo objective.composite=add\
 dataset.support_threshold=10 dataset.num_classes=2514

profuse benchmark run profuse-cafa5 /cta/users/guludogan/profuse/models/profuse-cafa5/MFO/esm_precomputed_profuse_cafa5_interlabelgoadd_s10/checkpoints/predictions.csv\
  --n-cpu 8 \
  --go-obo /cta/users/guludogan/profuse/data/benchmarks/cafa5/Train/go-basic.obo \
  --save-dir /cta/users/guludogan/profuse/models/profuse-cafa5/MFO/esm_precomputed_profuse_cafa5_interlabelgoadd_s10/ \
  --ia-file /cta/users/guludogan/profuse/data/benchmarks/cafa5/IA.txt


python profuse/train.py model=esm_precomputed dataset=profuse-cafa5 exp_name=esm_precomputed_profuse_cafa5_zlpr_s10 trainer.max_epochs=20 dataset.batch_size=128 objective=zlpr \
 dataset.support_threshold=10 dataset.num_classes=2514

 profuse benchmark run profuse-cafa5 /cta/users/guludogan/profuse/models/profuse-cafa5/MFO/esm_precomputed_profuse_cafa5_zlpr_s10/checkpoints/predictions.csv\
  --n-cpu 8 \
  --go-obo /cta/users/guludogan/profuse/data/benchmarks/cafa5/Train/go-basic.obo \
  --save-dir /cta/users/guludogan/profuse/models/profuse-cafa5/MFO/esm_precomputed_profuse_cafa5_zlpr_s10/ \
  --ia-file /cta/users/guludogan/profuse/data/benchmarks/cafa5/IA.txt
