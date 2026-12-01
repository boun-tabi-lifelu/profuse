# Reproducing the paper

The commands behind the paper's results. Run them from the repository root. Each command handles one GO aspect
(`BPO`, `CCO` or `MFO`) and one seed.

1. [Setup](#setup)
2. [Data](#data)
3. [Embeddings](#embeddings)
4. [Training](#training)
5. [Inference](#inference)
6. [Evaluation](#evaluation)
7. [Alignment baselines](#alignment-baselines)
8. [Homology combinations (+WS, +LD)](#homology-combinations-ws-ld)
9. [Seed ensembles](#seed-ensembles)

| Paper name | Config | Commands |
|---|---|---|
| ProteinCNN (One-hot), (ESM) | `model=deepgoplus`, `model=deepgoplus_w_esm1b` | [profuse-cafa5](#proteincnn-one-hot-and-esm), [CAFA3 min50](#proteincnn-on-cafa3-min50) |
| MeanPoolMLP (ESM) | `model=esm_precomputed_preset` | [profuse-cafa5](#meanpoolmlp-esm), [CAFA3](#meanpoolmlp-on-cafa3) |
| AttnPoolMLP (ESM) | `model=attn_pool_mlp_esm1b` | [shared recipe](#attnpoolmlp-shared-recipe), [SPROF-GO recipe](#attnpoolmlp-sprof-go-recipe) |
| CrossAttnFusion (anc2vec / SBERT / Index) | `model=cross_attn_fusion_esm1b_{anc2vec,sbert,index}` | [shared recipe](#crossattnfusion-shared-recipe), [PFresGO-derived recipe](#crossattnfusion-pfresgo-derived-recipe) |
| LatentFusion (anc2vec / SBERT / Index) | `model=latent_fusion_esm1b_{anc2vec,sbert,index}` | [LatentFusion](#latentfusion) |
| StructGNN (One-hot), (ESM) | `model=structgnn`, `model=structgnn_esm` | [StructGNN](#structgnn-on-pdbch) |
| BLASTp, DIAMOND, MMseqs2; Foldseek | `baseline=blast \| diamond \| mmseqs2 \| foldseek` | [Alignment baselines](#alignment-baselines) |
| +WS, +LD | `ensemble_combiner=deepgoplus`, `sprofgo` | [Homology combinations](#homology-combinations-ws-ld) |

## Setup

```bash
pip install -e ".[hf,training]"                # the baselines also need DIAMOND, MMseqs2, BLAST+ and Foldseek on PATH
export WANDB_MODE=disabled HYDRA_FULL_ERROR=1
A=BPO; a=bpo                                   # aspect: BPO | CCO | MFO, and in lower case
S=1                                            # seed
REL=data/releases                              # the unpacked release archives
TV=data/train_views                            # their train/validation views
OBO=$REL/profuse-cafa5/go-basic.obo
RES=data/embedding_store/profuse-cafa5-esm1b-residue-all-trimmed-memmap   # ESM-1b residue memmap
MEAN=data/embeddings/profuse-cafa5-esm1b-all-residuemean                  # ESM-1b protein means
```

Add `--cfg job` to a `profuse train|inference|baseline|ensemble|embed` command to print its config without running it.

## Data

Download the released benchmarks ([lifelu/profuse-datasets](https://huggingface.co/datasets/lifelu/profuse-datasets))
and PDBch:

```bash
huggingface-cli download lifelu/profuse-datasets --repo-type dataset --local-dir $REL --exclude "other_benchmarks/*"
(cd $REL && sha256sum -c SHA256SUMS && for z in *.zip; do unzip -q -o $z; done)
profuse download-dataset --benchmark pdbch
```

Models train from views without the test files, so the label space comes from the training data. Predictions and
scores use the full release.

```bash
for r in profuse-cafa5-L-min10 profuse-cafa5-L-min50 profuse-cafa3-L-min10 profuse-cafa3-L-min50 \
         profuse-cafa3-L-min{10,50}_{random,seqsim_s30}_tv; do
  mkdir -p $TV/$r && ln -sf $(realpath $REL/$r)/{train,val}* $(realpath $REL/$r)/*.obo $TV/$r/
done
```

## Embeddings

**ESM-1b residues, profuse-cafa5** (ProteinCNN (ESM), AttnPoolMLP, CrossAttnFusion). Keep the result on a local disk.

```bash
# 1) residue shards -> data/embeddings/profuse-cafa5-esm1b-residue-all (manifest.json, shard_*.pt)
profuse embed --config-name embed_residue dataset=profuse-cafa5 dataset.source=$REL/profuse-cafa5 \
  dataset.format=null dataset.download_if_missing=false encoder=esm1b pooling=none +embed_residue=profuse_cafa5_esm1b
# 2) shards -> memmap (embeddings.npy + embeddings_index.json)
python -c "from profuse.features.residue_store import ResidueMemmapStore as S; \
  S.build_from_shards(manifest_path='data/embeddings/profuse-cafa5-esm1b-residue-all/manifest.json', \
  out_dir='data/embedding_store/profuse-cafa5-esm1b-residue-all-memmap', base_name='embeddings')"
# 3) trim each protein to its sequence length
python scripts/trim_residue_memmap.py --src-dir data/embedding_store/profuse-cafa5-esm1b-residue-all-memmap \
  --fasta $REL/profuse-cafa5/train_sequences.fasta --fasta $REL/profuse-cafa5/val_sequences.fasta \
  --fasta $REL/profuse-cafa5/test_sequences.fasta --missing stored \
  --out-dir data/embedding_store/profuse-cafa5-esm1b-residue-all-trimmed-memmap
```

**ESM-1b protein means** (MeanPoolMLP, LatentFusion):

```bash
# profuse-cafa5 -> data/embeddings/profuse-cafa5-esm1b-all-residuemean
profuse embed dataset=profuse-cafa5 dataset.source=$REL/profuse-cafa5 dataset.format=null \
  dataset.download_if_missing=false encoder=esm1b pooling=mean \
  embedding.output_dir=data/embeddings/profuse-cafa5-esm1b-all-residuemean
# CAFA3 -> data/embeddings/cafa3-esm1b-all-residuemean
profuse embed dataset=cafa3 dataset.source=$REL/profuse-cafa3-L-min10 dataset.format=null \
  dataset.download_if_missing=false encoder=esm1b pooling=mean \
  embedding.output_dir=data/embeddings/cafa3-esm1b-all-residuemean
```

**GO-term embeddings** (CrossAttnFusion, LatentFusion; the Index variants need none):

```bash
# anc2vec, 256-d (the script's defaults are 200-d, batch 64)
python scripts/build_anc2vec_embeddings.py --go-obo $REL/profuse-cafa5/go-basic.obo \
  --embedding-sz 256 --batch-sz 512 --num-epochs 100 --output-dir data/embeddings/profuse-cafa5-anc2vec-go
# SBERT, 768-d (pritamdeka/S-BioBert-snli-multinli-stsb)
python scripts/build_sbert_embeddings.py --go-obo $REL/profuse-cafa5/go-basic.obo \
  --output-dir data/embeddings/profuse-cafa5-sbert-go
```

**ESM-1b residues, PDBch** (StructGNN (ESM)). The last step re-keys the index to the dataset's chain ids; without it
the model trains on zero features.

```bash
bash experiments/scripts/embed_pdbch_esm1b.sh                 # shards -> data/embeddings/pdb_esm1b
E=data/embeddings/pdb_esm1b
python -c "from profuse.features.residue_store import ResidueMemmapStore as S; \
  S.build_from_shards(manifest_path='$E/manifest.json', out_dir='$E/memmap', base_name='embeddings')"
cp $E/memmap/embeddings_index.json $E/memmap/embeddings_index.filekey.json      # keep the file-keyed index
python -c "import json; from profuse.data.io.pdbch import normalize_pdbch_uid as u; p='$E/memmap/embeddings_index.json'; \
  m=json.load(open(p)); m['index']={u(k.rsplit('_',1)[0]): v for k, v in m['index'].items()}; json.dump(m, open(p, 'w'))"
```

## Training

A run writes `models/<dataset_name>/<ASPECT>/<exp_name>/` with `checkpoints/best_model.ckpt`,
`checkpoints/config.yaml` and the label map `go_terms_to_ids.json`.

```bash
MIN10="dataset=profuse-cafa5 dataset.source=$TV/profuse-cafa5-L-min10 dataset.format=null \
  dataset.download_if_missing=false dataset.go_obo_path=$OBO dataset.aspect=$A test=false"   # redefine after changing $A
case $A in                                     # MLP head and CrossAttnFusion decoder depth per aspect
  BPO) HID='[1024,512]'; DROP=0.2; L=1 ;;
  *)   HID='[512,512]';  DROP=0.1; L=2 ;;      # CCO and MFO
esac
```

### ProteinCNN (One-hot and ESM)

```bash
# One-hot
profuse train model=deepgoplus $MIN10 dataset.dataset_name=profuse-cafa5-l-min10 \
  dataset.batch_size=16 dataset.num_workers=4 dataset.shuffle_train=true \
  seed=$S exp_name=proteincnn_onehot_min10_${a}_seed$S
# ESM: ESM-1b residues read in the dataloader workers
profuse train model=deepgoplus_w_esm1b +dataset.featurize_in_dataloader=true \
  model.featuriser.cfg.precomputed_cfg.cache_dir=$RES $MIN10 dataset.dataset_name=profuse-cafa5-l-min10 \
  dataset.batch_size=16 dataset.num_workers=4 dataset.shuffle_train=true \
  seed=$S exp_name=proteincnn_esm_min10_${a}_seed$S
```

### MeanPoolMLP (ESM)

```bash
profuse train model=esm_precomputed_preset $MIN10 dataset.dataset_name=null \
  dataset.batch_size=128 dataset.num_workers=4 model.aspect=$A \
  model.featuriser.precomputed_cfg.manifest_path=$MEAN/manifest.json \
  model.featuriser.precomputed_cfg.cache_dir=$MEAN model.featuriser.precomputed_cfg.local_dir=$MEAN \
  model.head.hidden_dims=$HID model.head.dropout=$DROP trainer.max_epochs=50 trainer.accelerator=auto \
  seed=$S exp_name=meanpoolmlp_min10_${a}_seed$S hydra.run.dir=models/profuse-cafa5-l-min10/$A/meanpoolmlp_min10_${a}_seed$S
```

### AttnPoolMLP, shared recipe

Predict with `inference.apply_hierarchy_constraint=false`.

```bash
profuse train model=attn_pool_mlp_esm1b objective=bce $MIN10 dataset.dataset_name=profuse-cafa5-l-min10 \
  dataset.num_workers=4 +dataset.featurize_in_dataloader=true dataset.shuffle_train=true \
  model.featuriser.cfg.precomputed_cfg.cache_dir=$RES model.heads.hidden_dims=$HID model.heads.dropout=$DROP \
  optimizer.optimizer._target_=torch.optim.AdamW optimizer.optimizer.lr=1e-3 optimizer.optimizer.weight_decay=0.0 \
  dataset.batch_size=128 trainer.max_epochs=50 callbacks.early_stopping.patience=10 \
  seed=$S exp_name=attnpoolmlp_shared_${a}_seed$S
```

### AttnPoolMLP, SPROF-GO recipe

Predict the BCE runs with `inference.apply_hierarchy_constraint=false`, and the MCLoss runs with the default.

```bash
profuse train model=attn_pool_mlp_esm1b objective=bce $MIN10 dataset.dataset_name=profuse-cafa5-l-min10 \
  dataset.batch_size=16 dataset.num_workers=4 +dataset.featurize_in_dataloader=true dataset.shuffle_train=true \
  optimizer.optimizer._target_=torch.optim.Adam optimizer.optimizer.lr=2e-4 optimizer.optimizer.weight_decay=1e-5 \
  '+optimizer.optimizer.betas=[0.9,0.99]' trainer.max_epochs=20 callbacks.early_stopping.patience=4 \
  model.featuriser.cfg.precomputed_cfg.cache_dir=$RES seed=$S exp_name=attnpoolmlp_sprofgo_bce_${a}_seed$S
# MCLoss: the same command with objective=mcloss (exp_name e.g. attnpoolmlp_sprofgo_mcloss_${a}_seed$S)
```

### CrossAttnFusion, shared recipe

```bash
profuse train model=cross_attn_fusion_esm1b_anc2vec model.fusion.num_layers=$L objective=bce $MIN10 \
  dataset.dataset_name=profuse-cafa5-l-min10 dataset.num_workers=2 +dataset.featurize_in_dataloader=true \
  dataset.shuffle_train=true +trainer.precision=bf16-mixed model.featuriser.cfg.precomputed_cfg.cache_dir=$RES \
  optimizer.optimizer._target_=torch.optim.AdamW optimizer.optimizer.lr=1e-3 optimizer.optimizer.weight_decay=0.0 \
  trainer.max_epochs=50 callbacks.early_stopping.patience=10 dataset.batch_size=128 \
  seed=$S exp_name=crossattnfusion_shared_${a}_seed$S
```

### CrossAttnFusion, PFresGO-derived recipe

For the min50 models, use `$TV/profuse-cafa5-L-min50`.

```bash
G=anc2vec                                      # anc2vec | sbert | index
profuse train model=cross_attn_fusion_esm1b_$G model.fusion.num_layers=$L objective=bce $MIN10 \
  dataset.dataset_name=profuse-cafa5-l-min10 dataset.batch_size=16 dataset.num_workers=4 \
  +dataset.featurize_in_dataloader=true dataset.shuffle_train=true \
  optimizer.optimizer._target_=torch.optim.Adam optimizer.optimizer.lr=1e-4 optimizer.optimizer.weight_decay=0.0 \
  '+optimizer.optimizer.betas=[0.95,0.95]' trainer.max_epochs=20 callbacks.early_stopping.patience=5 \
  +trainer.precision=bf16-mixed model.featuriser.cfg.precomputed_cfg.cache_dir=$RES \
  seed=$S exp_name=crossattnfusion_pfresgo_${G}_${a}_seed$S
```

### LatentFusion

```bash
G=anc2vec                                      # anc2vec | sbert | index
profuse train model=latent_fusion_esm1b_$G objective=bce $MIN10 dataset.dataset_name=profuse-cafa5-l-min10 \
  dataset.batch_size=128 dataset.num_workers=4 trainer.max_epochs=50 trainer.accelerator=auto \
  +trainer.gradient_clip_val=0.1 +trainer.gradient_clip_algorithm=norm \
  seed=$S exp_name=latentfusion_${G}_${a}_seed$S
```

### MeanPoolMLP on CAFA3

The four repartitions can also run in one script: [cafa3_split_sensitivity.md](cafa3_split_sensitivity.md).

```bash
MEAN3=data/embeddings/cafa3-esm1b-all-residuemean
STORE3="model.featuriser.precomputed_cfg.manifest_path=$MEAN3/manifest.json \
  model.featuriser.precomputed_cfg.cache_dir=$MEAN3 model.featuriser.precomputed_cfg.local_dir=$MEAN3"
OBO3=$REL/profuse-cafa3-L-min10/go.obo         # GO 2016-01-16, the same file in every CAFA3 release
# CAFA3 min10, original split (no validation split: the data module holds out a random 10%)
profuse train model=esm_precomputed_preset dataset=cafa3 dataset.source=$TV/profuse-cafa3-L-min10 \
  dataset.format=null dataset.dataset_name=null dataset.download_if_missing=false dataset.go_obo_path=$OBO3 \
  dataset.aspect=$A dataset.batch_size=128 dataset.num_workers=4 model.aspect=$A $STORE3 \
  'model.head.hidden_dims=[512,512]' model.head.dropout=0.1 trainer.max_epochs=50 trainer.accelerator=auto test=false \
  seed=$S exp_name=meanpoolmlp_cafa3_min10_${a}_seed$S \
  hydra.run.dir=models/profuse-cafa3-l-min10/$A/meanpoolmlp_cafa3_min10_${a}_seed$S
# repartitions: SPLIT = profuse-cafa3-L-min10_random_tv | profuse-cafa3-L-min10_seqsim_s30_tv (head [512,512])
#               or profuse-cafa3-L-min50_random_tv | profuse-cafa3-L-min50_seqsim_s30_tv (head [512])
SPLIT=profuse-cafa3-L-min10_random_tv; HID3='[512,512]'
profuse train model=esm_precomputed_preset dataset=cafa3 dataset.source=$TV/$SPLIT dataset.format=null \
  dataset.dataset_name=$SPLIT dataset.download_if_missing=false dataset.go_obo_path=$OBO3 \
  dataset.aspect=$A model.aspect=$A $STORE3 model.head.hidden_dims=$HID3 model.head.dropout=0.1 \
  trainer.max_epochs=50 test=false seed=$S exp_name=meanpoolmlp_${SPLIT}_${a}_seed$S
```

#### C3 → C5 transfer

The CAFA3 min10 models above, predicted on the profuse-cafa5 test set. Score as in [Evaluation](#evaluation).

```bash
RUN3=models/profuse-cafa3-l-min10/$A/meanpoolmlp_cafa3_min10_${a}_seed$S       # a CAFA3 min10 run of this section
EXP=meanpoolmlp_cafa3_min10_to_cafa5_${a}_seed$S
X=outputs/c3_to_c5/$A/$EXP                                                      # patched config and checkpoint link
python experiments/scripts/paper/retarget_store.py --model-dir $RUN3/checkpoints --store $MEAN --out $X
profuse inference inference.model_source=local inference.model_dir=$X \
  inference.model_filename=best_model.ckpt inference.source=dataset inference.split=test \
  inference.enforce_label_space_match=false inference.output_csv=$PWD/predictions/$EXP/predictions_$A.csv \
  +inference.dataset.source=$REL/profuse-cafa5 +inference.dataset.format=null +inference.dataset.dataset_name=null \
  +inference.dataset.download_if_missing=false +inference.dataset.go_obo_path=$OBO +inference.dataset.aspect=$A \
  +inference.dataset.transform_labels=true +inference.dataset.dataset_type=sequence
```

### StructGNN on PDBch

Training writes the test predictions to `output_dir`. Run one job per aspect first, so the graph cache is built
before parallel runs. All 30 runs: [pdbch.md](pdbch.md).

```bash
PDBCH=data/benchmarks/pdbch
NC=""; [[ $A == BPO ]] && NC=dataset.num_classes=1943; [[ $A == CCO ]] && NC=dataset.num_classes=320
EXP=structgnn_onehot_pdbch_s${S}_$a
profuse train model=structgnn dataset=pdb dataset.source=$PDBCH dataset.aspect=$A $NC \
  seed=$S trainer.max_epochs=100 trainer.accelerator=auto dataset.batch_size=32 \
  exp_name=$EXP output_dir=predictions/pdbch/structgnn_onehot \
  dataset.label_map_path=models/pdbch/$A/$EXP/label_map_$A.json hydra.run.dir=models/pdbch/$A/$EXP
# ESM: residue memmap data/embeddings/pdb_esm1b/memmap (Embeddings), read in 8 dataloader workers
EXP=structgnn_esm_pdbch_s${S}_$a
profuse train model=structgnn_esm dataset=pdb dataset.source=$PDBCH dataset.aspect=$A $NC \
  seed=$S trainer.max_epochs=100 trainer.accelerator=auto dataset.batch_size=32 \
  +dataset.featurize_in_dataloader=true dataset.num_workers=8 \
  exp_name=$EXP output_dir=predictions/pdbch/structgnn_esm \
  dataset.label_map_path=models/pdbch/$A/$EXP/label_map_$A.json hydra.run.dir=models/pdbch/$A/$EXP
```

### ProteinCNN on CAFA3 min50

Seeds 0, 1 and 2.

```bash
profuse train model=deepgoplus dataset=cafa3 dataset.source=$TV/profuse-cafa3-L-min50 \
  dataset.format=split_proteins dataset.dataset_name=profuse-cafa3-l-min50 dataset.download_if_missing=false \
  dataset.go_obo_path=$REL/profuse-cafa3-L-min50/go.obo dataset.aspect=$A dataset.num_classes=null \
  trainer.max_epochs=20 dataset.batch_size=128 test=false \
  exp_name=proteincnn_cafa3_min50_${a}_seed$S seed=$S
```

## Inference

```bash
EXP=proteincnn_esm_min10_${a}_seed$S           # a training run
RUN=models/profuse-cafa5-l-min10/$A/$EXP
profuse inference inference.model_source=local inference.model_dir=$RUN/checkpoints \
  inference.model_filename=best_model.ckpt inference.source=dataset inference.split=test \
  inference.enforce_label_space_match=false inference.output_csv=$PWD/predictions/$EXP/predictions_$A.csv \
  +inference.dataset.source=$REL/profuse-cafa5 +inference.dataset.format=null +inference.dataset.dataset_name=null \
  +inference.dataset.download_if_missing=false +inference.dataset.go_obo_path=$OBO +inference.dataset.aspect=$A \
  +inference.dataset.transform_labels=true +inference.dataset.dataset_type=sequence
```

- AttnPoolMLP trained with BCE: add `inference.apply_hierarchy_constraint=false`.
- CAFA3 models: `+inference.dataset.source=$REL/profuse-cafa3-L-min10 +inference.dataset.go_obo_path=$OBO3`.
- No GPU: `inference.device=auto inference.map_location=auto`.
- `inference.output_csv` must be an absolute path.

## Evaluation

`metrics_best.csv` has one row per metric at its best threshold (`f`, `f_w`, `s`, `s_w`); `aupr`, `aupr_w` and
`aupr_term_macro` (AUPR_t) are threshold-free.

**profuse-cafa5** (views All and `seq_30`):

```bash
PRED=predictions/$EXP/predictions_$A.csv
profuse evaluate $REL/profuse-cafa5/test_annotations.tsv $PRED --go-obo $OBO --ia-file $REL/profuse-cafa5/IA.txt \
  --test-subset-manifest $REL/profuse-cafa5/test.csv --test-subset seq_30 \
  --th-step 0.001 --exclude-generic True --allow-orphans False --n-cpu 4 --save-dir results/$EXP/$A
```

**CAFA3** (views All and `seq_30`):

```bash
R3=$REL/profuse-cafa3-L-min10
profuse evaluate $R3/test_annotations.tsv $PRED --go-obo $R3/go.obo --ia-file $R3/IA.txt \
  --test-subset-manifest $R3/test.csv --test-subset seq_30 \
  --th-step 0.001 --exclude-generic True --allow-orphans False --n-cpu 4 --save-dir results/$EXP/$A
```

**AUPR_t by term group** (profuse-cafa5, min10 terms):

```bash
mkdir -p data/scoring
TERM_FILTERS='frequency:0-10;frequency:10-20;frequency:20-50;frequency:50-100;frequency:100-max;ia:0-0;ia:0-1;ia:1-2;ia:2-4;ia:4-max;depth:0-4;depth:4-7;depth:7-10;depth:10-max'
python - <<'EOF'
import pandas as pd
REL = "data/releases"
test = pd.read_csv(f"{REL}/profuse-cafa5/test_annotations.tsv", sep="\t", keep_default_na=False)
voc = pd.read_csv(f"{REL}/profuse-cafa5-L-min10/train_annotations.tsv", sep="\t",
                  keep_default_na=False)[["term", "aspect"]].drop_duplicates()
test.merge(voc, on=["term", "aspect"]).to_csv("data/scoring/cafa5_test_min10cut.tsv", sep="\t", index=False)
EOF
profuse evaluate data/scoring/cafa5_test_min10cut.tsv $PRED --go-obo $OBO --ia-file $REL/profuse-cafa5/IA.txt \
  --train-annotations $REL/profuse-cafa5-L-min10/train_annotations.tsv --term-filters "$TERM_FILTERS" \
  --th-step 0.001 --exclude-generic True --allow-orphans False --n-cpu 4 --save-dir results_termbins/$EXP/$A
```

**PDBch** (views All, `seq_30` and `struct_tm50`). `inputs` writes the ground truth and IA file; `novelty` adds the
`struct_tm50` subset.

```bash
PDBCH=data/benchmarks/pdbch
GO19=data/raw/go/2019-11-01/go-basic.obo      # https://release.geneontology.org/2019-11-01/ontology/go-basic.obo
P=pdbch_scoring
python experiments/scripts/paper/build_pdbch_scoring.py inputs --pdbch $PDBCH --go-obo $GO19 --out $P
python experiments/scripts/paper/build_pdbch_scoring.py novelty --pdbch $PDBCH --out $P --foldseek foldseek   # CPU, ~5 min
```

```bash
profuse evaluate $P/test_annotations.tsv $PRED --go-obo $GO19 --ia-file $P/IA_pdbch_train.txt \
  --test-subset-manifest $P/test_manifest.csv --test-subset seq_30 \
  --th-step 0.001 --exclude-generic True --allow-orphans False --n-cpu 4 --save-dir results/pdbch/$EXP/$A
profuse evaluate $P/test_annotations_struct_tm50.tsv $PRED --go-obo $GO19 --ia-file $P/IA_pdbch_train.txt \
  --th-step 0.001 --exclude-generic True --allow-orphans False --n-cpu 4 \
  --save-dir results/pdbch/$EXP/$A/subset_struct_tm50
```

Without the `novelty` step, `--test-subset-manifest experiments/data/pdbch_test_manifest.csv --test-subset seq_30
--test-subset struct_tm50` gives all three views in one run.

## Alignment baselines

```bash
BASE=diamond                                   # diamond | blast | mmseqs2
case $BASE in
  diamond) SET="baseline.k=300 baseline.e_value=0.001 baseline.sensitivity=sensitive" ;;
  blast)   SET="baseline.k=300 baseline.e_value=0.001" ;;
  mmseqs2) SET="baseline.k=300 baseline.e_value=0.001 baseline.sensitivity=sensitive" ;;   # -s 5.7
esac
W=baselines/$BASE/$A
profuse baseline mode=train_eval baseline=$BASE $SET dataset=profuse-cafa5 dataset.source=$REL/profuse-cafa5 \
  dataset.format=null dataset.dataset_name=profuse-cafa5 dataset.download_if_missing=false dataset.go_obo_path=$OBO \
  dataset.aspect=$A exp_name=${BASE}_profuse_cafa5_$A baseline.work_dir=$W output_dir=$W/test_pred
```

Restricted to the min10 label space (min10 comparisons):

```bash
LMAP10=models/profuse-cafa5-l-min10/$A/proteincnn_esm_min10_${a}_seed1/go_terms_to_ids.json   # any min10 run
python - $W/test_pred/predictions_${A}_$BASE.csv $LMAP10 predictions/${BASE}_min10/predictions_$A.csv <<'EOF'
import json, os, sys, pandas as pd
src, lmap, out = sys.argv[1:]
df = pd.read_csv(src)
os.makedirs(os.path.dirname(out), exist_ok=True)
df[df.go_term_id.isin(set(json.load(open(lmap))))].to_csv(out, index=False)
EOF
```

**Foldseek on PDBch** (`SCHEME`: `bitscore_identity` or `tm_score`):

```bash
SCHEME=bitscore_identity; EXP=foldseek_${SCHEME}_pdbch_$a; RUN=models/pdbch/$A/$EXP
profuse baseline mode=train_eval baseline=foldseek dataset=pdb dataset.source=data/benchmarks/pdbch \
  dataset.aspect=$A exp_name=$EXP baseline.scoring_scheme=$SCHEME baseline.k=300 baseline.e_value=1e-3 \
  baseline.foldseek_sensitivity=9.5 baseline.structure_suffix=.pdb baseline.similarity_metric=pident \
  baseline.work_dir=$RUN dataset.label_map_path=$RUN/label_map_$A.json hydra.run.dir=$RUN \
  output_dir=predictions/pdbch/foldseek_$SCHEME
```

## Homology combinations (+WS, +LD)

Each seed is combined and scored separately. `profuse ensemble` does not overwrite an output: use a fresh
`output_dir` per run.

```bash
DMD=baselines/diamond/$A                                     # work_dir of the DIAMOND baseline
PRIOR=predictions/$EXP/predictions_$A.csv                     # model predictions (Inference)
LMAP=${PRIOR%.csv}.go_terms_to_ids.json                       # their label map (written by inference)
DATA="dataset=profuse-cafa5 dataset.source=$REL/profuse-cafa5 dataset.format=null dataset.dataset_name=profuse-cafa5 \
  dataset.download_if_missing=false dataset.go_obo_path=$OBO dataset.aspect=$A trainer.accelerator=cpu"
```

**+WS** (weighted sum with DIAMOND, in the model's label space):

```bash
profuse ensemble ensemble_members=homology_ws ensemble_combiner=deepgoplus \
  ensemble_members.members.0.filepath=$DMD/test_pred/predictions_${A}_diamond.csv \
  ensemble_members.members.1.filepath=$PRIOR \
  +ensemble_combiner.label_space._target_=profuse.models.ensemble.base.GlobalFixedLabelSpace \
  +ensemble_combiner.label_space.label_map=$LMAP $DATA exp_name=ws_$EXP output_dir=combined/ws/$EXP
```

**+LD** (label diffusion with the model scores as prior). `dataset.batch_size=10000` diffuses all test proteins of an
aspect together; smaller batches give different scores.

```bash
LD="ensemble_combiner=sprofgo ensemble_combiner.reference_dir=$DMD ensemble_combiner.label_map=$LMAP \
  ensemble_combiner.combiner.diffusion.aligner.k=300 ensemble_combiner.combiner.diffusion.aligner.sensitivity=sensitive \
  dataset.batch_size=10000"
profuse ensemble ensemble_members=homology_ld ensemble_members.members.0.filepath=$PRIOR $LD $DATA \
  exp_name=ld_$EXP output_dir=combined/ld/$EXP
```

**Zero-prior LD** (homology only):

```bash
printf 'protein_id,go_term_id,score\n' > empty_prior.csv
LMAP=predictions/proteincnn_esm_min10_${a}_seed1/predictions_$A.go_terms_to_ids.json
profuse ensemble ensemble_members=homology_ld ensemble_members.members.0.filepath=empty_prior.csv \
  ensemble_combiner=sprofgo ensemble_combiner.reference_dir=$DMD ensemble_combiner.label_map=$LMAP \
  ensemble_combiner.combiner.diffusion.aligner.k=300 ensemble_combiner.combiner.diffusion.aligner.sensitivity=sensitive \
  dataset.batch_size=10000 $DATA exp_name=ld_zero_prior output_dir=combined/ld_zero_prior
```

**Label diffusion as a baseline** (same diffusion; for zero-prior LD pass `empty_prior.csv` and
`baseline.prior_label_map=$LMAP`):

```bash
profuse baseline mode=train_eval baseline=label_diffusion baseline.k=300 baseline.e_value=0.001 \
  baseline.sensitivity=sensitive baseline.include_val_in_reference=false baseline.identity_cutoff=0.1 \
  baseline.diffusion_lambda=1.0 baseline.prior_predictions=$PRIOR \
  dataset=profuse-cafa5 dataset.source=$REL/profuse-cafa5 dataset.format=null dataset.dataset_name=profuse-cafa5 \
  dataset.download_if_missing=false dataset.go_obo_path=$OBO dataset.aspect=$A \
  exp_name=ld_$EXP baseline.work_dir=combined/ld_reference/$A output_dir=combined/ld/$EXP
```

**SPROF-GO's own label diffusion** (comparison with the authors' code: the MCLoss runs of the SPROF-GO recipe, with
SPROF-GO's default search settings):

```bash
EXP=attnpoolmlp_sprofgo_mcloss_${a}_seed$S
profuse baseline mode=train_eval baseline=label_diffusion baseline.prior_predictions=predictions/$EXP/predictions_$A.csv \
  dataset=profuse-cafa5 dataset.source=$REL/profuse-cafa5 dataset.format=null dataset.dataset_name=profuse-cafa5 \
  dataset.download_if_missing=false dataset.go_obo_path=$OBO dataset.aspect=$A \
  exp_name=ld_sprofgo_$EXP baseline.work_dir=combined/ld_sprofgo_reference/$A output_dir=combined/ld_sprofgo/$EXP
```

## Seed ensembles

**Seed ensemble** (mean score over the five seeds):

```bash
python experiments/scripts/paper/seed_ensemble.py --out predictions/${EXP%_seed*}_mean/predictions_$A.csv \
  predictions/${EXP%_seed*}_seed{1,2,3,4,5}/predictions_$A.csv
```

**Seed ensemble + LD** (`$LD` and `$DATA` from [Homology combinations](#homology-combinations-ws-ld)):

```bash
SEEDS=""; for i in 0 1 2 3 4; do
  SEEDS="$SEEDS ensemble_members.members.$i.filepath=predictions/${EXP%_seed*}_seed$((i+1))/predictions_$A.csv"; done
profuse ensemble ensemble_members=seed_ensemble $SEEDS $LD $DATA \
  exp_name=ld_e5_${EXP%_seed*} output_dir=combined/ld_e5/${EXP%_seed*}
```
