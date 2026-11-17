# Reproducing the paper's experiments

The commands behind the paper's results, in the order you would run them: data and embeddings, training of every
model and recipe, inference, evaluation, alignment baselines, homology combinations, seed ensembles and the official
CAFA 5 scoring. Everything starts from the released datasets.

New here? Read [README.md](README.md) first: it walks through one experiment end to end and shows how to adapt it.

```
released datasets ──► embeddings ──► train ──► predict ──► evaluate
                                                  │
              alignment baselines ────────────────┼──► homology combinations (+WS, +LD)
                                                  └──► seed ensembles, official CAFA 5 scoring
```

| Paper name | Config | Input | Commands |
|---|---|---|---|
| ProteinCNN (One-hot) | `model=deepgoplus` | sequence | [profuse-cafa5](#proteincnn-one-hot-and-esm), [CAFA3 min50](#proteincnn-on-cafa3-min50-deepgocnn-comparison) |
| ProteinCNN (ESM) | `model=deepgoplus_w_esm1b` | ESM-1b residues | [profuse-cafa5](#proteincnn-one-hot-and-esm) |
| MeanPoolMLP (ESM) | `model=esm_precomputed_preset` | ESM-1b protein means | [profuse-cafa5](#meanpoolmlp-esm), [CAFA3](#meanpoolmlp-on-cafa3-min10-min50-and-the-repartitions) |
| AttnPoolMLP (ESM) | `model=attn_pool_mlp_esm1b` | ESM-1b residues | [shared recipe](#attnpoolmlp-shared-recipe), [SPROF-GO recipe](#attnpoolmlp-sprof-go-recipe-bce-and-mcloss) |
| CrossAttnFusion (anc2vec / SBERT / Index) | `model=cross_attn_fusion_esm1b_{anc2vec,sbert,index}` | ESM-1b residues + GO-term embeddings | [shared recipe](#crossattnfusion-shared-recipe-anc2vec), [PFresGO-derived recipe](#crossattnfusion-pfresgo-derived-recipe-anc2vec-sbert-index) |
| LatentFusion (anc2vec / SBERT / Index) | `model=latent_fusion_esm1b_{anc2vec,sbert,index}` | ESM-1b protein means + GO-term embeddings | [LatentFusion](#latentfusion-anc2vec-sbert-index) |
| StructGNN (One-hot), (ESM) | `model=structgnn`, `model=structgnn_esm` | PDBch structures | [StructGNN](#structgnn-one-hot-esm-on-pdbch) |
| BLASTp, DIAMOND, MMseqs2; Foldseek | `baseline=blast \| diamond \| mmseqs2 \| foldseek` | sequences; structures | [Alignment baselines](#alignment-baselines) |
| +WS, +LD | `ensemble_combiner=deepgoplus`, `sprofgo` | prediction files | [Homology combinations](#homology-combinations-ws-ld) |

Conventions:

- Commands run from the repository root. The Hydra entry points are Python modules (`python -m profuse.train`,
  `profuse.inference`, `profuse.baseline`, `profuse.ensemble`, `profuse.embed_protein`); `profuse evaluate` is the
  click CLI (`python -m profuse.cli evaluate` is the same command).
- One command is one aspect (`BPO`, `CCO` or `MFO`) and one seed. The paper reports the mean ± standard deviation of
  the per-seed scores over five seeds.
- Select the GPU with `CUDA_VISIBLE_DEVICES`. Append `--cfg job` to any `python -m profuse.*` command to print the
  composed config instead of running it.

Contents:

- [Environment](#environment)
- [Data and embeddings](#data-and-embeddings)
- [Training](#training)
- [Inference](#inference)
- [Evaluation](#evaluation)
- [Alignment baselines](#alignment-baselines)
- [Homology combinations (+WS, +LD)](#homology-combinations-ws-ld)
- [Seed ensembles and the CAFA 5 stacking](#seed-ensembles-and-the-cafa-5-stacking)
- [Official CAFA 5 scoring (cafaeval)](#official-cafa-5-scoring-cafaeval)

## Environment

One conda environment built from `env.yml` with profuse installed in editable mode (`pip install -e .`): Python
3.10.13, PyTorch 2.7.1+cu126. External tools: DIAMOND 2.1.11 and Foldseek (version string `10.941cd33`) in the same
environment, MMseqs2 (commit `76da68ad7577378410c075049e18666fcc94f8d1`), BLAST+ 2.17.0. The official CAFA 5 scoring
uses a separate environment ([official CAFA 5 scoring](#official-cafa-5-scoring-cafaeval)).

```bash
export WANDB_MODE=disabled HYDRA_FULL_ERROR=1   # or log to W&B offline
```

## Data and embeddings

### Released datasets

The benchmark datasets are released as archives in the Hugging Face dataset repository
[lifelu/profuse-datasets](https://huggingface.co/datasets/lifelu/profuse-datasets), with a dataset card
(`README.md`) and `SHA256SUMS`. Download them and unpack each into one directory, `data/releases/` below (`REL`):

```bash
REL=data/releases
huggingface-cli download lifelu/profuse-datasets --repo-type dataset --local-dir $REL --exclude "other_benchmarks/*"
(cd $REL && sha256sum -c SHA256SUMS && for z in *.zip; do unzip -q -o $z; done)
```

Each archive unpacks to a directory of its name, a benchmark in the profuse layout (`$REL/profuse-cafa5/`,
`$REL/profuse-cafa5-L-min10/`, ...). The paper calls the label-space variants `profuse-cafa5-min10`,
`profuse-cafa3-min50` and so on; the archives carry an `L-` before the filter.

The archives are also registered benchmarks: `profuse download-dataset --benchmark profuse-cafa5-l-min10` downloads
and unpacks one of them into `data/benchmarks/profuse-cafa5-l-min10/`. That route writes the directory names in lower
case; the commands below use the names of the archives under `$REL`.

| Archive | Train | Val | Test | Used for |
|---|---:|---:|---:|---|
| `profuse-cafa5` (all GO terms) | 140,737 | 1,563 | 582 | test set and scoring, alignment baselines, +LD reference |
| `profuse-cafa5-L-min10` | 140,737 | 1,562 | 582 | training of all CAFA 5 models |
| `profuse-cafa5-L-min50` | 140,732 | 1,560 | 582 | min50 models |
| `profuse-cafa5-L-min10_random_tv`, `_seqsim_s30_tv` | 126,663 / 126,673 | 14,074 / 14,064 | 582 | train/validation repartitions |
| `profuse-cafa3-L-min10`, `-L-min50` | 66,840 | – | 3,328 | CAFA3 training and scoring |
| `profuse-cafa3-L-min{10,50}_random_tv`, `_seqsim_s30_tv` | 60,054 – 60,156 | 6,684 – 6,786 | 3,328 | CAFA3 split sensitivity ([cafa3_split_sensitivity.md](cafa3_split_sensitivity.md)) |
| `cafa5-official-nklk` (test only) | – | – | 4,011 | official CAFA 5 NK/LK ground truth ([official CAFA 5 scoring](#official-cafa-5-scoring-cafaeval)) |

Counts are proteins with annotations. `-L-min10` / `-L-min50` restrict the label space to GO terms with a minimum
annotation support of 10 / 50 proteins; `_random_tv` / `_seqsim_s30_tv` split the training proteins 90/10 at random
or at 30% sequence identity.

A release directory holds:

- `{train,val,test}_annotations.tsv` (`EntryID`, `term`, `aspect`; propagated over `is_a` and `part_of`, without the
  three root terms), `{train,val,test}_sequences.fasta` and the split files `{train,val,test}.txt`;
- `go-basic.obo` / `go.obo` (GO 2023-01-01 for profuse-cafa5, 2016-01-16 for profuse-cafa3) and `IA.txt`, the
  information-accretion weights used for the weighted metrics;
- `test.csv`, the test-subset manifest: low-homology flags `seq_30` … `seq_95` (sequence identity to the training
  and validation proteins for profuse-cafa5, to the CAFA 3 training set for profuse-cafa3) and, for profuse-cafa5,
  `LK` and `NK_easy` / `NK_intermediate` / `NK_hard` / `NK_remote`.

profuse-cafa5 is a temporal benchmark in the style of CAFA 5: training is the UniProt-GOA 2022-11-17 snapshot, and
validation and test hold the annotations that proteins gain in the two following intervals (to 2023-07-12, and to
2023-12-04). A no-knowledge (NK) protein had no experimental annotation before; a limited-knowledge (LK) protein is
scored only in its newly annotated aspects.

**Every archive of a family ships the same full test set**, which is not restricted to the training label space. Two
consequences shape the commands below:

1. **Train from a train/validation view.** The data loader builds a model's label space from all the splits it
   finds, so models are trained from a view of the release without the test files. The label space is then that of
   the training data.
2. **Predict and score on the release itself.** Predictions are made for the test split of `$REL/profuse-cafa5`
   (or `$REL/profuse-cafa3-L-min10`) and scored against its `test_annotations.tsv`; each model predicts in its own
   label space.

```bash
REL=data/releases                    # the unpacked release archives
TV=data/train_views                  # their train/validation views
for r in profuse-cafa5-L-min10 profuse-cafa5-L-min50 profuse-cafa3-L-min10 profuse-cafa3-L-min50 \
         profuse-cafa3-L-min{10,50}_{random,seqsim_s30}_tv; do
  mkdir -p $TV/$r && ln -sf $(realpath $REL/$r)/{train,val}* $(realpath $REL/$r)/*.obo $TV/$r/
done
```

`profuse-cafa3-L-min10` and `-L-min50` have no validation split (their validation files are empty): the data module
then holds out a random 10% of the training proteins (`random_state` 42).

**PDBch** is the DeepFRI nrPDB-GO release; `profuse download-dataset --benchmark pdbch` puts it in
`data/benchmarks/pdbch`. Its labels are used as released, without propagation. **CAFA 5** (the Kaggle data, needed
only for the [official CAFA 5 scoring](#official-cafa-5-scoring-cafaeval)) is `profuse download-dataset --benchmark cafa5`.

### Embeddings

Models read precomputed embeddings; build each store once. All need a GPU except the GO-term stores.

**ESM-1b residue embeddings (profuse-cafa5)**, read by ProteinCNN (ESM), AttnPoolMLP and CrossAttnFusion: residue
shards, a memmap built from them, and the memmap trimmed to each sequence's length.

```bash
# 1) residue shards -> data/embeddings/profuse-cafa5-esm1b-residue-all (manifest.json, shard_*.pt)
python -m profuse.embed_protein --config-name embed_residue dataset=profuse-cafa5 dataset.source=$REL/profuse-cafa5 \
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

The trimmed memmap is large (about 142,900 proteins, 1,280 values per residue). Copy it to a local NVMe disk and point
`$RES` ([Training](#training)) at the copy: training speed is bounded by reads from this store.

**ESM-1b protein embeddings** (the mean over a protein's residues), read by MeanPoolMLP and LatentFusion:

```bash
# profuse-cafa5 -> data/embeddings/profuse-cafa5-esm1b-all-residuemean
python -m profuse.embed_protein dataset=profuse-cafa5 dataset.source=$REL/profuse-cafa5 dataset.format=null \
  dataset.download_if_missing=false encoder=esm1b pooling=mean \
  embedding.output_dir=data/embeddings/profuse-cafa5-esm1b-all-residuemean
# CAFA3 -> data/embeddings/cafa3-esm1b-all-residuemean
python -m profuse.embed_protein dataset=cafa3 dataset.source=$REL/profuse-cafa3-L-min10 dataset.format=null \
  dataset.download_if_missing=false encoder=esm1b pooling=mean \
  embedding.output_dir=data/embeddings/cafa3-esm1b-all-residuemean
```

**GO-term embeddings** for CrossAttnFusion and LatentFusion (43,248 terms of the profuse-cafa5 `go-basic.obo`):

```bash
# anc2vec, 256-d (the script's defaults are 200-d, batch 64)
python scripts/build_anc2vec_embeddings.py --go-obo $REL/profuse-cafa5/go-basic.obo \
  --embedding-sz 256 --batch-sz 512 --num-epochs 100 --output-dir data/embeddings/profuse-cafa5-anc2vec-go
# SBERT, 768-d (pritamdeka/S-BioBert-snli-multinli-stsb)
python scripts/build_sbert_embeddings.py --go-obo $REL/profuse-cafa5/go-basic.obo \
  --output-dir data/embeddings/profuse-cafa5-sbert-go
```

The "Index" variants learn one embedding per term and need no store.

**PDBch ESM-1b residues** for StructGNN (ESM): shards, then a memmap whose index is re-keyed from the PDBch file
keys (`154L-A_1`) to the dataset's chain ids (`154l_A`). Details: [pdbch.md](pdbch.md#esm-1b-residue-embeddings-structgnn-esm-only).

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

Shared variables. One aspect and one seed per run; the paper trains BPO, CCO and MFO with five seeds, 1-5 unless
noted below.

```bash
A=BPO; a=bpo                                   # aspect: BPO | CCO | MFO, and in lower case
S=1                                            # seed
REL=data/releases; TV=data/train_views         # Released datasets
OBO=$REL/profuse-cafa5/go-basic.obo
RES=data/embedding_store/profuse-cafa5-esm1b-residue-all-trimmed-memmap   # ESM-1b residue memmap
MEAN=data/embeddings/profuse-cafa5-esm1b-all-residuemean                  # ESM-1b protein means
MIN10="dataset=profuse-cafa5 dataset.source=$TV/profuse-cafa5-L-min10 dataset.format=null \
  dataset.download_if_missing=false dataset.go_obo_path=$OBO dataset.aspect=$A test=false"
HID='[1024,512]'; DROP=0.2                     # MLP head for BPO; CCO and MFO: HID='[512,512]'; DROP=0.1
L=1                                            # CrossAttnFusion decoder layers: 1 for BPO, 2 for CCO and MFO
```

A run writes `models/<dataset_name>/<ASPECT>/<exp_name>/`: the checkpoint `checkpoints/best_model.ckpt`, its config
`checkpoints/config.yaml` and the label map `go_terms_to_ids.json`. Defaults not overridden below
(`profuse/conf/train.yaml`): AdamW, lr 1e-3, weight decay 0, BCE, no LR scheduler, at most 10 epochs, early stopping
on the validation loss with patience 10, best-`val_loss` checkpoint.

Two recipes recur. The **shared recipe** (AdamW lr 1e-3, weight decay 0, batch 128, at most 50 epochs, patience 10)
trains MeanPoolMLP, AttnPoolMLP, LatentFusion and CrossAttnFusion for the primary results; ProteinCNN and StructGNN
have their own settings. The **authors' recipes** take the optimiser settings of SPROF-GO (for AttnPoolMLP, with
SPROF-GO's prediction head) and of PFresGO (for CrossAttnFusion) with batch 16 and at most 20 epochs, a smaller
budget than the original papers ([attnpoolmlp.md](attnpoolmlp.md), [crossattnfusion.md](crossattnfusion.md)). They
are used for the comparison with the authors' code and for the training-configuration comparison.

### ProteinCNN (One-hot and ESM)

Batch 16, at most 10 epochs, linear head over the 8,192-d CNN features (512 filters per kernel size, kernels up to
129).

```bash
# One-hot
python -m profuse.train model=deepgoplus $MIN10 dataset.dataset_name=profuse-cafa5-l-min10 \
  dataset.batch_size=16 dataset.num_workers=4 dataset.shuffle_train=true \
  seed=$S exp_name=proteincnn_onehot_min10_${a}_seed$S
# ESM: ESM-1b residues read in the dataloader workers
python -m profuse.train model=deepgoplus_w_esm1b +dataset.featurize_in_dataloader=true \
  model.featuriser.cfg.precomputed_cfg.cache_dir=$RES $MIN10 dataset.dataset_name=profuse-cafa5-l-min10 \
  dataset.batch_size=16 dataset.num_workers=4 dataset.shuffle_train=true \
  seed=$S exp_name=proteincnn_esm_min10_${a}_seed$S
```

The validation loss of these runs is lowest at epoch 3-5 and rises afterwards, so
`callbacks.early_stopping.patience=3` stops earlier and keeps the same checkpoint.

### MeanPoolMLP (ESM)

Head `$HID` / `$DROP` per aspect, batch 128, at most 50 epochs.

```bash
python -m profuse.train model=esm_precomputed_preset $MIN10 dataset.dataset_name=null \
  dataset.batch_size=128 dataset.num_workers=4 model.aspect=$A \
  model.featuriser.precomputed_cfg.manifest_path=$MEAN/manifest.json \
  model.featuriser.precomputed_cfg.cache_dir=$MEAN model.featuriser.precomputed_cfg.local_dir=$MEAN \
  model.head.hidden_dims=$HID model.head.dropout=$DROP trainer.max_epochs=50 trainer.accelerator=auto \
  seed=$S exp_name=meanpoolmlp_min10_${a}_seed$S hydra.run.dir=models/profuse-cafa5-l-min10/$A/meanpoolmlp_min10_${a}_seed$S
```

The reported MeanPoolMLP results (here and on CAFA3 below) are seeds 1-4 and one run without `seed=`.

### AttnPoolMLP, shared recipe

The MeanPoolMLP head and optimiser on attention-pooled residues: BCE, AdamW lr 1e-3, weight decay 0, batch 128, at
most 50 epochs, patience 10; head `$HID` / `$DROP` per aspect.

```bash
python -m profuse.train model=attn_pool_mlp_esm1b objective=bce $MIN10 dataset.dataset_name=profuse-cafa5-l-min10 \
  dataset.num_workers=4 +dataset.featurize_in_dataloader=true dataset.shuffle_train=true \
  model.featuriser.cfg.precomputed_cfg.cache_dir=$RES model.heads.hidden_dims=$HID model.heads.dropout=$DROP \
  optimizer.optimizer._target_=torch.optim.AdamW optimizer.optimizer.lr=1e-3 optimizer.optimizer.weight_decay=0.0 \
  dataset.batch_size=128 trainer.max_epochs=50 callbacks.early_stopping.patience=10 \
  seed=$S exp_name=attnpoolmlp_shared_${a}_seed$S
```

The hierarchy max constraint (MCM, `hierarchy_constraint/max.yaml`) stays in the model, so the validation loss is
computed with it; the reported predictions are made without it (`inference.apply_hierarchy_constraint=false`,
[Inference](#inference)). Model details: [attnpoolmlp.md](attnpoolmlp.md).

### AttnPoolMLP, SPROF-GO recipe (BCE and MCLoss)

Head [2048], dropout 0.1 (config defaults); Adam lr 2e-4, betas (0.9, 0.99), weight decay 1e-5, batch 16, at most 20
epochs, patience 4.

```bash
python -m profuse.train model=attn_pool_mlp_esm1b objective=bce $MIN10 dataset.dataset_name=profuse-cafa5-l-min10 \
  dataset.batch_size=16 dataset.num_workers=4 +dataset.featurize_in_dataloader=true dataset.shuffle_train=true \
  optimizer.optimizer._target_=torch.optim.Adam optimizer.optimizer.lr=2e-4 optimizer.optimizer.weight_decay=1e-5 \
  '+optimizer.optimizer.betas=[0.9,0.99]' trainer.max_epochs=20 callbacks.early_stopping.patience=4 \
  model.featuriser.cfg.precomputed_cfg.cache_dir=$RES seed=$S exp_name=attnpoolmlp_sprofgo_bce_${a}_seed$S
# MCLoss: the same command with objective=mcloss (exp_name e.g. attnpoolmlp_sprofgo_mcloss_${a}_seed$S)
```

The BCE runs (training-configuration comparison) are predicted with MCM off
(`inference.apply_hierarchy_constraint=false`), the MCLoss runs (comparison with the authors' code) with MCM on, the
default, as in SPROF-GO.

### CrossAttnFusion, shared recipe (anc2vec)

Decoder layers `$L` (1 for BPO, 2 for CCO and MFO), bf16 mixed precision, AdamW lr 1e-3, weight decay 0, batch 128, at
most 50 epochs, patience 10.

```bash
python -m profuse.train model=cross_attn_fusion_esm1b_anc2vec model.fusion.num_layers=$L objective=bce $MIN10 \
  dataset.dataset_name=profuse-cafa5-l-min10 dataset.num_workers=2 +dataset.featurize_in_dataloader=true \
  dataset.shuffle_train=true +trainer.precision=bf16-mixed model.featuriser.cfg.precomputed_cfg.cache_dir=$RES \
  optimizer.optimizer._target_=torch.optim.AdamW optimizer.optimizer.lr=1e-3 optimizer.optimizer.weight_decay=0.0 \
  trainer.max_epochs=50 callbacks.early_stopping.patience=10 dataset.batch_size=128 \
  seed=$S exp_name=crossattnfusion_shared_${a}_seed$S
```

Model details: [crossattnfusion.md](crossattnfusion.md).

### CrossAttnFusion, PFresGO-derived recipe (anc2vec, SBERT, Index)

Adam lr 1e-4, betas (0.95, 0.95), weight decay 0, batch 16, at most 20 epochs, patience 5, bf16 mixed precision.

```bash
G=anc2vec                                      # anc2vec | sbert | index
python -m profuse.train model=cross_attn_fusion_esm1b_$G model.fusion.num_layers=$L objective=bce $MIN10 \
  dataset.dataset_name=profuse-cafa5-l-min10 dataset.batch_size=16 dataset.num_workers=4 \
  +dataset.featurize_in_dataloader=true dataset.shuffle_train=true \
  optimizer.optimizer._target_=torch.optim.Adam optimizer.optimizer.lr=1e-4 optimizer.optimizer.weight_decay=0.0 \
  '+optimizer.optimizer.betas=[0.95,0.95]' trainer.max_epochs=20 callbacks.early_stopping.patience=5 \
  +trainer.precision=bf16-mixed model.featuriser.cfg.precomputed_cfg.cache_dir=$RES \
  seed=$S exp_name=crossattnfusion_pfresgo_${G}_${a}_seed$S
```

The min50 models are the same command on `$TV/profuse-cafa5-L-min50`.

### LatentFusion (anc2vec, SBERT, Index)

Protein (1280-d ESM-1b mean) and GO-term embeddings each pass through LayerNorm and an MLP with hidden layer [1024]
into a 512-d latent space; the score is their cosine similarity with a learnable logit scale (initial 3.0) and a
per-term bias; fusion dropout 0.1; a classwise refine head C → [512] → C with dropout 0.1
(`fusion/latent_fusion_esm1b.yaml`, `prediction_head/classwise_refine.yaml`). "Index" is a learnt 256-d embedding
per term. BCE, AdamW lr 1e-3, weight decay 0, batch 128, at most 50 epochs, patience 10, gradient-norm clipping at
0.1.

```bash
G=anc2vec                                      # anc2vec | sbert | index
python -m profuse.train model=latent_fusion_esm1b_$G objective=bce $MIN10 dataset.dataset_name=profuse-cafa5-l-min10 \
  dataset.batch_size=128 dataset.num_workers=4 trainer.max_epochs=50 trainer.accelerator=auto \
  +trainer.gradient_clip_val=0.1 +trainer.gradient_clip_algorithm=norm \
  seed=$S exp_name=latentfusion_${G}_${a}_seed$S
```

The configs read the protein store at `$MEAN` and the GO-term stores of [Embeddings](#embeddings).

### MeanPoolMLP on CAFA3 (min10, min50 and the repartitions)

```bash
MEAN3=data/embeddings/cafa3-esm1b-all-residuemean
STORE3="model.featuriser.precomputed_cfg.manifest_path=$MEAN3/manifest.json \
  model.featuriser.precomputed_cfg.cache_dir=$MEAN3 model.featuriser.precomputed_cfg.local_dir=$MEAN3"
OBO3=$REL/profuse-cafa3-L-min10/go.obo         # GO 2016-01-16, the same file in every CAFA3 release
# CAFA3 min10, original split (no validation split: the data module holds out a random 10%)
python -m profuse.train model=esm_precomputed_preset dataset=cafa3 dataset.source=$TV/profuse-cafa3-L-min10 \
  dataset.format=null dataset.dataset_name=null dataset.download_if_missing=false dataset.go_obo_path=$OBO3 \
  dataset.aspect=$A dataset.batch_size=128 dataset.num_workers=4 model.aspect=$A $STORE3 \
  'model.head.hidden_dims=[512,512]' model.head.dropout=0.1 trainer.max_epochs=50 trainer.accelerator=auto test=false \
  seed=$S exp_name=meanpoolmlp_cafa3_min10_${a}_seed$S \
  hydra.run.dir=models/profuse-cafa3-l-min10/$A/meanpoolmlp_cafa3_min10_${a}_seed$S
# repartitions: SPLIT = profuse-cafa3-L-min10_random_tv | profuse-cafa3-L-min10_seqsim_s30_tv (head [512,512])
#               or profuse-cafa3-L-min50_random_tv | profuse-cafa3-L-min50_seqsim_s30_tv (head [512])
SPLIT=profuse-cafa3-L-min10_random_tv; HID3='[512,512]'
python -m profuse.train model=esm_precomputed_preset dataset=cafa3 dataset.source=$TV/$SPLIT dataset.format=null \
  dataset.dataset_name=$SPLIT dataset.download_if_missing=false dataset.go_obo_path=$OBO3 \
  dataset.aspect=$A model.aspect=$A $STORE3 model.head.hidden_dims=$HID3 model.head.dropout=0.1 \
  trainer.max_epochs=50 test=false seed=$S exp_name=meanpoolmlp_${SPLIT}_${a}_seed$S
```

The repartition runs keep the dataset default batch size (16). The four repartitions, with prediction and scoring,
are one script: [cafa3_split_sensitivity.md](cafa3_split_sensitivity.md).

#### C3 → C5 transfer

The "C3 → C5 (no retraining)" rows apply the CAFA3 min10 MeanPoolMLP models above to the profuse-cafa5 test set and
score them like every profuse-cafa5 model ([Evaluation](#evaluation)). Two things differ from ordinary inference:

- **Label space.** The model predicts its own CAFA3 min10 terms, not the test set's.
  `inference.enforce_label_space_match=false` turns the guard into a warning. At scoring, the evaluator maps model
  terms that are alternative IDs in GO 2023-01-01 to their primary IDs and skips obsolete ones; test terms outside
  the model's label space get no score.
- **Embedding store.** The run's saved config names the CAFA3 store. `retarget_store.py` writes a copy of the config
  that points at the profuse-cafa5 store, next to a symlink of the checkpoint; the run itself is not changed.

```bash
RUN3=models/profuse-cafa3-l-min10/$A/meanpoolmlp_cafa3_min10_${a}_seed$S       # a CAFA3 min10 run of this section
EXP=meanpoolmlp_cafa3_min10_to_cafa5_${a}_seed$S
X=outputs/c3_to_c5/$A/$EXP                                                      # patched config and checkpoint link
python experiments/scripts/paper/retarget_store.py --model-dir $RUN3/checkpoints --store $MEAN --out $X
python -m profuse.inference inference.model_source=local inference.model_dir=$X \
  inference.model_filename=best_model.ckpt inference.source=dataset inference.split=test \
  inference.enforce_label_space_match=false inference.output_csv=$PWD/predictions/$EXP/predictions_$A.csv \
  +inference.dataset.source=$REL/profuse-cafa5 +inference.dataset.format=null +inference.dataset.dataset_name=null \
  +inference.dataset.download_if_missing=false +inference.dataset.go_obo_path=$OBO +inference.dataset.aspect=$A \
  +inference.dataset.transform_labels=true +inference.dataset.dataset_type=sequence
```

Then score `predictions/$EXP/predictions_$A.csv` with the profuse-cafa5 command of [Evaluation](#evaluation). The
other MeanPoolMLP rows of that comparison are the CAFA3 runs above (C3 → C3) and the
[MeanPoolMLP (ESM)](#meanpoolmlp-esm) runs (C5 → C5).

### StructGNN (One-hot, ESM) on PDBch

A DeepFRI-style GAT with three layers on the 10 Å C-alpha contact map (`edge_types: [eps_10.0]`), with one-hot
(`model=structgnn`) or ESM-1b (`model=structgnn_esm`) residue features. AdamW lr 1e-3 for all aspects, weight decay
0, BCE, batch 32, at most 100 epochs, patience 10, seeds 1-5. The whole PDBch workflow (ESM-1b memmap, the 30 runs,
Foldseek, scoring) is [pdbch.md](pdbch.md); `SEED=$S ASPECTS=$A bash
experiments/scripts/structgnn/run_structgnn_<onehot|esm>_pdbch.sh --skip-benchmark` runs the commands below
(`--dry-run` prints them).

```bash
PDBCH=data/benchmarks/pdbch
NC=""; [[ $A == BPO ]] && NC=dataset.num_classes=1943; [[ $A == CCO ]] && NC=dataset.num_classes=320
EXP=structgnn_onehot_pdbch_s${S}_$a
python -m profuse.train model=structgnn dataset=pdb dataset.source=$PDBCH dataset.aspect=$A $NC \
  seed=$S trainer.max_epochs=100 trainer.accelerator=auto dataset.batch_size=32 \
  exp_name=$EXP output_dir=predictions/pdbch/structgnn_onehot \
  dataset.label_map_path=models/pdbch/$A/$EXP/label_map_$A.json hydra.run.dir=models/pdbch/$A/$EXP
# ESM: residue memmap data/embeddings/pdb_esm1b/memmap (Embeddings), read in 8 dataloader workers
EXP=structgnn_esm_pdbch_s${S}_$a
python -m profuse.train model=structgnn_esm dataset=pdb dataset.source=$PDBCH dataset.aspect=$A $NC \
  seed=$S trainer.max_epochs=100 trainer.accelerator=auto dataset.batch_size=32 \
  +dataset.featurize_in_dataloader=true dataset.num_workers=8 \
  exp_name=$EXP output_dir=predictions/pdbch/structgnn_esm \
  dataset.label_map_path=models/pdbch/$A/$EXP/label_map_$A.json hydra.run.dir=models/pdbch/$A/$EXP
```

With the default `test=true`, training ends by writing the test predictions to `output_dir`. The loader builds each
chain's graph on first use and caches it, so run one job per aspect alone before starting concurrent runs.

### ProteinCNN on CAFA3 min50 (DeepGOCNN comparison)

Batch 128, at most 20 epochs, defaults otherwise; validation is a random 10% of each aspect's training proteins.
Seeds 0, 1, 2.

```bash
python -m profuse.train model=deepgoplus dataset=cafa3 dataset.source=$TV/profuse-cafa3-L-min50 \
  dataset.format=split_proteins dataset.dataset_name=profuse-cafa3-l-min50 dataset.download_if_missing=false \
  dataset.go_obo_path=$REL/profuse-cafa3-L-min50/go.obo dataset.aspect=$A dataset.num_classes=null \
  trainer.max_epochs=20 dataset.batch_size=128 test=false \
  exp_name=proteincnn_cafa3_min50_${a}_seed$S seed=$S
```

Predict and score as the CAFA3 runs ([Inference](#inference), [Evaluation](#evaluation)).

## Inference

One aspect of one trained run on the profuse-cafa5 test set. Every profuse-cafa5 release has the same test set, so
all models are predicted from `$REL/profuse-cafa5`:

```bash
EXP=proteincnn_esm_min10_${a}_seed$S           # a training run
RUN=models/profuse-cafa5-l-min10/$A/$EXP
python -m profuse.inference inference.model_source=local inference.model_dir=$RUN/checkpoints \
  inference.model_filename=best_model.ckpt inference.source=dataset inference.split=test \
  inference.enforce_label_space_match=false inference.output_csv=$PWD/predictions/$EXP/predictions_$A.csv \
  +inference.dataset.source=$REL/profuse-cafa5 +inference.dataset.format=null +inference.dataset.dataset_name=null \
  +inference.dataset.download_if_missing=false +inference.dataset.go_obo_path=$OBO +inference.dataset.aspect=$A \
  +inference.dataset.transform_labels=true +inference.dataset.dataset_type=sequence
```

- `inference.enforce_label_space_match=false`: the model predicts in its own label space, which is smaller than the
  test set's.
- Give `inference.output_csv` as an absolute path; a relative path is written under `inference.model_dir`.
- The output CSV (`protein_id,go_term_id,score`) gets a `<name>.go_terms_to_ids.json` sidecar with the model's label
  map; +LD reads it ([Homology combinations](#homology-combinations-ws-ld)).
- AttnPoolMLP trained with BCE (either recipe): add `inference.apply_hierarchy_constraint=false` (MCM off).
- CAFA3 models: `+inference.dataset.source=$REL/profuse-cafa3-L-min10` and `+inference.dataset.go_obo_path=$OBO3`.
- Without a GPU: `inference.device=auto inference.map_location=auto`.

## Evaluation

`profuse evaluate <ground truth> <predictions>` scores one prediction file. The settings below are those of every
reported score: roots excluded, orphans not allowed, threshold step 0.001, propagation `fill` and CAFA normalisation
(CLI defaults).

**profuse-cafa5** has two views: All and Low-hom. (`seq_30`, from the release's `test.csv`). The paper's NK and LK
results are on the official CAFA 5 targets ([official CAFA 5 scoring](#official-cafa-5-scoring-cafaeval)); the
`NK_*` and `LK` columns of `test.csv` mark the profuse-cafa5 test proteins of these kinds.

```bash
PRED=predictions/$EXP/predictions_$A.csv
profuse evaluate $REL/profuse-cafa5/test_annotations.tsv $PRED --go-obo $OBO --ia-file $REL/profuse-cafa5/IA.txt \
  --test-subset-manifest $REL/profuse-cafa5/test.csv --test-subset seq_30 \
  --th-step 0.001 --exclude-generic True --allow-orphans False --n-cpu 4 --save-dir results/$EXP/$A
```

Metrics are in `results/$EXP/$A/{All,subset_seq_30}/metrics_best.csv`, one row per metric
(`best_metric`) at that metric's best threshold: row `f` holds F_max in column `f`, row `f_w` the weighted F_max in
column `f_w`, rows `s` and `s_w` S_min and its weighted form. The threshold-free `aupr`, `aupr_w` and
`aupr_term_macro` (AUPR_t) are the same in every row. The tables report the mean and sample standard deviation of
each metric over the five seeds ([README.md](README.md) has a snippet that collects them).

**CAFA3** (views All and `seq_30`; the same test set for every CAFA3 configuration):

```bash
R3=$REL/profuse-cafa3-L-min10
profuse evaluate $R3/test_annotations.tsv $PRED --go-obo $R3/go.obo --ia-file $R3/IA.txt \
  --test-subset-manifest $R3/test.csv --test-subset seq_30 \
  --th-step 0.001 --exclude-generic True --allow-orphans False --n-cpu 4 --save-dir results/$EXP/$A
```

**AUPR_t term bins** (profuse-cafa5): the test set restricted to the min10 training terms, with term filters by
training frequency, IA and depth:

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

**PDBch**: GO 2019-11-01, IA from the propagated PDBch training annotations, every test chain counted (a chain
without predictions has zero recall). Views: All, `seq_30` (sequence identity < 30% to training, 1,717 chains) and
`struct_tm50` (best Foldseek TM-score to training < 0.5, 667 chains).

```bash
PDBCH=data/benchmarks/pdbch
GO19=data/raw/go/2019-11-01/go-basic.obo      # https://release.geneontology.org/2019-11-01/ontology/go-basic.obo
P=pdbch_scoring
python experiments/scripts/paper/build_pdbch_scoring.py inputs --pdbch $PDBCH --go-obo $GO19 --out $P
python experiments/scripts/paper/build_pdbch_scoring.py novelty --pdbch $PDBCH --out $P --foldseek foldseek   # CPU, ~5 min
```

- `inputs` writes the test and training ground truth from the unpropagated DeepFRI annotations (the evaluator
  propagates): `test_annotations.tsv` (3,416 chains), `train_annotations.tsv` (29,902 chains), `IA_pdbch_train.txt`,
  `test_manifest.csv` with `seq_30`, and `test_annotations_seq_30.tsv`.
- `novelty` searches the test structures against the training structures with the Foldseek baseline's settings and
  marks `struct_tm50`: best TM-score normalised by the test chain < 0.5, a chain without any hit counting as novel.
  It adds the column to `test_manifest.csv` and writes `test_annotations_struct_tm50.tsv`.

Per prediction file `$PRED` of [StructGNN](#structgnn-one-hot-esm-on-pdbch) or of [Foldseek](#alignment-baselines): All and `seq_30` in one run, `struct_tm50` as
a separate run on its subset ground truth.

```bash
profuse evaluate $P/test_annotations.tsv $PRED --go-obo $GO19 --ia-file $P/IA_pdbch_train.txt \
  --test-subset-manifest $P/test_manifest.csv --test-subset seq_30 \
  --th-step 0.001 --exclude-generic True --allow-orphans False --n-cpu 4 --save-dir results/pdbch/$EXP/$A
profuse evaluate $P/test_annotations_struct_tm50.tsv $PRED --go-obo $GO19 --ia-file $P/IA_pdbch_train.txt \
  --th-step 0.001 --exclude-generic True --allow-orphans False --n-cpu 4 \
  --save-dir results/pdbch/$EXP/$A/subset_struct_tm50
```

A separate run on a subset's ground truth gives the same numbers as the subset view of the full run. For BPO, where
one view takes 1.5-2 h on one core, score `seq_30` the same way on `$P/test_annotations_seq_30.tsv`.

The manifest with both subset columns is also in the repository, `experiments/data/pdbch_test_manifest.csv`: with
it the `novelty` step can be skipped, and `--test-subset seq_30 --test-subset struct_tm50` gives all three views in
one run ([pdbch.md](pdbch.md#scoring)).

## Alignment baselines

BLASTp, DIAMOND and MMseqs2 search the test proteins against the training proteins of the aspect in
`$REL/profuse-cafa5` and transfer the GO terms of the hits, each weighted by bit score × identity
(`bitscore_identity`, the config default). The paper's search settings differ from the config defaults, so they are
given explicitly:

```bash
BASE=diamond                                   # diamond | blast | mmseqs2
case $BASE in
  diamond) SET="baseline.k=300 baseline.e_value=0.001 baseline.sensitivity=sensitive" ;;
  blast)   SET="baseline.k=300 baseline.e_value=0.001" ;;
  mmseqs2) SET="baseline.k=300 baseline.e_value=0.001 baseline.sensitivity=sensitive" ;;   # -s 5.7
esac
W=baselines/$BASE/$A
python -m profuse.baseline mode=train_eval baseline=$BASE $SET dataset=profuse-cafa5 dataset.source=$REL/profuse-cafa5 \
  dataset.format=null dataset.dataset_name=profuse-cafa5 dataset.download_if_missing=false dataset.go_obo_path=$OBO \
  dataset.aspect=$A exp_name=${BASE}_profuse_cafa5_$A baseline.work_dir=$W output_dir=$W/test_pred
```

The output, `$W/test_pred/predictions_<A>_<baseline>.csv`, covers all GO terms; `$W` keeps the search database and
the training records (`train_records.pkl`). In the min10 comparisons the baselines are restricted to the label space
of the min10 models:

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

**Foldseek on PDBch**, with the transfer rule `tm_score` or `bitscore_identity`;
`bash experiments/scripts/foldseek/run_foldseek_pdbch.sh $SCHEME` runs it for every aspect ([pdbch.md](pdbch.md#foldseek-baseline)):

```bash
SCHEME=bitscore_identity; EXP=foldseek_${SCHEME}_pdbch_$a; RUN=models/pdbch/$A/$EXP
python -m profuse.baseline mode=train_eval baseline=foldseek dataset=pdb dataset.source=data/benchmarks/pdbch \
  dataset.aspect=$A exp_name=$EXP baseline.scoring_scheme=$SCHEME baseline.k=300 baseline.e_value=1e-3 \
  baseline.foldseek_sensitivity=9.5 baseline.structure_suffix=.pdb baseline.similarity_metric=pident \
  baseline.work_dir=$RUN dataset.label_map_path=$RUN/label_map_$A.json hydra.run.dir=$RUN \
  output_dir=predictions/pdbch/foldseek_$SCHEME
```

## Homology combinations (+WS, +LD)

Each seed's test predictions are combined with homology and scored separately. Both combinations are ensembles of
prediction files (`python -m profuse.ensemble`) and both use the DIAMOND baseline of [Alignment baselines](#alignment-baselines): its predictions are
the +WS member, and its `work_dir` (database and training records) is the +LD reference. See also
`docs/source/tutorials/homology_combinations.md`.

```bash
DMD=baselines/diamond/$A                                     # work_dir of the DIAMOND baseline
PRIOR=predictions/$EXP/predictions_$A.csv                     # model predictions (Inference)
LMAP=${PRIOR%.csv}.go_terms_to_ids.json                       # their label map (sidecar written by inference)
DATA="dataset=profuse-cafa5 dataset.source=$REL/profuse-cafa5 dataset.format=null dataset.dataset_name=profuse-cafa5 \
  dataset.download_if_missing=false dataset.go_obo_path=$OBO dataset.aspect=$A trainer.accelerator=cpu"
```

`profuse.ensemble` does not overwrite an existing output: if `predictions_<A>_<exp_name>.csv` exists, it writes
`..._1.csv`. Use a fresh `output_dir` per run.

**+WS** is the DeepGOPlus weighted sum, `alpha * DIAMOND + (1 - alpha) * model`, with alpha BPO 0.59 / CCO 0.46 /
MFO 0.55 (`ensemble_members/homology_ws.yaml`), in the label space of the model:

```bash
python -m profuse.ensemble ensemble_members=homology_ws ensemble_combiner=deepgoplus \
  ensemble_members.members.0.filepath=$DMD/test_pred/predictions_${A}_diamond.csv \
  ensemble_members.members.1.filepath=$PRIOR \
  +ensemble_combiner.label_space._target_=profuse.models.ensemble.base.GlobalFixedLabelSpace \
  +ensemble_combiner.label_space.label_map=$LMAP $DATA exp_name=ws_$EXP output_dir=combined/ws/$EXP
```

Without the fixed label space the combiner takes the union of both members' terms.

**+LD** is SPROF-GO's label diffusion with the model scores as prior: identity cutoff 0.1, lambda 1, in the model's
label space (`ensemble_members/homology_ld.yaml`). The `sprofgo` defaults are SPROF-GO's own search (k=25,
very-sensitive); the paper's +LD uses the DIAMOND baseline's search, set below. The diffusion is transductive over
the queries of a batch, and the paper diffuses all test proteins of an aspect in one batch: `dataset.batch_size`
sets the batch, and with the default of 16 the scores differ.

```bash
LD="ensemble_combiner=sprofgo ensemble_combiner.reference_dir=$DMD ensemble_combiner.label_map=$LMAP \
  ensemble_combiner.combiner.diffusion.aligner.k=300 ensemble_combiner.combiner.diffusion.aligner.sensitivity=sensitive \
  dataset.batch_size=10000"
python -m profuse.ensemble ensemble_members=homology_ld ensemble_members.members.0.filepath=$PRIOR $LD $DATA \
  exp_name=ld_$EXP output_dir=combined/ld/$EXP
```

**Zero-prior LD** (homology only) passes an empty prediction file as the member, in the label space of a model:

```bash
printf 'protein_id,go_term_id,score\n' > empty_prior.csv
LMAP=predictions/proteincnn_esm_min10_${a}_seed1/predictions_$A.go_terms_to_ids.json
python -m profuse.ensemble ensemble_members=homology_ld ensemble_members.members.0.filepath=empty_prior.csv \
  ensemble_combiner=sprofgo ensemble_combiner.reference_dir=$DMD ensemble_combiner.label_map=$LMAP \
  ensemble_combiner.combiner.diffusion.aligner.k=300 ensemble_combiner.combiner.diffusion.aligner.sensitivity=sensitive \
  dataset.batch_size=10000 $DATA exp_name=ld_zero_prior output_dir=combined/ld_zero_prior
```

**The same diffusion as a baseline.** `baseline=label_diffusion` with a prior file runs the diffusion over all test
proteins of the aspect and builds its reference in `baseline.work_dir` (for zero-prior LD pass `empty_prior.csv` and
`baseline.prior_label_map=$LMAP`):

```bash
python -m profuse.baseline mode=train_eval baseline=label_diffusion baseline.k=300 baseline.e_value=0.001 \
  baseline.sensitivity=sensitive baseline.include_val_in_reference=false baseline.identity_cutoff=0.1 \
  baseline.diffusion_lambda=1.0 baseline.prior_predictions=$PRIOR \
  dataset=profuse-cafa5 dataset.source=$REL/profuse-cafa5 dataset.format=null dataset.dataset_name=profuse-cafa5 \
  dataset.download_if_missing=false dataset.go_obo_path=$OBO dataset.aspect=$A \
  exp_name=ld_$EXP baseline.work_dir=combined/ld_reference/$A output_dir=combined/ld/$EXP
```

Without the `k`, `sensitivity` and `include_val_in_reference` overrides this is SPROF-GO's own configuration
(very-sensitive, k=25, training and validation proteins as reference), used for the comparison with the authors'
code ([attnpoolmlp.md](attnpoolmlp.md)).

## Seed ensembles and the CAFA 5 stacking

**Seed ensemble**: the mean score per (protein, term) over the five seed files, a missing pair counting as 0.

```bash
python experiments/scripts/paper/seed_ensemble.py --out predictions/${EXP%_seed*}_mean/predictions_$A.csv \
  predictions/${EXP%_seed*}_seed{1,2,3,4,5}/predictions_$A.csv
```

**Seed ensemble + LD**: the label-diffusion combiner diffuses the mean of its members, so the five seeds as members
(`ensemble_members/seed_ensemble.yaml`) give the 5-seed ensemble + LD in one run, with `$LD` and `$DATA` of
[Homology combinations](#homology-combinations-ws-ld). Diffusion is linear in the prior, so this equals diffusing each seed and averaging.

```bash
SEEDS=""; for i in 0 1 2 3 4; do
  SEEDS="$SEEDS ensemble_members.members.$i.filepath=predictions/${EXP%_seed*}_seed$((i+1))/predictions_$A.csv"; done
python -m profuse.ensemble ensemble_members=seed_ensemble $SEEDS $LD $DATA \
  exp_name=ld_e5_${EXP%_seed*} output_dir=combined/ld_e5/${EXP%_seed*}
```

**CAFA 5 comparison.** On the CAFA 5 NK/LK targets ([official CAFA 5 scoring](#official-cafa-5-scoring-cafaeval)),
ProteinCNN (ESM), MeanPoolMLP and AttnPoolMLP are combined with homology per seed (+WS, +LD; mean ± SD over the
seeds). ProteinCNN (ESM) is also combined as a 5-seed ensemble: `seed_ensemble.py` over its five seeds' target
predictions, then +WS or +LD with the ensemble file as the model. "LD without model prior" is the +LD command below
with `empty_prior.csv` as prior and `baseline.prior_label_map=$LMAP`.

On the targets, +LD and +WS read a model's per-aspect predictions and diffuse all targets of the aspect in one batch.
+LD reuses the reference in `baseline.work_dir` (the DIAMOND baseline's `work_dir` works too); the DIAMOND member of
+WS is the DIAMOND baseline on the targets, restricted to the min10 label space (`diamond_s10`, [official CAFA 5 scoring](#official-cafa-5-scoring-cafaeval)):

```bash
ENTRY=proteincnn_esm_min10_seed$S              # a model seed (or seed ensemble)
TARGETS=cafa5_nklk/queries_$A.fasta            # NK and LK targets with ground truth in the aspect
PRIOR_T=predictions/cafa5_nklk/$ENTRY/predictions_$A.csv   # its predictions of the targets
DIAMOND_T=predictions/cafa5_nklk/diamond_s10/predictions_${A}_diamond_s10.csv
python -m profuse.baseline mode=inference baseline=label_diffusion baseline.k=300 baseline.e_value=0.001 \
  baseline.sensitivity=sensitive baseline.identity_cutoff=0.1 baseline.diffusion_lambda=1.0 \
  baseline.prior_predictions=$PRIOR_T dataset.fasta_path=$TARGETS dataset.dataset_name=profuse-cafa5 \
  dataset.aspect=$A exp_name=ld_nklk baseline.work_dir=combined/ld_reference/$A output_dir=combined/ld_nklk/$ENTRY
python -m profuse.ensemble ensemble_members=homology_ws ensemble_combiner=deepgoplus \
  ensemble_members.members.0.filepath=$DIAMOND_T ensemble_members.members.1.filepath=$PRIOR_T \
  dataset=profuse-cafa5 dataset.source=$REL/profuse-cafa5 dataset.format=null dataset.dataset_name=profuse-cafa5 \
  dataset.download_if_missing=false dataset.go_obo_path=$OBO dataset.aspect=$A trainer.accelerator=cpu \
  inference.source=fasta inference.fasta_path=$TARGETS exp_name=ws_nklk output_dir=combined/ws_nklk/$ENTRY
```

## Official CAFA 5 scoring (cafaeval)

The models trained on profuse-cafa5 are also scored on the official CAFA 5 No-knowledge (NK) and Limited-knowledge
(LK) targets, with the evaluator the CAFA 5 evaluation data prescribes: the partial-knowledge fork
https://github.com/claradepaolis/CAFA-evaluator-PK at commit `e386b085e204ccfbd75a4f52c1a8b25987d8b465` (package
`cafaeval` 1.2.1), in its own environment:

```bash
python -m venv cafaeval-pk
cafaeval-pk/bin/pip install "git+https://github.com/claradepaolis/CAFA-evaluator-PK@e386b085e204ccfbd75a4f52c1a8b25987d8b465"
```

Evaluation files: `full_evaluation/` of Zenodo [10.5281/zenodo.20186533](https://doi.org/10.5281/zenodo.20186533)
(`go-basic.obo` 2023-01-01, `IA_t0.tsv`, `known_t0.tsv`, `toi_2025_03.tsv`,
`eval_terms_{no_knowledge,limited}_2025_03.tsv`).

**Target inputs.** The inference dataset of the targets, per-aspect query FASTAs and ESM-1b stores for the targets:

```bash
Z=cafa5_eval_zenodo/full_evaluation
NKLK=cafa5_nklk
python experiments/scripts/paper/build_cafa5_nklk_inputs.py $NKLK --zenodo $Z --profuse-cafa5 $REL/profuse-cafa5 \
  --cafa5 data/benchmarks/cafa5 --memmap $RES --mean-manifest $MEAN/manifest.json
```

- `$NKLK/dataset/`: the 4,015 targets (NK 1,717, LK 2,298) with their ground truth; sequences come from
  profuse-cafa5 where the target is in it, otherwise from the CAFA 5 FASTA files.
- `$NKLK/queries_<ASPECT>.fasta`: the targets with ground truth in the aspect (BPO 2,239, CCO 1,882, MFO 1,179), the
  queries of the alignment baselines and of +WS and +LD ([Seed ensembles](#seed-ensembles-and-the-cafa-5-stacking)).
- `$NKLK/store/residue-memmap` and `$NKLK/store/residuemean`: ESM-1b residues and protein means of the targets, in
  the formats of `$RES` and `$MEAN`. Rows of targets already in `$RES` are copied; the other 1,546 targets are
  embedded with ESM-1b (GPU, about 1.5 min; the stores take 9.4 GB). Point `--memmap` at a copy of `$RES` on a local
  disk. `--no-embeddings` writes only `dataset/` and the query FASTAs, enough for ProteinCNN (One-hot) and the
  alignment baselines.

**Predictions**, one aspect of one trained run:

```bash
EXP=proteincnn_esm_min10_${a}_seed$S           # a training run
ENTRY=${EXP/_${a}_/_}                          # its entry: the run name without the aspect
NKLK=$NKLK OBO=$OBO experiments/scripts/paper/predict_cafa5_nklk.sh residue models/profuse-cafa5-l-min10/$A/$EXP $A \
  predictions/cafa5_nklk/$ENTRY/predictions_$A.csv
```

A run's saved config names its training feature stores, which lack the targets outside profuse-cafa5. The script
therefore predicts from a copy of the run whose featuriser configs point at `$NKLK/store`, each model in its own
label space, keeping scores ≥ 0.001. Arguments after the output path are passed to `profuse.inference`.

| Runs | FAMILY | Extra arguments |
|---|---|---|
| ProteinCNN (One-hot) | `sequence` | |
| ProteinCNN (ESM); CrossAttnFusion | `residue` | |
| AttnPoolMLP | `residue` | `inference.apply_hierarchy_constraint=false` |
| MeanPoolMLP; LatentFusion | `protein` | |

**Alignment baselines on the targets**: the database of the aspect's [alignment baseline](#alignment-baselines) run, queried with the targets,
then restricted to the min10 label space (entries `<baseline>_s10`):

```bash
W=baselines/$BASE/$A                           # work_dir of the alignment baseline run; $BASE and $SET as there
python -m profuse.baseline mode=inference baseline=$BASE $SET dataset.fasta_path=$NKLK/queries_$A.fasta \
  dataset.dataset_name=profuse-cafa5 dataset.aspect=$A exp_name=${BASE}_profuse_cafa5_$A baseline.work_dir=$W \
  output_dir=predictions/cafa5_nklk/${BASE}_base
python - predictions/cafa5_nklk/${BASE}_base/predictions_${A}_$BASE.csv $LMAP10 \
    predictions/cafa5_nklk/${BASE}_s10/predictions_${A}_${BASE}_s10.csv <<'EOF'
import json, os, sys, pandas as pd
src, lmap, out = sys.argv[1:]
df = pd.read_csv(src)
os.makedirs(os.path.dirname(out), exist_ok=True)
df[df.go_term_id.isin(set(json.load(open(lmap))))].to_csv(out, index=False)
EOF
```

**Evaluator input.** One entry is one prediction set over the three aspects; `make_cafaeval_inputs.py` writes it in
the evaluator's format (tab-separated, no header, scores ≥ 0.001):

```bash
ENTRY=proteincnn_esm_min10_seed$S              # one entry: a model seed or an ensemble, all three aspects
P=predictions/cafa5_nklk/$ENTRY                # its predictions on the NK/LK targets, predictions_<ASPECT>.csv
mkdir -p cafa_inputs
python experiments/scripts/paper/make_cafaeval_inputs.py --out cafa_inputs/$ENTRY.tsv \
  --pred BPO=$P/predictions_BPO.csv --pred CCO=$P/predictions_CCO.csv --pred MFO=$P/predictions_MFO.csv
# alignment baseline from the unrestricted file: add --label-map BPO=<go_terms_to_ids.json> --label-map CCO=... --label-map MFO=...
```

**Scoring**, once per setting:

```bash
cafaeval $Z/go-basic.obo cafa_inputs $Z/eval_terms_no_knowledge_2025_03.tsv -ia $Z/IA_t0.tsv -toi $Z/toi_2025_03.tsv \
  -known $Z/known_t0.tsv -prop fill -th_step 0.001 -no_orphans -threads 4 -out_dir eval_official/no_knowledge
cafaeval $Z/go-basic.obo cafa_inputs $Z/eval_terms_limited_2025_03.tsv -ia $Z/IA_t0.tsv -toi $Z/toi_2025_03.tsv \
  -known $Z/known_t0.tsv -prop fill -th_step 0.001 -no_orphans -threads 4 -out_dir eval_official/limited
```

`cafaeval` is `cafaeval-pk/bin/cafaeval`. Its `evaluation_all.tsv` has one row per threshold: F_max,w is the
maximum of `f_w` and S_min,w the minimum of `s_w`. The comparison with the CAFA 5 entries uses the unweighted
micro-averaged F_max, the maximum of `f_micro`, as the CAFA 5 ranking does.

**AUPR_w with `profuse evaluate`.** The official evaluator reports no AUPR. The `cafa5-official-nklk` release holds
this ground truth in the profuse layout (without the root terms: 4,011 targets), with the official IA and terms of
interest, so `profuse evaluate` reproduces the official F_max and S_min and adds AUPR_w:

```bash
R=$REL/cafa5-official-nklk
profuse evaluate $R/test_annotations.tsv predictions/cafa5_nklk/$ENTRY/predictions_$A.csv \
  --go-obo $R/go-basic.obo --ia-file $R/IA.txt --propagate-mode fill --th-step 0.001 \
  --allow-orphans False --exclude-generic True --exclude-terms "$(paste -sd, $R/non_toi_terms.txt)" \
  --test-subset-manifest $R/test.csv --test-subset NK --test-subset LK --save-dir results/cafa5_nklk/$ENTRY/$A
```

The `subset_NK/` and `subset_LK/` result folders correspond to the official NK and LK evaluations.

## Reproducibility notes

- Runs with `seed=` set repeat on the same hardware and software; an unseeded run does not.
- ESM-1b embeddings computed again differ from a stored copy at the 1e-5 level, and predictions change by the same
  order.
- Residue-level training is I/O-bound: keep the residue memmap on a local disk and run the seeds of a model
  concurrently, so that they share the page cache ([attnpoolmlp.md](attnpoolmlp.md), Cost).
