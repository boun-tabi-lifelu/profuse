# Reproducing the profuse paper experiments

This guide gives the commands behind the paper's results: data and embeddings, training of every primary
configuration and recipe variant, inference, evaluation, alignment baselines, homology combinations, seed ensembles
and the official CAFA 5 scoring. Each setting comes from the run configs, run scripts and logs of the reported runs;
the source of each is named next to the command. Where a producing command was not recorded, the guide says so
(see [Not reproducible or not found](#not-reproducible-or-not-found)).

All commands run from the repository root on branch `paper/reproduction`. The Hydra entry points are Python modules
(`python -m profuse.train`, `profuse.inference`, `profuse.baseline`, `profuse.ensemble`); `profuse evaluate` is the
click CLI (`python -m profuse.cli evaluate` is the same command).

Contents:

1. [Environment and code version](#1-environment-and-code-version)
2. [Data and embeddings](#2-data-and-embeddings)
3. [Training](#3-training)
4. [Inference](#4-inference)
5. [Evaluation](#5-evaluation)
6. [Alignment baselines](#6-alignment-baselines)
7. [Homology combinations (+WS, +LD)](#7-homology-combinations-ws-ld)
8. [Seed ensembles and the CAFA 5 stacking](#8-seed-ensembles-and-the-cafa-5-stacking)
9. [Official CAFA 5 scoring (cafaeval)](#9-official-cafa-5-scoring-cafaeval)
10. [What was validated on this branch](#10-what-was-validated-on-this-branch)
11. [Not reproducible or not found](#not-reproducible-or-not-found)

## 1. Environment and code version

**Environment.** The runs used one conda environment built from `env.yml` with profuse installed in editable mode
(`pip install -e .`): Python 3.10.13, PyTorch 2.7.1+cu126. Install this branch the same way so that `profuse` and
`python -m profuse.*` import it. External tools: DIAMOND 2.1.11 and Foldseek (version string `10.941cd33`) in the same
environment, MMseqs2 (commit `76da68ad7577378410c075049e18666fcc94f8d1`), BLAST+ 2.17.0. The official CAFA 5 scoring
uses a separate environment with the CAFA-evaluator-PK fork ([Section 9](#9-official-cafa-5-scoring-cafaeval)).

```bash
export WANDB_MODE=disabled HYDRA_FULL_ERROR=1   # the runs logged offline or with W&B disabled
```

**Code version.** Every reported score was computed with the evaluator at commit `fd86240` (`profuse evaluate`; checkouts
`profuse-eval-fd86240` and `profuse-main`). Training and prediction ran from the code below. This branch starts from
`e12aec1` (`fd86240` plus the label-diffusion refactor of #245) and adds the configs and helpers of this directory, so
the commands use the current config names.

| Runs | Code that trained / predicted them | Name at run time |
|---|---|---|
| ProteinCNN (One-hot, ESM) on profuse-cafa5, seeds 1-5 | branch `feat/sprof-go-esm1b` (worktree `profuse-sprof-go`; merged as `689fec3`, #235) | `deepgoplus`, `deepgoplus_w_esm1b` |
| AttnPoolMLP, SPROF-GO recipe (BCE and MCLoss) | branch `feat/sprof-go-esm1b` | `sprof_go_esm1b` (renamed `attn_pool_mlp_esm1b` in `bfad5d0`, #238) |
| CrossAttnFusion, PFresGO recipe (anc2vec, SBERT, Index) | branch `feat/pfresgo` (worktree `profuse-pfresgo`, before the rename in `b250544`; merged as `22521b5`, #236) | `pfresgo_esm1b_{anc2vec,sbert,index}` |
| LatentFusion (anc2vec, SBERT, Index) | `main` at `89d0b5d` (worktree `profuse-lf-clean`), from the published run configs | `protein_go_fusion_*` run configs |
| MeanPoolMLP (CAFA 5 and CAFA3, clean residue-mean stores); AttnPoolMLP and CrossAttnFusion with the shared recipe | `main` checkout at `fd86240` | `esm_precomputed_preset`, `attn_pool_mlp_esm1b`, `cross_attn_fusion_esm1b_anc2vec` |
| StructGNN (One-hot, ESM) on PDBch; Foldseek | `main` at `fd86240` plus an uncommitted change (10 A contact-map edges, labels taken from the record; `outputs/deepfri_pdbch_seeds/code_state.txt`) | `deepfri`, `deepfri_esm` |
| ProteinCNN on CAFA3 min50 (DeepGOCNN comparison), seeds 0-2 | the main checkout on 2026-09-26/27, then at `c1d2601` (branch `feature/loss`; uncommitted changes not recorded) | `deepgoplus` |
| +WS, +LD, zero-prior LD | branch `feat/sprofgo-combiner` (`89d4dea`; `LabelDiffusionCombiner`), ported onto #245 as `feat/sprofgo-combiner-aligner` (`6681cf3`, merged into this branch) | `run_combiners.py` combiners `deepgoplus`, `sprofgo_ours`, `sprofgo_ours_noprior` |
| CAFA 5 NK/LK predictions | branch `scoring/cafa5-nklk` (`903706e`) | |

What differs on this branch from the code of those runs, as far as it touches the commands here:

- `1c023ca` (#237) masks padding in ReducePooling and in the live ESM/InterPLM/InterProt encoders. The SPROF-GO-recipe,
  PFresGO-recipe and ProteinCNN (ESM) runs predate it; they read precomputed residue embeddings.
- `e12aec1` (#245) runs label diffusion through an aligner object. The paper's +LD ran with the `LabelDiffusionCombiner`
  of `feat/sprofgo-combiner`; this branch merges its port onto #245 (`feat/sprofgo-combiner-aligner`), which adds the
  combiner as `ensemble_combiner=sprofgo` and reproduces the stored scores
  ([Section 10](#10-what-was-validated-on-this-branch)).
- The StructGNN configs and the `StructureDataset` label fix are added here ([Section 3.9](#39-structgnn-one-hot-esm-on-pdbch)).

## 2. Data and embeddings

**Benchmarks.** profuse-cafa5 is built from UniProt-GOA with `profuse download-dataset`, `profuse create-dataset` and
`profuse create-split` (supplementary Section S2 and its dataset listing; [README.md](../../README.md), sections 2-2.4).
The released archives (`profuse-cafa5`, `profuse-cafa5-L-min10`, `-L-min50`, the `_random_tv` / `_seqsim_s30_tv`
repartitions, the six profuse-cafa3 archives and `cafa5-official-nklk`) come with a README and `SHA256SUMS`; the final
profuse-cafa5 archives are built from the earlier unrestricted releases by `scripts/build_13code_releases.py` (branch
`experiments/paper-writeups-and-release-builders`). Directories used below:

| Path | Content | Used for |
|---|---|---|
| `data/benchmarks/profuse-cafa5-l-min10` | earlier profuse-cafa5 min10 release (`dataset.h5`) | training (all CAFA 5 models) |
| `data/benchmarks/profuse-cafa5` | earlier profuse-cafa5, all terms (606 test proteins) | alignment baselines, +LD reference, inference dataset |
| `data/releases_final/staging/profuse-cafa5` | final release: test GT (582 proteins), `IA.txt`, `test.csv` | scoring |
| `data/benchmarks/profuse-cafa3-l-min{10,50}`, `..._{random,seqsim_s30}_tv` | CAFA3 releases | CAFA3 training |
| `data/releases_unrestricted/staging/profuse-cafa3-L-min10` | CAFA3 unrestricted test GT, `test.csv` | CAFA3 scoring |
| `data/benchmarks_dep/PDBch` | PDBch (DeepFRI release) without `go-basic.obo`, so labels are not propagated at load time | StructGNN, Foldseek |

The final profuse-cafa5 releases change only the validation and test sets; training files, `IA.txt` and the GO files
are those of the earlier releases the models were trained on. The CAFA 5 GO release is
`data/benchmarks/cafa5/go-basic.obo` (2023-01-01); its `IA.txt` equals the final release's `IA.txt`.

**ESM-1b residue embeddings (profuse-cafa5).** Residue shards, a memmap built from them, and the memmap trimmed to each
sequence's length (the store every residue model read):

```bash
# 1) residue shards -> data/embeddings/profuse-cafa5-esm1b-residue-all (manifest.json, shard_*.pt)
python -m profuse.embed_protein --config-name embed_residue dataset=profuse-cafa5 encoder=esm1b pooling=none \
  +embed_residue=profuse_cafa5_esm1b
# 2) shards -> memmap data/embedding_store/profuse-cafa5-esm1b-residue-all-memmap (embeddings.npy + embeddings_index.json)
python -c "from profuse.features.residue_store import ResidueMemmapStore as S; \
  S.build_from_shards(manifest_path='data/embeddings/profuse-cafa5-esm1b-residue-all/manifest.json', \
  out_dir='data/embedding_store/profuse-cafa5-esm1b-residue-all-memmap', base_name='embeddings')"
# 3) trim each protein to its sequence length
python scripts/trim_residue_memmap.py --src-dir data/embedding_store/profuse-cafa5-esm1b-residue-all-memmap \
  --fasta data/benchmarks/profuse-cafa5/train_sequences.fasta --fasta data/benchmarks/profuse-cafa5/val_sequences.fasta \
  --fasta data/benchmarks/profuse-cafa5/test_sequences.fasta --missing stored \
  --out-dir data/embedding_store/profuse-cafa5-esm1b-residue-all-trimmed-memmap
```

Steps 1-3 are reconstructed: the stores exist (the trimmed memmap is dated 2026-04-29), but the invocations were not
recorded. Applying step 3's rule to the stored indexes (FASTA lengths of the three files, stored length for ids not in
them) gives the paper's trimmed index: the same 142,888 proteins in the same order with the same lengths, except 13 of the 15 `<id>_1` entries (copies of proteins that are in two splits, renamed by the loader): the
paper's store trimmed them to the sequence length, this command keeps their stored length (1,022), because the
FASTA files above have no `<id>_1` records.

**Protein-level ESM-1b (residue means).** MeanPoolMLP and LatentFusion read per-protein means over the trimmed
residue memmap. The reported models did not read the pooled output of `profuse.embed_protein` (`pooling=mean`), which
averaged over padded batches before `1c023ca`.

```bash
# profuse-cafa5: means over the trimmed memmap; ids, order and manifest of data/embeddings/profuse-cafa5-esm1b-all;
# 69 proteins missing from the memmap are embedded with live ESM-1b (GPU)
python experiments/paper/build_residuemean_store.py data/embeddings/profuse-cafa5-esm1b-all-residuemean
# CAFA3: live ESM-1b for every protein of data/embeddings/cafa3-esm1b-all (no CAFA3 residue store), GPU
python experiments/paper/build_cafa3_residuemean_store.py data/embeddings/cafa3-esm1b-all-residuemean
```

Both need the earlier protein-level store (`data/embeddings/profuse-cafa5-esm1b-all`, `cafa3-esm1b-all`) for the
protein ids and their order, as in the paper's builds.

**GO-term embeddings.** anc2vec: `data/embeddings/profuse-cafa5-anc2vec-go` (256-d, 43,248 terms of the CAFA 5
`go-basic.obo`; `scripts/build_anc2vec_embeddings.py`). SBERT: `data/embeddings/profuse-cafa5-sbert-go` (768-d,
`pritamdeka/S-BioBert-snli-multinli-stsb`, 43,248 terms; `scripts/build_sbert_embeddings.py --go-obo
data/benchmarks/cafa5/go-basic.obo --output-dir data/embeddings/profuse-cafa5-sbert-go`). The invocations that built
the two stores were not recorded; their manifests give the model and OBO.

**PDBch ESM-1b residues.** From `experiments/structgnn_pdbch/README.md` (branch
`experiments/deepfri-pdbch-structural-novelty`); shards from `experiments/scripts/embed_pdb_esm.sh`:

```bash
E=data/embeddings/pdb_esm1b
python -c "from profuse.features.residue_store import ResidueMemmapStore as S; \
  S.build_from_shards(manifest_path='$E/manifest.json', out_dir='$E/memmap', base_name='embeddings')"
python -c "import json; from profuse.data.io.pdbch import normalize_pdbch_uid as u; p='$E/memmap/embeddings_index.json'; \
  m=json.load(open(p)); m['index']={u(k.rsplit('_',1)[0]): v for k, v in m['index'].items()}; json.dump(m, open(p, 'w'))"
```

**Inference dataset.** The loader renames a protein that is in both validation and test to `<id>_1`. Predictions are
made on a test-only copy of `data/benchmarks/profuse-cafa5` with the original IDs:

```bash
python experiments/paper/make_infer_dataset.py data/benchmarks/profuse-cafa5 data/infer/profuse-cafa5-test
```

(the paper's copy is `outputs/cafa3_cafa5_drift/infer_dataset/profuse-cafa5-test`; this script rebuilds it byte for byte).

## 3. Training

Shared variables (one aspect and one seed per run; the paper trains BPO, CCO and MFO with seeds 1-5 unless noted):

```bash
A=BPO; a=bpo                                   # aspect: BPO | CCO | MFO, and in lower case
S=1                                            # seed
B=data/benchmarks
OBO=$B/cafa5/go-basic.obo
RES=data/embedding_store/profuse-cafa5-esm1b-residue-all-trimmed-memmap   # ESM-1b residue memmap
MEAN=data/embeddings/profuse-cafa5-esm1b-all-residuemean                  # ESM-1b residue means
MIN10="dataset=profuse-cafa5 dataset.source=$B/profuse-cafa5-l-min10 dataset.format=null \
  dataset.download_if_missing=false dataset.go_obo_path=$OBO dataset.aspect=$A test=false"
HID='[1024,512]'; DROP=0.2                     # MLP head for BPO; CCO and MFO: HID='[512,512]'; DROP=0.1
L=1                                            # CrossAttnFusion decoder layers: 1 for BPO, 2 for CCO and MFO
```

Runs write to `models/<dataset_name>/<ASPECT>/<exp_name>/` (checkpoint `checkpoints/best_model.ckpt`, label map
`go_terms_to_ids.json`). Defaults not overridden below (`profuse/conf/train.yaml`): AdamW, lr 1e-3, weight decay 0,
BCE, no LR scheduler, at most 10 epochs, early stopping on the validation loss with patience 10, best-`val_loss`
checkpoint. The `$RES` and `$MEAN` paths can point to a local copy of the stores (the runs read an NVMe copy of `$RES`).

### 3.1 ProteinCNN (One-hot and ESM)

Source: `outputs/proteincnn_seeds/job.sh`; run overrides of `models/profuse-cafa5-l-min10/<A>/proteincnn_*_seed<N>`.
Batch 16, at most 10 epochs, linear head over the 8,192-d CNN features (512 filters per kernel size, kernels up to 129).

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

Early stopping: runs started after 2026-10-26 13:30 added `callbacks.early_stopping.patience=3` (on min10: ProteinCNN
(ESM) BPO seeds 1-5 and CCO seeds 2-5); the others used the default 10. In the 25 runs that finished with patience 10,
the validation loss was lowest at epoch 3-5 and rose every epoch after, so patience 3 would have kept the same
checkpoint (`job.sh`).

### 3.2 MeanPoolMLP (ESM)

Source: overrides of `models/profuse-cafa5-l-min10/<A>/esm1b_mlp_common_mlp_{large,deep}_ref_d5o5_min10[_seed<N>]_<a>_clean`;
`outputs/esm_mlp_clean/run_clean.py`. Head `$HID`/`$DROP` per aspect, batch 128, at most 50 epochs.

```bash
python -m profuse.train model=esm_precomputed_preset $MIN10 dataset.dataset_name=null \
  dataset.batch_size=128 dataset.num_workers=4 model.aspect=$A \
  model.featuriser.precomputed_cfg.manifest_path=$MEAN/manifest.json \
  model.featuriser.precomputed_cfg.cache_dir=$MEAN model.featuriser.precomputed_cfg.local_dir=$MEAN \
  model.head.hidden_dims=$HID model.head.dropout=$DROP trainer.max_epochs=50 trainer.accelerator=auto \
  seed=$S exp_name=meanpoolmlp_min10_${a}_seed$S hydra.run.dir=models/profuse-cafa5-l-min10/$A/meanpoolmlp_min10_${a}_seed$S
```

The paper's five MeanPoolMLP runs are seeds 1-4 and one run without `seed=` (`seed: null`, reported as seed 0).

### 3.3 AttnPoolMLP, shared recipe (ESM1b-MLP head and optimiser)

Source: `outputs/pool_recipe_2x2/run.py` (cell `attn_mlprecipe`); overrides of `poolx_attn_mlprecipe_<a>_seed<N>`.
BCE, AdamW lr 1e-3, weight decay 0, batch 128, at most 50 epochs, patience 10; head `$HID`/`$DROP` per aspect.

```bash
python -m profuse.train model=attn_pool_mlp_esm1b objective=bce $MIN10 dataset.dataset_name=profuse-cafa5-l-min10 \
  dataset.num_workers=4 +dataset.featurize_in_dataloader=true dataset.shuffle_train=true \
  model.featuriser.cfg.precomputed_cfg.cache_dir=$RES model.heads.hidden_dims=$HID model.heads.dropout=$DROP \
  optimizer.optimizer._target_=torch.optim.AdamW optimizer.optimizer.lr=1e-3 optimizer.optimizer.weight_decay=0.0 \
  dataset.batch_size=128 trainer.max_epochs=50 callbacks.early_stopping.patience=10 \
  seed=$S exp_name=attnpoolmlp_shared_${a}_seed$S
```

The hierarchy max constraint (MCM, `hierarchy_constraint/max.yaml`) stays in the model, so the validation loss is
computed with it; the reported predictions are made without it (`inference.apply_hierarchy_constraint=false`).

### 3.4 AttnPoolMLP, SPROF-GO recipe (BCE and MCLoss)

Source: `outputs/sprof_go_esm1b/bce/train_one.sh` (BCE) and `outputs/sprof_go_esm1b/v2_random/train_one.sh` (MCLoss).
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

BCE models are predicted with MCM off and with MCM on (`inference.apply_hierarchy_constraint=false|true`); MCLoss
models with MCM on (the default).

### 3.5 CrossAttnFusion, shared recipe (anc2vec)

Source: `outputs/pool_recipe_2x2/run.py` (cell `ca_mlprecipe`); overrides of `poolx_ca_mlprecipe_<a>_seed<N>`.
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

### 3.6 CrossAttnFusion, PFresGO-derived recipe (anc2vec, SBERT, Index)

Source: `outputs/pfresgo_esm1b/train_one.sh` and the overrides of `pfresgo_esm1b[_sbert|_index]_<a>_seed<N>`
(`model=pfresgo_esm1b_*` at run time; the same configs are `cross_attn_fusion_esm1b_*` here). Adam lr 1e-4, betas
(0.95, 0.95), weight decay 0, batch 16, at most 20 epochs, patience 5, bf16 mixed precision. The batch 32 / 100 epochs
in the config header are not the reported runs.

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

### 3.7 LatentFusion (anc2vec, SBERT, Index)

Configs added on this branch: `model=latent_fusion_esm1b_{anc2vec,sbert,index}` (with
`fusion/latent_fusion_esm1b.yaml` and `prediction_head/classwise_refine.yaml`). They reproduce the architecture of the
reported runs: protein (1280-d residue mean) and GO-term embeddings, each through LayerNorm and an MLP with hidden layer
[1024] into a 512-d latent space; cosine score with a learnable logit scale (initial 3.0) and a per-term bias; fusion
dropout 0.1; classwise refine head C -> [512] -> C with dropout 0.1. The committed `protein_go_fusion_*` configs
(hidden [512], latent 256, dot product) are not the reported architecture. "Index" is a learnt 256-d embedding per
term (`SimpleGOEncoder`; "precomputed" in the run names).

Source: the published run configs `experiments/s13_new_methods/latentfusion/configs/go_protein_go_fusion_*_bce_<a>.yaml`
and `latentfusion/run_clean.py` (branch `experiments/s13-new-methods`). BCE, AdamW lr 1e-3, weight decay 0, batch 128,
at most 50 epochs, patience 10, gradient-norm clipping at 0.1.

```bash
G=anc2vec                                      # anc2vec | sbert | index
python -m profuse.train model=latent_fusion_esm1b_$G objective=bce $MIN10 dataset.dataset_name=profuse-cafa5-l-min10 \
  dataset.batch_size=128 dataset.num_workers=4 trainer.max_epochs=50 trainer.accelerator=auto \
  +trainer.gradient_clip_val=0.1 +trainer.gradient_clip_algorithm=norm \
  seed=$S exp_name=latentfusion_${G}_${a}_seed$S
```

Composed with `--cfg job`, the `model` section equals that of the run configs except the protein store path, which
`run_clean.py` overrode to `$MEAN` as the config does. The runs' dataset section also carried `loader_profile:
standard` with pinned, persistent workers and `support_threshold: 10`; these change neither the label space (11,070 /
1,482 / 2,482 terms for BPO / CCO / MFO in both) nor the model.

### 3.8 MeanPoolMLP on CAFA3 (min10, min50 and the repartitions)

Source: overrides of the `*_clean` runs listed in `outputs/esm_mlp_clean/index_clean.csv`. CAFA3 residue-mean store:

```bash
MEAN3=data/embeddings/cafa3-esm1b-all-residuemean
STORE3="model.featuriser.precomputed_cfg.manifest_path=$MEAN3/manifest.json \
  model.featuriser.precomputed_cfg.cache_dir=$MEAN3 model.featuriser.precomputed_cfg.local_dir=$MEAN3"
# CAFA3 min10, original split (no validation split: the datamodule holds out a random 10%, random_state 42)
python -m profuse.train model=esm_precomputed_preset dataset=cafa3 dataset.source=$B/profuse-cafa3-l-min10 \
  dataset.format=null dataset.dataset_name=null dataset.download_if_missing=false dataset.go_obo_path=$B/cafa3/go.obo \
  dataset.aspect=$A dataset.batch_size=128 dataset.num_workers=4 model.aspect=$A $STORE3 \
  model.head.hidden_dims=[512,512] model.head.dropout=0.1 trainer.max_epochs=50 trainer.accelerator=auto test=false \
  seed=$S exp_name=meanpoolmlp_cafa3_min10_${a}_seed$S \
  hydra.run.dir=models/profuse-cafa3-l-min10/$A/meanpoolmlp_cafa3_min10_${a}_seed$S
# repartitions: SPLIT = profuse-cafa3-l-min10_random_tv | profuse-cafa3-l-min10_seqsim_s30_tv (head [512,512])
#               or profuse-cafa3-l-min50_random_tv | profuse-cafa3-l-min50_seqsim_s30_tv (head [512])
SPLIT=profuse-cafa3-l-min10_random_tv; HID3='[512,512]'
python -m profuse.train model=esm_precomputed_preset dataset=cafa3 dataset.source=$B/$SPLIT dataset.format=null \
  dataset.dataset_name=$SPLIT dataset.download_if_missing=false dataset.go_obo_path=$B/$SPLIT/go.obo \
  dataset.aspect=$A model.aspect=$A $STORE3 model.head.hidden_dims=$HID3 model.head.dropout=0.1 \
  trainer.max_epochs=50 test=false seed=$S exp_name=meanpoolmlp_${SPLIT}_${a}_seed$S
```

The repartition runs keep the dataset default batch size (16). Each CAFA3 configuration has five runs: seeds 1-4 and
one without `seed=` (seed 0). The paper has no MeanPoolMLP run on the original CAFA3 min50 split.

### 3.9 StructGNN (One-hot, ESM) on PDBch

Configs added on this branch: `model=structgnn` and `model=structgnn_esm`, i.e. `deepfri` / `deepfri_esm` with the
10 A C-alpha contact map (`edge_types: [eps_10.0]`) that the reported runs used (the committed `deepfri*.yaml` use
k-NN edges). This branch also takes labels from the record instead of a cached graph (`StructureDataset`, cherry-picked
from `96be272`): without it, graphs cached for one aspect keep that aspect's labels when reused for another.

Source: overrides of `models/pdbch/<A>/deepfri_{struct,esm1b}_eps10_pdbch_<a>_s<N>` and
`outputs/deepfri_pdbch_seeds/train_job.sh`. GAT with three layers, AdamW lr 1e-3, BCE, batch 32, at most 100 epochs,
patience 10; PDBch labels are not propagated (no `go-basic.obo` next to the data).

```bash
PDBCH=data/benchmarks_dep/PDBch
NC=""; [[ $A == BPO ]] && NC=dataset.num_classes=1943; [[ $A == CCO ]] && NC=dataset.num_classes=320
EXP=structgnn_onehot_pdbch_${a}_s$S
python -m profuse.train model=structgnn dataset=pdb dataset.source=$PDBCH dataset.aspect=$A $NC \
  seed=$S trainer.max_epochs=100 trainer.accelerator=auto dataset.batch_size=32 \
  exp_name=$EXP output_dir=predictions/pdbch/structgnn_onehot \
  dataset.label_map_path=models/pdbch/$A/$EXP/label_map_$A.json hydra.run.dir=models/pdbch/$A/$EXP
# ESM: residue memmap data/embeddings/pdb_esm1b/memmap (Section 2), read in 8 dataloader workers
EXP=structgnn_esm_pdbch_${a}_s$S
python -m profuse.train model=structgnn_esm dataset=pdb dataset.source=$PDBCH dataset.aspect=$A $NC \
  seed=$S trainer.max_epochs=100 trainer.accelerator=auto dataset.batch_size=32 \
  +dataset.featurize_in_dataloader=true dataset.num_workers=8 \
  exp_name=$EXP output_dir=predictions/pdbch/structgnn_esm \
  dataset.label_map_path=models/pdbch/$A/$EXP/label_map_$A.json hydra.run.dir=models/pdbch/$A/$EXP
```

With the default `test=true`, training ends by writing the test predictions to `output_dir`. The runs built the
contact graphs for each aspect before training (`outputs/deepfri_pdbch_seeds/prebuild_graphs.py`).

### 3.10 ProteinCNN on CAFA3 min50 (DeepGOCNN comparison)

Source: `experiments/deepgocnn_comparison/run_proteincnn.sh` (main checkout, untracked) and the overrides of
`models/profuse-cafa3-l-min50/<A>/proteincnn_rerun_min50_<a>_seed<N>`. Batch 128, at most 20 epochs, defaults
otherwise; validation is a random 10% of each aspect's training proteins (the loader's split, seed 42). Seeds 0, 1, 2.

```bash
python -m profuse.train model=deepgoplus dataset=cafa3 dataset.source=$B/profuse-cafa3-l-min50 \
  dataset.format=split_proteins dataset.dataset_name=profuse-cafa3-l-min50 dataset.download_if_missing=false \
  dataset.go_obo_path=go.obo dataset.aspect=$A dataset.num_classes=null trainer.max_epochs=20 dataset.batch_size=128 \
  exp_name=proteincnn_cafa3_min50_${a}_seed$S output_dir=predictions/proteincnn_cafa3_min50_${a}_seed$S seed=$S
```

(`go.obo` resolves inside `dataset.source`.) Predictions for all 3,328 CAFA3 test proteins: [Section 4](#4-inference).

## 4. Inference

Source: `outputs/proteincnn_seeds/job.sh`, `outputs/pool_recipe_2x2/run.py`. One aspect of one trained run on the full
profuse-cafa5 test set (`data/infer/profuse-cafa5-test`, Section 2):

```bash
EXP=proteincnn_esm_min10_${a}_seed$S           # a run directory of Section 3
RUN=models/profuse-cafa5-l-min10/$A/$EXP
TEST=data/infer/profuse-cafa5-test
python -m profuse.inference inference.model_source=local inference.model_dir=$RUN/checkpoints \
  inference.model_filename=best_model.ckpt inference.source=dataset inference.split=test \
  inference.enforce_label_space_match=false inference.output_csv=predictions/$EXP/predictions_$A.csv \
  +inference.dataset.source=$TEST +inference.dataset.format=null +inference.dataset.dataset_name=null \
  +inference.dataset.download_if_missing=false +inference.dataset.go_obo_path=$OBO +inference.dataset.aspect=$A \
  +inference.dataset.transform_labels=true +inference.dataset.dataset_type=sequence
```

- AttnPoolMLP, shared recipe and SPROF-GO BCE without MCM: add `inference.apply_hierarchy_constraint=false`.
- The output CSV (`protein_id,go_term_id,score`) gets a `<name>.go_terms_to_ids.json` sidecar with the model's label
  map; +LD reads it.
- MeanPoolMLP predicted from `+inference.dataset.source=$B/profuse-cafa5` (same test proteins and IDs); LatentFusion
  and the PFresGO-recipe CrossAttnFusion predicted the min10 test split, and the 15 proteins that are also in the
  validation split were predicted afterwards and added (`patch_predictions.py`). Predicting on `$TEST` gives all
  proteins at once.
- CAFA3 MeanPoolMLP: `+inference.dataset.source=data/releases_unrestricted/staging/<release>` (e.g.
  `profuse-cafa3-L-min10_random_tv`) and `+inference.dataset.go_obo_path=$B/cafa3/go.obo`.
- ProteinCNN on CAFA3 min50 (all 3,328 test proteins; `inference.source=fasta` fails on this code, see
  [Not reproducible or not found](#not-reproducible-or-not-found)):

```bash
RUN=models/profuse-cafa3-l-min50/$A/proteincnn_cafa3_min50_${a}_seed$S
python experiments/paper/predict_fasta.py --run-dir $RUN --model-filename checkpoints/best_model.ckpt \
  --label-map $RUN/go_terms_to_ids.json --fasta $B/profuse-cafa3-l-min50/test_sequences.fasta \
  --out-csv predictions/proteincnn_cafa3_min50_${a}_seed$S/full/predictions_$A.csv
```

## 5. Evaluation

Source: line 1 of `outputs/paper_final/scores_final/**/eval.log` and `outputs/paper_final/score_all.py`. Roots
excluded, orphans not allowed, threshold step 0.001, propagation `fill` and CAFA normalisation (CLI defaults).

**Subset manifests.** From the release's `test.csv` (`outputs/paper_final/prep_scoring.py`; byte-identical to the
paper's `cafa5_final_manifest.csv`):

```bash
FIN=data/releases_final/staging
UNR=data/releases_unrestricted/staging
mkdir -p data/scoring
python - <<'EOF'
import pandas as pd
FIN, UNR = "data/releases_final/staging", "data/releases_unrestricted/staging"
m = pd.read_csv(f"{FIN}/profuse-cafa5/test.csv")
m["NK"] = m[["NK_easy", "NK_hard", "NK_intermediate", "NK_remote"]].astype(bool).any(axis=1)
m["LK"] = m["LK"].astype(bool)
m[["uid", "seq_30", "NK", "LK"]].to_csv("data/scoring/cafa5_final_manifest.csv", index=False)
c3 = pd.read_csv(f"{UNR}/profuse-cafa3-L-min10/test.csv")
c3[["uid", "seq_30"]].to_csv("data/scoring/cafa3_manifest.csv", index=False)
EOF
```

**profuse-cafa5** (final test set; views All, Low-hom. = `seq_30`, NK, LK), per aspect prediction file `$PRED`:

```bash
PRED=predictions/$EXP/predictions_$A.csv
profuse evaluate $FIN/profuse-cafa5/test_annotations.tsv $PRED --go-obo $OBO --ia-file $FIN/profuse-cafa5/IA.txt \
  --test-subset-manifest data/scoring/cafa5_final_manifest.csv --test-subset seq_30 --test-subset NK --test-subset LK \
  --th-step 0.001 --exclude-generic True --allow-orphans False --n-cpu 4 --save-dir results/$EXP/$A
```

Metrics are in `results/$EXP/$A/{All,subset_seq_30,subset_NK,subset_LK}/metrics_best.csv`.

**CAFA3** (unrestricted test set of all CAFA3 configurations; views All and `seq_30`):

```bash
profuse evaluate $UNR/profuse-cafa3-L-min10/test_annotations.tsv $PRED --go-obo $B/cafa3/go.obo \
  --ia-file $B/cafa3/IA_computed.txt --test-subset-manifest data/scoring/cafa3_manifest.csv --test-subset seq_30 \
  --th-step 0.001 --exclude-generic True --allow-orphans False --n-cpu 4 --save-dir results/$EXP/$A
```

**AUPR_t term bins** (profuse-cafa5 runs of the term-bin tables): the final test set restricted to the min10 training
terms, with term filters by training frequency, IA and depth (the `term_filters` of `outputs/auprt_exact/jobs.tsv`,
one value for all runs):

```bash
TERM_FILTERS='frequency:0-10;frequency:10-20;frequency:20-50;frequency:50-100;frequency:100-max;ia:0-0;ia:0-1;ia:1-2;ia:2-4;ia:4-max;depth:0-4;depth:4-7;depth:7-10;depth:10-max'
python - <<'EOF'
import pandas as pd
FIN = "data/releases_final/staging"
test = pd.read_csv(f"{FIN}/profuse-cafa5/test_annotations.tsv", sep="\t", keep_default_na=False)
voc = pd.read_csv(f"{FIN}/profuse-cafa5-L-min10/train_annotations.tsv", sep="\t",
                  keep_default_na=False)[["term", "aspect"]].drop_duplicates()
test.merge(voc, on=["term", "aspect"]).to_csv("data/scoring/cafa5_final_test_min10cut.tsv", sep="\t", index=False)
EOF
profuse evaluate data/scoring/cafa5_final_test_min10cut.tsv $PRED --go-obo $OBO --ia-file $FIN/profuse-cafa5/IA.txt \
  --train-annotations $FIN/profuse-cafa5-L-min10/train_annotations.tsv --term-filters "$TERM_FILTERS" \
  --th-step 0.001 --exclude-generic True --allow-orphans False --n-cpu 4 --save-dir results_termbins/$EXP/$A
```

**PDBch** (`outputs/deepfri_pdbch_seeds/score_all.py`, `subset_jobs.py`, `subset_jobs_tm50.py`): GO 2019-11-01
(`go-basic.obo` of that release), IA from the propagated PDBch training annotations, every test chain counted (a chain
without predictions scores zero); views All, `seq_30` (sequence identity < 30% to training, 1,717 chains) and
`struct_tm50` (best Foldseek TM-score to training < 0.5, 667 chains).

*Scoring inputs.* `experiments/paper/build_pdbch_scoring.py` ports the paper's builders
(`outputs/deepfri_pdbch_seeds/prep_scoring.py`, `struct_novelty/run_k300.sh`, `make_novelty_subset.py`; main checkout,
not in the repository):

```bash
PDBCH=data/benchmarks_dep/PDBch
GO19=data/raw/go/2019-11-01/go-basic.obo      # https://release.geneontology.org/2019-11-01/ontology/go-basic.obo
P=pdbch_scoring
python experiments/paper/build_pdbch_scoring.py inputs --pdbch $PDBCH --go-obo $GO19 --out $P
python experiments/paper/build_pdbch_scoring.py novelty --pdbch $PDBCH --out $P --foldseek foldseek   # CPU, ~5 min
```

- `inputs` writes the test and training ground truth from the unpropagated DeepFRI annotations (`nrPDB-GO_annot.tsv`;
  the evaluator propagates): `test_annotations.tsv` (3,416 chains of `nrPDB-GO_test.txt`) and `train_annotations.tsv`
  (29,902 chains); `IA_pdbch_train.txt` (IA of the propagated training annotations, is_a and part_of, 44,650 terms);
  `test_manifest.csv` with `seq_30` (the `<30%` column of `nrPDB-GO_test.csv`); and `test_annotations_seq_30.tsv`.
- `novelty` links the structures as `<uid>.pdb` (29,898 training and 3,415 test chains; 4 and 1 have no structure
  file), searches test against training with the Foldseek baseline's settings (`createdb`, then `easy-search -s 9.5
  --max-seqs 310 -e 1e-3`, output `query,target,pident,alntmscore,qtmscore,ttmscore,evalue`), and marks
  `struct_tm50` = best `qtmscore` (TM-score normalised by the test chain) < 0.5, a chain with a structure but no hit
  counting as novel (421 chains) and the chain without a structure (`5jm5_A`) left out. It adds the column to
  `test_manifest.csv` and writes `test_annotations_struct_tm50.tsv`.

*Scoring*, per prediction file `$PRED` of Section 3.9 or of Foldseek (Section 6): All and `seq_30` in one run,
`struct_tm50` as a separate run on its subset ground truth (as in the paper):

```bash
profuse evaluate $P/test_annotations.tsv $PRED --go-obo $GO19 --ia-file $P/IA_pdbch_train.txt \
  --test-subset-manifest $P/test_manifest.csv --test-subset seq_30 \
  --th-step 0.001 --exclude-generic True --allow-orphans False --n-cpu 4 --save-dir results/pdbch/$EXP/$A
profuse evaluate $P/test_annotations_struct_tm50.tsv $PRED --go-obo $GO19 --ia-file $P/IA_pdbch_train.txt \
  --th-step 0.001 --exclude-generic True --allow-orphans False --n-cpu 4 \
  --save-dir results/pdbch/$EXP/$A/subset_struct_tm50
```

Metrics: `results/pdbch/$EXP/$A/{All,subset_seq_30}/metrics_best.csv` and
`results/pdbch/$EXP/$A/subset_struct_tm50/metrics_best.csv`. A separate run on a subset's ground truth gives the same
numbers as the subset view of the full run (checked by the paper's `subset_jobs.py`); for BPO, where one view takes
1.5-2 h on one core, the paper's `seq_30` scores of StructGNN (ESM) and of both Foldseek schemes come from separate
runs on `$P/test_annotations_seq_30.tsv` (same options as the `struct_tm50` run). The paper's runs also scored an
older subset (`struct_40`: best Foldseek hit *sequence identity* < 40%), which is not reported and not built here.
The table takes F_max,w, AUPR_w and AUPR_t (`aupr_term_macro`), mean and sample SD over the five seeds
(`score_all.py collect`; `profuse-oup/experiments/v6/structure_v6.py`).

## 6. Alignment baselines

Database: the training split of the aspect in `data/benchmarks/profuse-cafa5`; transfer scores weight each hit's terms
by bit score x identity (`bitscore_identity`, the config default). The paper's settings differ from the config defaults
(`baseline/blast.yaml`: k=500, e-value 10; `diamond.yaml`: k=25), so they are given explicitly. Source:
`outputs/cafa5_nklk/align_baselines.sh`.

```bash
BASE=diamond                                   # diamond | blast | mmseqs2
case $BASE in
  diamond) SET="baseline.k=300 baseline.e_value=0.001 baseline.sensitivity=sensitive" ;;
  blast)   SET="baseline.k=300 baseline.e_value=0.001" ;;
  mmseqs2) SET="baseline.k=300 baseline.e_value=0.001 baseline.sensitivity=sensitive" ;;   # = mmseqs2.yaml defaults (-s 5.7)
esac
W=baselines/$BASE/$A
python -m profuse.baseline mode=train_eval baseline=$BASE $SET dataset=profuse-cafa5 dataset.source=$B/profuse-cafa5 \
  dataset.format=null dataset.dataset_name=profuse-cafa5 dataset.download_if_missing=false dataset.go_obo_path=$OBO \
  dataset.aspect=$A exp_name=${BASE}_profuse_cafa5_$A baseline.work_dir=$W output_dir=$W/test_pred
```

The output is `$W/test_pred/predictions_<A>_<baseline>.csv` over all terms. The reported min10 baseline files are
restricted to the min10 label space of the models (`make_cafa_inputs.py --label-map`, Section 9, does the same).
**Caveat:** the reported scores come from stored files (`predictions-new/profuse-cafa5/{blastknn,diamond,mmseqs2}_s10/`)
whose producing command was not recorded. These settings reproduce them closely, not exactly: DIAMOND CCO 13 missing
and 422 extra rows of 31,473; BLASTp CCO 5 missing and 434 extra rows of 37,147 (F_max,w .552 vs .551).

**Foldseek on PDBch** (`outputs/deepfri_pdbch_seeds/run_foldseek.sh`), scoring scheme `tm_score` or
`bitscore_identity`:

```bash
SCHEME=bitscore_identity; EXP=foldseek_${SCHEME}_pdbch_$a; RUN=models/pdbch/$A/$EXP
python -m profuse.baseline mode=train_eval baseline=foldseek dataset=pdb dataset.source=data/benchmarks_dep/PDBch \
  dataset.aspect=$A exp_name=$EXP baseline.scoring_scheme=$SCHEME baseline.k=300 baseline.e_value=1e-3 \
  baseline.foldseek_sensitivity=9.5 baseline.structure_suffix=.pdb baseline.similarity_metric=pident \
  baseline.work_dir=$RUN dataset.label_map_path=$RUN/label_map_$A.json hydra.run.dir=$RUN \
  output_dir=predictions/pdbch/foldseek_$SCHEME
```

## 7. Homology combinations (+WS, +LD)

Each seed's stored test predictions are combined and scored separately. Both combinations use the DIAMOND search of
the DIAMOND baseline (training proteins of the aspect as reference, sensitive, k=300, e-value 1e-3).

Both run as ensembles of stored prediction files with `python -m profuse.ensemble`: +WS with
`ensemble_combiner=deepgoplus`, +LD with the `LabelDiffusionCombiner` of `ensemble_combiner=sprofgo` (from
`feat/sprofgo-combiner-aligner`, merged into this branch; see also `docs/source/tutorials/homology_combinations.md`).
The DIAMOND baseline of Section 6 provides both: its predictions are the +WS member, and its `work_dir` (training
proteins, `database.dmnd` and `train_records.pkl`) is the +LD reference.

```bash
DMD=baselines/diamond/$A                                     # work_dir of the DIAMOND baseline (Section 6)
PRIOR=predictions/$EXP/predictions_$A.csv                     # model predictions (Section 4)
LMAP=${PRIOR%.csv}.go_terms_to_ids.json                       # their label map (sidecar written by inference)
DATA="dataset=profuse-cafa5 dataset.source=$B/profuse-cafa5 dataset.format=null dataset.dataset_name=profuse-cafa5 \
  dataset.download_if_missing=false dataset.go_obo_path=$OBO dataset.aspect=$A trainer.accelerator=cpu"
```

`profuse.ensemble` does not overwrite an existing output: if `predictions_<A>_<exp_name>.csv` exists, it writes
`..._1.csv`. Use a fresh `output_dir` per run.

**+WS** (DeepGOPlus weighted sum, `alpha * DIAMOND + (1 - alpha) * model`, alpha BPO 0.59 / CCO 0.46 / MFO 0.55;
members config `ensemble_members/homology_ws.yaml`), in the label space of the model:

```bash
python -m profuse.ensemble ensemble_members=homology_ws ensemble_combiner=deepgoplus \
  ensemble_members.members.0.filepath=$DMD/test_pred/predictions_${A}_diamond.csv \
  ensemble_members.members.1.filepath=$PRIOR \
  +ensemble_combiner.label_space._target_=profuse.models.ensemble.base.GlobalFixedLabelSpace \
  +ensemble_combiner.label_space.label_map=$LMAP $DATA exp_name=ws_$EXP output_dir=combined/ws/$EXP
```

The paper's DIAMOND member was the baseline restricted to the min10 label space (`diamond_s10`, Section 6), so its
+WS covers the model's terms only; the fixed label space does the same with the unrestricted baseline. Without it the
combiner takes the union of both members' terms (for CCO, 1,246 more rows; AUPR_w .592 instead of .587).

**+LD** (SPROF-GO label diffusion with the model scores as prior, identity cutoff 0.1, lambda 1, in the model's label
space; members config `ensemble_members/homology_ld.yaml`). The `sprofgo` defaults are SPROF-GO's own search (k=25,
very-sensitive); the paper's +LD uses the DIAMOND baseline's search, set below. The diffusion is transductive over the
queries of a batch, and the paper diffused all test proteins of an aspect in one batch: with dataset input
`dataset.batch_size` sets the batch (`inference.batch_size` applies only to `inference.source=fasta`). With the default
batch of 16 the scores differ (for CCO, NK F_max,w .590 instead of .583).

```bash
LD="ensemble_combiner=sprofgo ensemble_combiner.reference_dir=$DMD ensemble_combiner.label_map=$LMAP \
  ensemble_combiner.combiner.diffusion.aligner.k=300 ensemble_combiner.combiner.diffusion.aligner.sensitivity=sensitive \
  dataset.batch_size=10000"
python -m profuse.ensemble ensemble_members=homology_ld ensemble_members.members.0.filepath=$PRIOR $LD $DATA \
  exp_name=ld_$EXP output_dir=combined/ld/$EXP
```

The paper diffused the min10 test proteins of the aspect (BPO 489, CCO 475, MFO 460), this command the test split of
`profuse-cafa5` (BPO 493, CCO 475, MFO 466), so the BPO and MFO graphs hold 4 and 6 more queries.

**Zero-prior LD** (homology only): an empty prediction file as the member, in the label space of a model. The paper
used the min10 label map of ProteinCNN (ESM) seed 1, so its zero-prior scores cover the model's terms only:

```bash
printf 'protein_id,go_term_id,score\n' > empty_prior.csv
LMAP=predictions/proteincnn_esm_min10_${a}_seed1/predictions_$A.go_terms_to_ids.json
python -m profuse.ensemble ensemble_members=homology_ld ensemble_members.members.0.filepath=empty_prior.csv \
  ensemble_combiner=sprofgo ensemble_combiner.reference_dir=$DMD ensemble_combiner.label_map=$LMAP \
  ensemble_combiner.combiner.diffusion.aligner.k=300 ensemble_combiner.combiner.diffusion.aligner.sensitivity=sensitive \
  dataset.batch_size=10000 $DATA exp_name=ld_zero_prior output_dir=combined/ld_zero_prior
```

**Equivalent route without the ensemble component.** The label-diffusion baseline with a prior file runs the same
diffusion over all test proteins of the aspect (its reference is built in `baseline.work_dir`; for zero-prior LD pass
`empty_prior.csv` and `baseline.prior_label_map=$LMAP`):

```bash
python -m profuse.baseline mode=train_eval baseline=label_diffusion baseline.k=300 baseline.e_value=0.001 \
  baseline.sensitivity=sensitive baseline.include_val_in_reference=false baseline.identity_cutoff=0.1 \
  baseline.diffusion_lambda=1.0 baseline.prior_predictions=$PRIOR \
  dataset=profuse-cafa5 dataset.source=$B/profuse-cafa5 dataset.format=null dataset.dataset_name=profuse-cafa5 \
  dataset.download_if_missing=false dataset.go_obo_path=$OBO dataset.aspect=$A \
  exp_name=ld_$EXP baseline.work_dir=combined/ld_reference/$A output_dir=combined/ld/$EXP
```

Source: `outputs/homology_combiners/run_combiners.py` (combiners `deepgoplus`, `sprofgo_ours`, `sprofgo_ours_noprior`;
run with `PYTHONPATH` = branch `feat/sprofgo-combiner`). SPROF-GO's own search (very-sensitive, k=25, e-value 1e-3,
training and validation proteins as reference), used only for the authors'-code check, is the default of
`ensemble_combiner/sprofgo.yaml` (with a reference built from training and validation proteins) and of
`baseline/label_diffusion.yaml` (the baseline command above without the `k`, `sensitivity` and
`include_val_in_reference` overrides).

## 8. Seed ensembles and the CAFA 5 stacking

**Seed ensemble**: the mean score per (protein, term) over the five seed files, a missing pair counting as 0
(`outputs/pfresgo_esm1b/go_reps_5seed/run_all.py`, `pool_recipe_2x2/post_paper.py`):

```bash
python experiments/paper/seed_mean.py --out predictions/${EXP%_seed*}_mean/predictions_$A.csv \
  predictions/${EXP%_seed*}_seed{1,2,3,4,5}/predictions_$A.csv
```

**Seed ensemble + LD**: the `LabelDiffusionCombiner` diffuses the mean of its members, so the five seeds as members
(`ensemble_members/seed_ensemble.yaml`) give the 5-seed ensemble + LD in one run, with `$LD` and `$DATA` of Section 7.
Diffusion is linear in the prior, so this equals the paper's order (+LD per seed, then the mean of the five diffused
files) when all seeds are diffused with the same queries in one batch:

```bash
SEEDS=""; for i in 0 1 2 3 4; do
  SEEDS="$SEEDS ensemble_members.members.$i.filepath=predictions/${EXP%_seed*}_seed$((i+1))/predictions_$A.csv"; done
python -m profuse.ensemble ensemble_members=seed_ensemble $SEEDS $LD $DATA \
  exp_name=ld_e5_${EXP%_seed*} output_dir=combined/ld_e5/${EXP%_seed*}
```

**CAFA 5 comparison** (`profuse-oup/experiments/v7/cafa5_ensembles_v7.py`, from per-seed predictions of the CAFA 5
NK/LK targets), in this order:

1. `e5_<model>`: seed ensemble of the five seeds of one model (`seed_mean.py`).
2. `ld5_<model>`: +LD applied to each seed (Section 7), then the seed ensemble of the five diffused files. Diffusion
   is linear in the prior, so this equals diffusing the seed ensemble.
3. Cross-model ensembles `x_<models>`: the mean of the models' `e5` files, one weight per model (`seed_mean.py` over
   the `e5` files).
4. `<ensemble>_ws`: +WS with the ensemble file as the model member (Section 7).
5. `x_PMA_ld`: the mean of `ld5` over ProteinCNN (ESM), MeanPoolMLP and AttnPoolMLP; `x_PMA_wsld` and `e5_P_wsld`: the
   mean of the `_ws` file and the `ld` file.

The paper ran these steps with `EnsembleModel` + `WeightedSumCombiner(normalize_weights=True)` over file members (the
same mean; `seed_mean.py` reproduces a stored 5-seed ensemble exactly).

On the CAFA 5 targets (`profuse-oup/experiments/v7/cafa5_combos_v7.py`), +WS and +LD read a model's per-aspect
predictions of the targets and diffuse all targets of the aspect in one batch (BPO 2,239, CCO 1,882, MFO 1,179). +LD
reuses the reference that the Section 7 baseline-route command built in `baseline.work_dir` (the DIAMOND baseline's
`work_dir`, `$DMD`, gives the same scores); the DIAMOND member of +WS is the DIAMOND
baseline on the targets restricted to the min10 label space (entry `diamond_s10`):

```bash
ENTRY=proteincnn_esm_min10_seed$S              # a model seed (or seed ensemble)
TARGETS=cafa5_nklk/queries_$A.fasta            # NK and LK targets with ground truth in the aspect (build_inputs.py)
PRIOR_T=predictions/cafa5_nklk/$ENTRY/predictions_$A.csv   # its predictions of the targets (Section 9)
DIAMOND_T=predictions/cafa5_nklk/diamond_s10/predictions_${A}_diamond_s10.csv
python -m profuse.baseline mode=inference baseline=label_diffusion baseline.k=300 baseline.e_value=0.001 \
  baseline.sensitivity=sensitive baseline.identity_cutoff=0.1 baseline.diffusion_lambda=1.0 \
  baseline.prior_predictions=$PRIOR_T dataset.fasta_path=$TARGETS dataset.dataset_name=profuse-cafa5 \
  dataset.aspect=$A exp_name=ld_nklk baseline.work_dir=combined/ld_reference/$A output_dir=combined/ld_nklk/$ENTRY
python -m profuse.ensemble ensemble_members=homology_ws ensemble_combiner=deepgoplus \
  ensemble_members.members.0.filepath=$DIAMOND_T ensemble_members.members.1.filepath=$PRIOR_T \
  dataset=profuse-cafa5 dataset.source=$B/profuse-cafa5 dataset.format=null dataset.dataset_name=profuse-cafa5 \
  dataset.download_if_missing=false dataset.go_obo_path=$OBO dataset.aspect=$A trainer.accelerator=cpu \
  inference.source=fasta inference.fasta_path=$TARGETS exp_name=ws_nklk output_dir=combined/ws_nklk/$ENTRY
```

## 9. Official CAFA 5 scoring (cafaeval)

The CAFA 5 No-knowledge (NK) and Limited-knowledge (LK) targets are scored with the CAFA-evaluator version the Zenodo
record 20186533 prescribes: the partial-knowledge fork https://github.com/claradepaolis/CAFA-evaluator-PK, commit
`e386b085e204ccfbd75a4f52c1a8b25987d8b465`, package `cafaeval` 1.2.1, in its own environment (the paper's was installed
with pip from a clone at that commit):

```bash
python -m venv cafaeval-pk
cafaeval-pk/bin/pip install "git+https://github.com/claradepaolis/CAFA-evaluator-PK@e386b085e204ccfbd75a4f52c1a8b25987d8b465"
```

Files: `full_evaluation/` of Zenodo 10.5281/zenodo.20186533 (`go-basic.obo` 2023-01-01, `IA_t0.tsv`, `known_t0.tsv`,
`toi_2025_03.tsv`, `eval_terms_{no_knowledge,limited}_2025_03.tsv`).

**Target inputs.** Source: `outputs/cafa5_nklk/build_inputs.py` (main checkout, untracked; run on 2026-11-04) and the
inline command, recorded only in the session log, that wrote the per-aspect query FASTAs right after it; ported as
`experiments/paper/build_cafa5_nklk_inputs.py` (paths as arguments, output layout below):

```bash
Z=cafa5_eval_zenodo/full_evaluation
NKLK=cafa5_nklk
python experiments/paper/build_cafa5_nklk_inputs.py $NKLK --zenodo $Z --profuse-cafa5 $B/profuse-cafa5 \
  --cafa5 $B/cafa5 --infer-dataset data/infer/profuse-cafa5-test --memmap $RES --mean-manifest $MEAN/manifest.json
```

- `$NKLK/dataset/`: the inference dataset of the 4,015 targets (NK 1,717, LK 2,298): `test_annotations.tsv` is the
  union of `eval_terms_no_knowledge_2025_03.tsv` and `eval_terms_limited_2025_03.tsv`; `train_*` are copied from the
  Section 2 inference dataset (the loader wants a training split; not used). Sequences: the profuse-cafa5 sequence for
  the 2,470 targets in profuse-cafa5, otherwise the CAFA 5 training or target FASTA (`*.fasta` under `$B/cafa5`).
- `$NKLK/queries_<ASPECT>.fasta`: the targets with ground truth in the aspect (BPO 2,239, CCO 1,882, MFO 1,179), the
  queries of the alignment baselines and of +WS and +LD (Section 8).
- **Target embeddings.** `$NKLK/store/residue-memmap` holds ESM-1b residues in the format of `$RES`: the rows of the
  2,469 targets in `$RES` are copied, the other 1,546 targets are embedded with live ESM-1b (`ESMProteinEncoder`, one
  sequence per batch, first 1,022 residues, GPU), after a check that live ESM-1b reproduces the stored rows of 14
  targets (12 random, the 2 longest; max relative difference 4.2e-7 in the paper's build). `$NKLK/store/residuemean`
  holds the mean of each target's rows in the format of `$MEAN`. Residue models read the first, MeanPoolMLP and
  LatentFusion the second. `--no-embeddings` writes only `dataset/` and the query FASTAs (enough for ProteinCNN
  (One-hot) and the alignment baselines). The build reads scattered rows of `$RES`: point `--memmap` at a copy on a
  local disk (the paper's build read the NVMe copy; on a network file system it takes far longer). With that, the
  build takes a few minutes, about 1.5 min of it live ESM-1b on one GPU; the stores take 9.4 GB.

**Predictions.** Source: `outputs/cafa5_nklk/predict_one.sh`, driven by `run_predict.py`, `run_predict_esm_mlp.sh` and
`run_predict_attnpool_mlprecipe.sh` (code: branch `scoring/cafa5-nklk`, `903706e`), and
`profuse-oup/experiments/v7/ca_mr_predict_nklk.sh` for CrossAttnFusion with the shared recipe (same procedure, main
checkout at `fd86240`, because the scoring branch predates the `CrossAttnFusion` class). Ported as
`experiments/paper/predict_cafa5_nklk.sh`; one aspect of one trained run:

```bash
EXP=proteincnn_esm_min10_${a}_seed$S           # a run of Section 3
ENTRY=${EXP/_${a}_/_}                          # its entry: the run name without the aspect, proteincnn_esm_min10_seed$S
NKLK=$NKLK experiments/paper/predict_cafa5_nklk.sh residue models/profuse-cafa5-l-min10/$A/$EXP $A \
  predictions/cafa5_nklk/$ENTRY/predictions_$A.csv
```

The saved config of a run names its training feature stores, which lack the 1,546 targets outside profuse-cafa5. The
script therefore predicts from an inference copy of the run (`$NKLK/infer_runs/<ASPECT>_<run>`: checkpoint symlinked,
label maps copied) whose featuriser configs point at `$NKLK/store`, with `inference.enforce_label_space_match=false`
(each model predicts in its own label space; GO-query models need #241, which this branch has),
`inference.threshold=0.001`, batch 32. Arguments after the output path are passed to `profuse.inference`.

| Runs (Section 3) | FAMILY | Extra arguments |
|---|---|---|
| ProteinCNN (One-hot) | `sequence` | |
| ProteinCNN (ESM); CrossAttnFusion (both recipes) | `residue` | |
| AttnPoolMLP, shared recipe | `residue` | `inference.apply_hierarchy_constraint=false` |
| AttnPoolMLP, SPROF-GO recipe | `residue` | BCE: with and without `inference.apply_hierarchy_constraint=false`; MCLoss: none |
| MeanPoolMLP; LatentFusion | `protein` | |

The PFresGO-recipe CrossAttnFusion configs have no loader-side featuriser (trained before it was saved); the script
passes one for them, as `predict_one.sh` did. The paper's entries (`outputs/cafa5_nklk/entries.json`) are named
after the run-time run names without the aspect, e.g. `proteincnn_esm_min10_seed1`, `esm1b_mlp_seed0` (MeanPoolMLP,
the run without `seed=`), `attnpool_mlprecipe_seed1`, `go_protein_go_fusion_anc2vec_bce_seed1`,
`pfresgo_esm1b_sbert_seed1`; CrossAttnFusion with the shared recipe is `ca_mr_seed1`
(`profuse-oup/experiments/v7`). Seed ensembles (`e5_<model>`) are the mean of the five seed files (`seed_mean.py`,
Section 8).

**Alignment baselines on the targets** (`outputs/cafa5_nklk/align_baselines.sh`, step 2): the database built by the
Section 6 run of the aspect (its `baseline.work_dir`), queried with the targets of the aspect, then restricted to the
min10 label space (entries `<baseline>_s10`; `outputs/cafa5_nklk/make_cafa_inputs.py` wrote these restricted copies):

```bash
W=baselines/$BASE/$A                           # work_dir of the Section 6 run; $BASE and $SET as there
python -m profuse.baseline mode=inference baseline=$BASE $SET dataset.fasta_path=$NKLK/queries_$A.fasta \
  dataset.dataset_name=profuse-cafa5 dataset.aspect=$A exp_name=${BASE}_profuse_cafa5_$A baseline.work_dir=$W \
  output_dir=predictions/cafa5_nklk/${BASE}_base
LMAP10=models/profuse-cafa5-l-min10/$A/proteincnn_esm_min10_${a}_seed1/go_terms_to_ids.json   # any min10 run
python - $BASE $A $LMAP10 <<'EOF'
import json, os, sys, pandas as pd
base, a, lmap = sys.argv[1:]
df = pd.read_csv(f"predictions/cafa5_nklk/{base}_base/predictions_{a}_{base}.csv")
os.makedirs(f"predictions/cafa5_nklk/{base}_s10", exist_ok=True)
df[df.go_term_id.isin(set(json.load(open(lmap))))].to_csv(
    f"predictions/cafa5_nklk/{base}_s10/predictions_{a}_{base}_s10.csv", index=False)
EOF
```

The restricted copies are the +WS member of Section 8 (`DIAMOND_T`). The paper restricted with the label map of
`sprof_go_esm1b_rand_<a>_seed1`; every min10 run has the same label map (11,070 / 1,482 / 2,482 terms).

**Evaluator input.** One entry is one prediction set over the three aspects; `make_cafa_inputs.py` writes it in the
evaluator's format (tab-separated, no header, scores >= 0.001, alignment baselines restricted to the min10 label
space):

```bash
ENTRY=proteincnn_esm_min10_seed$S              # one entry: a model seed or an ensemble, all three aspects
P=predictions/cafa5_nklk/$ENTRY                # its predictions on the NK/LK targets, predictions_<ASPECT>.csv
mkdir -p cafa_inputs
python experiments/paper/make_cafa_inputs.py --out cafa_inputs/$ENTRY.tsv \
  --pred BPO=$P/predictions_BPO.csv --pred CCO=$P/predictions_CCO.csv --pred MFO=$P/predictions_MFO.csv
# alignment baseline: --pred <A>=predictions/cafa5_nklk/${BASE}_base/predictions_<A>_$BASE.csv for each aspect, plus
#   --label-map BPO=<min10 go_terms_to_ids.json> --label-map CCO=... --label-map MFO=...
```

**Scoring** (`outputs/cafa5_nklk/score_official.sh`), once per setting `no_knowledge` and `limited`:

```bash
Z=cafa5_eval_zenodo/full_evaluation
cafaeval $Z/go-basic.obo cafa_inputs $Z/eval_terms_no_knowledge_2025_03.tsv -ia $Z/IA_t0.tsv -toi $Z/toi_2025_03.tsv \
  -known $Z/known_t0.tsv -prop fill -th_step 0.001 -no_orphans -threads 4 -out_dir eval_official/no_knowledge
cafaeval $Z/go-basic.obo cafa_inputs $Z/eval_terms_limited_2025_03.tsv -ia $Z/IA_t0.tsv -toi $Z/toi_2025_03.tsv \
  -known $Z/known_t0.tsv -prop fill -th_step 0.001 -no_orphans -threads 4 -out_dir eval_official/limited
```

`cafaeval` is `cafaeval-pk/bin/cafaeval`. The Zenodo README uses `-threads 22`; the thread count does not change the
scores. The tables take F_max and S_min from `evaluation_all.tsv` and AUPR_w from `profuse evaluate` (the official
evaluator reports no AUPR).

## 10. What was validated on this branch

Validation ran in the profuse environment of the runs, with this branch first on `PYTHONPATH` and the variables of
Section 3 for each of BPO, CCO and MFO. No model was trained.

- **Composition.** Every `python -m profuse.{train,inference,baseline,ensemble,embed_protein}` command above composes
  with `--cfg job` appended (all G, BASE, SCHEME and SPLIT values, MCLoss and the MCM-off inference variant). Each
  composed `model`, `optimizer`, `objective`, `trainer`, `callbacks`, `dataset`, `seed`, `baseline` and `inference`
  section was compared with the `.hydra/config.yaml` of a reported seed-1 run of the same configuration and aspect.
  Apart from store paths (several runs read NVMe copies), ProteinCNN (One-hot and ESM), MeanPoolMLP (CAFA 5 and all
  five CAFA3 configurations), AttnPoolMLP (both recipes), CrossAttnFusion (shared recipe), ProteinCNN on CAFA3 min50
  and the BLASTp/DIAMOND baselines match exactly. The other differences are: `callbacks.early_stopping.patience` 3
  in ProteinCNN (ESM) BPO seed 1 (Section 3.1);
  `dataset.num_workers` 2 instead of 4 in the AttnPoolMLP shared-recipe MFO runs (data loading only); for the
  PFresGO-recipe CrossAttnFusion, the class name (`PFresGOFusion` at run time, `CrossAttnFusion` now) and the later
  option `residue_input_norm: false` (off by default, so the same model); StructGNN's `source_tag` (a name); the label
  maps that a saved LatentFusion config embeds and the dataset loader settings of Section 3.7; the MMseqs2 and
  Foldseek executable paths; and, for inference, the dataset path and the later key `apply_hierarchy_constraint`.
- **CLI options.** Every `profuse evaluate` command parses with `--help` appended (click rejects unknown options before
  printing help). For the argparse helpers and `cafaeval` (CAFA-evaluator-PK environment), every option used above
  appears in the tool's `--help`/`-h` output; the helper scripts' profuse imports and the APIs they call exist here.
- **Real runs.** `make_infer_dataset.py` rebuilds the paper's inference dataset byte for byte, and the manifest snippet
  of Section 5 rebuilds `cafa5_final_manifest.csv` byte for byte. `seed_mean.py` rebuilds the stored AttnPoolMLP
  (shared recipe) CCO 5-seed ensemble exactly. `make_cafa_inputs.py` rebuilds two stored cafaeval entries byte for byte
  (ProteinCNN (ESM) seed 1, and DIAMOND restricted to the min10 label space). For ProteinCNN (ESM) seed 1, CCO, from
  the stored predictions:
  - +WS (Section 7) with the stored min10 DIAMOND member reproduces the stored +WS predictions exactly (703,950 rows,
    max |diff| 0), with or without the fixed label space. With a fresh DIAMOND baseline run (Section 6) and the fixed
    label space, 2,017 scores differ (the DIAMOND caveat of Section 6); F_max,w .581 vs .583 on the full test set.
  - +LD with the `LabelDiffusionCombiner` (`ensemble_combiner=sprofgo`, one batch) gives the same 703,950 rows as the
    stored +LD file; 3,620 scores differ by more than 1e-6 (at most 1.4e-3), and `profuse evaluate` (Section 5) on it
    reproduces every value of the stored `metrics_best.csv` in All, `seq_30`, NK and LK. The reference built by the
    DIAMOND baseline and the one built by the label-diffusion baseline give identical +LD scores. The label-diffusion
    baseline route (Section 7) gives the same rows (2,436 scores differ, at most 1.1e-3) and also reproduces every
    stored metric.
  - Seed ensemble + LD with the combiner (`ensemble_members=seed_ensemble`, the five ProteinCNN (ESM) seeds) equals
    the mean of the five stored single-seed +LD files within 1.5e-3 (703,950 rows).
  - Zero-prior LD with the combiner gives the same 199,643 rows (426 proteins) as the stored file (max |diff| 1.5e-3)
    and reproduces the stored metrics (max |diff| 1e-4, in one AUPR_w value); the baseline route agrees likewise.
  - With the default batch of 16 queries instead of one batch, the combiner's +LD differs from the stored scores by up
    to 0.16 (NK F_max,w .590 vs .583), and zero-prior LD loses 158k of its 200k rows.
  - On the 1,882 CCO CAFA 5 targets (Section 8), +WS reproduces the stored predictions exactly (391,878 rows) and
    +LD gives the same 1,255,990 rows (max |diff| 6.2e-3; 340,491 vs 340,494 scores >= 0.001); these were not
    rescored with cafaeval.
- **CAFA 5 target inputs and predictions (Section 9).** Compared with the paper's files (`outputs/cafa5_nklk`,
  `predictions/cafa5_nklk` and the inputs that `build_inputs.py` wrote):
  - `build_cafa5_nklk_inputs.py` rebuilds `dataset/` (`test_sequences.fasta`, `test_annotations.tsv`, `train_*`) and
    the three query FASTAs byte for byte, and `embeddings_index.json` of the residue store byte for byte (4,015 targets,
    1,829,765 residues). The rows of the 2,469 targets copied from `$RES` are identical; the 1,546 live-embedded targets
    differ by at most 3.5e-5 (2.2e-6 relative; a new live ESM-1b run, the check against the stored rows gave 5.8e-7).
    In the residue-mean store, `index.json` is byte-identical, the 2,469 copied means are identical and the others
    within 5.7e-6; the manifest differs only in its build time.
  - `predict_cafa5_nklk.sh` composes (`--cfg job` appended) for one MFO run of each kind: ProteinCNN (One-hot and
    ESM), MeanPoolMLP, AttnPoolMLP (shared recipe, MCM off), CrossAttnFusion (shared and PFresGO recipe) and
    LatentFusion (anc2vec). The composed `inference` section equals that of the paper's prediction run apart from the
    dataset, run-copy and output paths, and the rewritten config of each inference copy equals the paper's copy apart
    from the store root.
  - Predictions on the targets with the rebuilt stores: ProteinCNN (ESM) seed 1 CCO gives the stored 365,961 rows
    plus 3 at the 0.001 threshold; MeanPoolMLP seed 1 MFO and LatentFusion (anc2vec) seed 1 MFO give the stored
    173,732 and 200,429 rows. In all three, the scores of targets copied from `$RES` are identical and those of
    live-embedded targets differ by at most 1.6e-5. With the paper's target stores, ProteinCNN (ESM) CCO and
    MeanPoolMLP MFO reproduce the stored prediction files byte for byte. They were not rescored with cafaeval.
  - DIAMOND on the CCO targets (`mode=inference`, from a copy of the paper's CCO work dir) reproduces the stored
    `diamond_base` file byte for byte (115,275 rows), and the min10 restriction snippet the stored `diamond_s10` file
    (112,221 rows). The BLASTp and MMseqs2 commands compose; their `baseline` and `dataset` sections equal the paper's
    apart from paths and the MMseqs2 executable.
- **PDBch scoring (Section 5).** Compared with `outputs/deepfri_pdbch_seeds/scoring` and `struct_novelty`:
  - `build_pdbch_scoring.py inputs` rebuilds `test_annotations.tsv`, `train_annotations.tsv`, `IA_pdbch_train.txt`
    and `test_annotations_seq_30.tsv` byte for byte. After `novelty`, `test_manifest.csv` equals the paper's in
    `uid`, `seq_30` and `struct_tm50` (the paper's file also has `struct_40`) and is byte-identical to
    `experiments/structgnn_pdbch/data/test_manifest.csv` (branch `experiments/deepfri-pdbch-structural-novelty`); the
    Foldseek hits are the paper's 152,556 hits in another row order; `test_novelty_k300.csv` and
    `test_annotations_struct_tm50.tsv` (667 chains) are byte-identical.
  - Re-scoring StructGNN (ESM) seed 1 CCO and Foldseek (TM-score) MFO with the two `profuse evaluate` commands of
    Section 5 on the rebuilt inputs reproduces the paper's `metrics_best.csv` and `metrics_full.csv` byte for byte in
    All, `seq_30` and `struct_tm50` (F_max,w .602 / .577 / .598 and .619 / .541 / .291).

## Not reproducible or not found

- **Alignment baseline files.** The reported BLASTp/DIAMOND/MMseqs2 predictions are stored team files; the commands
  that produced them were not recorded. Section 6 reproduces them closely, not exactly.
- **ESM-1b residue stores.** The invocations that built the residue shards, the memmap and the trimmed memmap (Section 2)
  were not recorded; the commands there are reconstructions with the repository's tools.
- **GO embedding stores.** The anc2vec and SBERT store invocations were not recorded.
- **FASTA inference.** `profuse.inference inference.source=fasta` fails on this code (`ProteinDataset.load_sequences`
  returns a dict); `experiments/paper/predict_fasta.py` is the script the paper used instead.
- **CAFA 5 NK/LK predictions.** The paper's scripts (`outputs/cafa5_nklk/build_inputs.py`, `predict_one.sh`, untracked
  in the main checkout) are ported to `experiments/paper/` (Section 9); the per-aspect query FASTAs were written by an
  inline command recorded only in the session log, which the port repeats. The predictions ran on branch
  `scoring/cafa5-nklk` (`903706e`; CrossAttnFusion with the shared recipe on `fd86240`), not on this branch; the
  inference fix they relied on (GO-query models predict in their own label space) is here as `fbcfba8` (#241). A new
  build of the target stores embeds the 1,546 targets outside profuse-cafa5 again with live ESM-1b, which is not
  bit-reproducible (differences up to 3.5e-5), so their predictions differ slightly (up to 1.6e-5 in the three runs
  checked; 3 extra rows at the 0.001 cut in ProteinCNN (ESM) CCO). Only those three runs and DIAMOND CCO were
  re-predicted here; the other prediction files were not, and no re-prediction was rescored with cafaeval.
- **PDBch scoring inputs.** The paper's builders (`outputs/deepfri_pdbch_seeds/prep_scoring.py`,
  `struct_novelty/run_k300.sh`, `make_novelty_subset.py`; the structure links were staged by an inline command in the
  session log) are ported as `build_pdbch_scoring.py` (Section 5). No file records how `test_annotations_seq_30.tsv`
  was written; the port's rule rebuilds it byte for byte. The paper's manifest also has `struct_40`, an older subset
  read from `data/benchmarks/pdbch_struct_subsets/test.csv` whose builder is not covered here; it is not a reported
  view.
- **Training on the final releases.** The models trained on the earlier min10 release; the final release changes its
  validation split (1,562 proteins), so early stopping on it could select other epochs.
- **Code drift.** The runs that predate `1c023ca` were not retrained on this branch; their reproduction here is
  expected but not checked.
