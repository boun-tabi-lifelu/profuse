# profuse

Protein Function prediction through Sequence and Structure-based Evaluation.

profuse is a benchmarking and experimentation framework for protein function prediction with:
- Dataset download and curation
- Protein/residue embedding generation
- Split creation (random/similarity/temporal/species)
- Baseline training (BLAST/DIAMOND/MMseqs2/Naive)
- Neural model training with modular components
- Ensemble inference
- CAFA-style evaluation and benchmark runs

## Installation

### 1. Install profuse

From source (recommended for development):

```bash
git clone https://github.com/boun-tabi-lifelu/profuse
cd profuse
pip install -e .
```

From PyPI:

```bash
pip install profuse
```

Optional extras:

```bash
pip install -e ".[training]"   # pytorch-lightning, wandb, graphein
pip install -e ".[hf]"         # transformers/huggingface stack
pip install -e ".[docs]"       # sphinx docs dependencies
```

### 2. Install external tools (as needed)

Some workflows require external binaries:
- `cd-hit` for sequence-similarity splitting
- `foldseek` for structural-similarity splitting
- `blastp`, `diamond`, `mmseqs` for baseline methods

Conda example:

```bash
conda install -c bioconda -c conda-forge cd-hit foldseek blast diamond mmseqs2
```

### 3. Configure data directory (optional)

```bash
export PROFUSE_DATA_DIR=/absolute/path/to/data
```

If unset, profuse uses `./data` (or config defaults from `profuse/conf/env/default.yaml`).

## Core Components

### Data and Splits
- `profuse download-dataset`: raw source and benchmark downloads
- `profuse create-dataset`: curated dataset creation (CLI)
- `python -m profuse.create_dataset`: Hydra-based dataset creation
- `profuse create-split`: split creation (CLI)
- `python -m profuse.create_split`: Hydra-based split creation
- `python -m profuse.data_pipeline`: end-to-end dataset+split pipeline
- `python -m profuse.embed_protein`: embedding generation (protein or residue level)

### Models and Training
- Neural training entrypoint: `python -m profuse.train`
- Baseline training entrypoint: `python -m profuse.baseline` or `profuse train-baseline`
- Ensemble entrypoint: `python -m profuse.ensemble`

Model/config modules:
- Library defaults: `profuse/conf/`
- Experiment presets: `experiments/configs/`
- Script wrappers: `experiments/scripts/`

### Evaluation
- Flexible evaluation: `profuse evaluate`
- Benchmark-aware evaluation: `profuse benchmark run`
- Benchmark discovery/stats: `profuse benchmark list`, `profuse benchmark show`

## How To Use profuse

## 1. Create or download datasets

Download a benchmark:

```bash
profuse download-dataset --benchmark cafa5
```

Create a dataset with CLI:

```bash
profuse create-dataset \
  --name exp_seq_only \
  --uniprot-version 2024_04 \
  --go-version 2024-11-03 \
  --evidence-codes EXP,IDA,IPI
```

Create datasets with Hydra presets:

```bash
python -m profuse.create_dataset dataset_creation=cafa5
python -m profuse.create_dataset dataset_creation=blastknn
```

Run the end-to-end pipeline (dataset creation + split):

```bash
python -m profuse.data_pipeline pipeline=cafa5
```

## 2. Create splits

CLI split creation:

```bash
profuse create-split sequence_similarity --dataset exp_seq_only --thresholds 0.4,0.7,0.95
profuse create-split temporal --dataset cafa5_t0 --dataset-2 cafa5_t1 --dataset-3 cafa5_t2
```

Notes:
- `sequence_similarity` uses MMseqs by default. CD-HIT is still available via `--sequence-backend cdhit`.
- Similarity-based splits write legacy cumulative novelty subsets such as `lt_30`, `lt_40`, ... and a `test.csv` manifest.
- MMseqs sequence splits also write disjoint difficulty buckets: `seq_hard`, `seq_medium`, `seq_easy`.
- Structural similarity splits also write disjoint difficulty buckets: `struct_hard`, `struct_medium`, `struct_easy`.
- For subset-only runs on existing splits, choose the reference scope with `--dataset-similarity-partition train` or `--dataset-similarity-partition train,val`.
- For newly generated sequence/structural splits, keep the default `--test-subset-reference train` or use `--test-subset-reference train,val` to score test subsets against both generated train and val.
For structural similarity splits, `--num-workers` controls parallel similarity
search/filtering. Foldseek GPU search is enabled automatically when a CUDA
device is visible; use `CUDA_VISIBLE_DEVICES=0` for one GPU or
`CUDA_VISIBLE_DEVICES=0,1` for multiple GPUs. On GPU, start with
`--num-workers 4` or `8`; on CPU-only runs, higher worker counts are often
more effective.

Hydra split creation:

```bash
python -m profuse.create_split split_creation=cafa5_split
python -m profuse.create_split split_creation=blastknn_split
```

## 2.5 Create embeddings (optional)

Protein-level embeddings:

```bash
python -m profuse.embed_protein \
  dataset=profuse-cafa5 \
  encoder=esm1b \
  pooling=mean \
  +embed_protein=profuse_cafa5_esm1b
```

Protein embeddings are the dense pooled case:
- archive/shareable artifacts: `shard_*.pt`, `manifest.json`, `index.json`
- optional protein-only interchange artifact: `embeddings.parquet`
- simplest training path: `backend=in_memory` with `local_dir=$PROT_EMBED_DIR`
- lower-RAM training path: `backend=memmap` with `local_dir=$PROT_EMBED_DIR`
  and `cache_dir=$PROT_EMBED_DIR/cache`

For protein embeddings, the archival directory is the source of truth. A
memmap cache is derived runtime state and can be deleted/rebuilt.

Residue-level embeddings:

```bash
python -m profuse.embed_protein \
  --config-name embed_residue \
  dataset=profuse-cafa5 \
  encoder=esm1b \
  pooling=none \
  +embed_residue=profuse_cafa5_esm1b
```

Residue embeddings now default to a low-RAM generation profile:
- `dataset.loader_profile=auto` resolves to `low_ram`
- `embedding.shard_size=64` keeps shard buffers smaller during export
- residue outputs are archival shards only; parquet export is not supported

For training, keep the saved shards as the source of truth and point residue models at:
- `manifest_path=$RES_EMBED_DIR/manifest.json`
- `cache_dir=$RES_EMBED_DIR/cache`

The training cache is intended for local consumption and can be deleted/rebuilt.
The shard files plus `manifest.json`/`index.json` are the shareable artifacts.

Hugging Face Hub upload during embedding generation:

```bash
python -m profuse.embed_protein \
  dataset=profuse-cafa5 \
  encoder=esm1b \
  pooling=mean \
  embedding.push_to_hub=true \
  embedding.hf_repo_id=your-org/profuse-embeddings-profuse-cafa5-esm1b-all \
  embedding.hf_private=true \
  embedding.hf_token=${HF_TOKEN}
```

## 3. Train models (multiple approaches)

### A) Hydra model presets

```bash
python -m profuse.train model=deepgoplus dataset=cafa3 dataset.aspect=MFO exp_name=deepgoplus_cafa3_mfo
python -m profuse.train model=protein_go_fusion_transformer dataset=cafa3 dataset.aspect=BPO exp_name=protein_go_fusion_tf_cafa3_bpo
```

For models that consume residue-level precomputed embeddings such as
`deepgoplus_w_esm1b` and `structgnn_esm`, `dataset.loader_profile=auto` now
resolves to a low-RAM loader setup (`num_workers=0`, no persistent workers, no
prefetch). Use `dataset.loader_profile=standard` only if you intentionally want
more throughput and have enough host RAM.

For protein-precomputed models such as `esm_precomputed_preset` or
`protein_go_fusion_precomputed`, use:
- `backend=in_memory` when the pooled embedding table fits comfortably in RAM
- `backend=memmap` when RAM is the bottleneck and you want a rebuildable local cache

### B) Preset config models (`*_preset.yaml`)

```bash
python -m profuse.train model=deepgoplus_preset dataset=cafa3 dataset.aspect=MFO exp_name=deepgoplus_preset
python -m profuse.train model=esm_mlp_preset dataset=profuse-cafa5 dataset.aspect=CCO exp_name=esm_mlp_preset
```

### C) Python builder APIs (`build_*` / build-preset style)

```python
from profuse.models.sequential.deepgoplus import DeepGOPlusPresetConfig, build_deepgoplus

cfg = DeepGOPlusPresetConfig(num_classes=7224, aspect="MFO")
model = build_deepgoplus(cfg)
```

Other builder-style preset APIs include:
- `build_esm_mlp`
- `build_interlabelgo`
- `build_embedding_mlp`
- `build_deepfri`

### C.1) Save trained models locally and/or push to HF Hub

`train.yaml` now supports explicit save/push controls under `save_model`.

Save locally only:

```bash
python -m profuse.train \
  model=deepgoplus \
  dataset=cafa3 \
  dataset.aspect=MFO \
  exp_name=deepgoplus_cafa3_mfo \
  save_model.enabled=true \
  save_model.save_local=true \
  save_model.push_to_hub=false
```

Save and push to HF Hub:

```bash
python -m profuse.train \
  model=deepgoplus \
  dataset=cafa3 \
  dataset.aspect=MFO \
  exp_name=deepgoplus_cafa3_mfo \
  save_model.enabled=true \
  save_model.save_local=true \
  save_model.push_to_hub=true \
  save_model.repo_id=your-org/profuse-deepgoplus-cafa3-mfo \
  save_model.private=true \
  save_model.token=${HF_TOKEN}
```

### D) Baselines

CLI baseline (single command):

```bash
profuse train-baseline mmseqs2 --dataset data/benchmarks/cafa5 --output predictions/mmseqs2 --aspect MFO
```

Hydra baseline:

```bash
python -m profuse.baseline \
  mode=train_eval \
  baseline.baseline_type=diamond \
  dataset.dataset_name=cafa3 \
  dataset.aspect=MFO \
  exp_name=diamond_cafa3_mfo
```

Push baseline artifacts to HF Hub:

```bash
python -m profuse.baseline \
  mode=train_eval \
  baseline=mmseqs2 \
  dataset.dataset_name=cafa5 \
  dataset.aspect=MFO \
  baseline.push_to_hub=true \
  baseline.hub_repo_id=your-org/profuse-cafa5-mfo-mmseqs2 \
  baseline.hub_private=true \
  baseline.hub_token=${HF_TOKEN}
```

Load baseline artifacts from HF Hub for inference:

```bash
python -m profuse.baseline \
  mode=inference \
  baseline=mmseqs2 \
  baseline.load_from_hub=true \
  baseline.hub_repo_id=your-org/profuse-cafa5-mfo-mmseqs2 \
  dataset.fasta_path=data/queries.fasta \
  output_dir=predictions/mmseqs2_hf
```

Load a neural model from HF Hub at inference time:

```bash
python -m profuse.inference \
  inference.model_source=hf \
  inference.hf_repo_id=your-org/profuse-deepgoplus-cafa3-mfo \
  inference.source=fasta \
  inference.fasta_path=data/queries.fasta \
  inference.output_csv=predictions_hf.csv
```

## 4. Evaluate and benchmark

Evaluate against local ground truth:

```bash
profuse evaluate data/benchmarks/cafa5/dataset.json predictions/predictions.csv --save-dir results/eval
```

Benchmark-aware evaluation (auto benchmark resources):

```bash
profuse benchmark run cafa5 predictions/predictions.csv --split test --save-dir results/cafa5
```

Inspect benchmarks:

```bash
profuse benchmark list
profuse benchmark show cafa5
```

## 5. Ensemble predictions

```bash
python -m profuse.ensemble \
  ensemble_members=cafa3_deepgoplus_diamond_mfo \
  dataset=cafa3 \
  dataset.aspect=MFO \
  exp_name=deepgoplus_diamond_ensemble
```

## Configuration Layout

- `profuse/conf/`: reusable defaults (`train`, `baseline`, `dataset_creation`, `split_creation`, component groups)
- `experiments/configs/`: experiment-specific datasets/models/pipelines/splits/ensemble members
- `experiments/scripts/`: shell wrappers for repeated train+benchmark runs

See [experiments/README.md](experiments/README.md) for one experiment end to end and how to run your own,
[experiments/paper_reproduction.md](experiments/paper_reproduction.md) for the commands behind the paper's results, and
[experiments/configs/README.md](experiments/configs/README.md) and [experiments/scripts/README.md](experiments/scripts/README.md)
for the configs and scripts.

## Documentation

Main docs live under `docs/source/`.

Start with:
- `docs/source/installation.md`
- `docs/source/quickstart.md`
- `docs/source/tutorials/embedding_creation.md`
- `docs/source/tutorials/index.md`

## Citation

If you use profuse, please cite the project and accompanying publication when available.

## License

MIT License. See [LICENSE](LICENSE).
