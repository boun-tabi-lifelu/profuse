# Embedding Creation Tutorial

This tutorial covers protein/residue embedding generation and Hugging Face Hub publishing.

Entry point:

```bash
python -m profuse.embed_protein
```

## What gets generated

Depending on config, ProFuSE writes:
- `shard_*.pt` files (embedding shards)
- `manifest.json` (metadata + shard list)
- `index.json` (protein-to-shard index)
- `embeddings.parquet` (protein-level row dataset)

## 1) Protein-level embeddings

Use the default `embed_protein` config (pooling enabled):

```bash
python -m profuse.embed_protein \
  dataset=profuse-cafa5 \
  encoder=esm1b \
  pooling=mean \
  +embed_protein=profuse_cafa5_esm1b
```

Equivalent explicit overrides:

```bash
python -m profuse.embed_protein \
  dataset=profuse-cafa5 \
  encoder=esm1b \
  pooling=mean \
  embedding.level=protein \
  embedding.output_dir=data/embeddings/profuse-cafa5-esm1b-all \
  embedding.write_shards=true \
  embedding.write_manifest=true \
  embedding.write_index=true \
  embedding.write_parquet=true
```

Notes:
- protein-level output is dense (`[D]` per protein)
- `embed_protein` keeps the throughput-oriented loader profile by default
- protein archives can include both shard files and `embeddings.parquet`

## 1.1) Protein storage strategy

Use two different layouts for two different jobs:

- Archival/shareable format: `shard_*.pt` + `manifest.json` + `index.json`
- Optional interchange format: `embeddings.parquet` for protein-level row data
- Training/runtime format: either `backend=in_memory` or `backend=memmap`

The embedding-generation command writes the archival files. For protein-level
embeddings, `embeddings.parquet` is also useful because it is compact, portable,
and can be pushed to the Hub as a standard row dataset.

Training recommendations:
- `backend=in_memory`: simplest and fastest when the full pooled embedding table
  comfortably fits in host RAM
- `backend=memmap`: preferred when the protein archive is large, host RAM is
  tight, or you want to avoid duplicating a large in-memory table across worker
  processes

Path semantics for protein-level loading:
- `local_dir`: points at the archival directory you want to consume
- `hf_repo_id`: alternative remote source instead of `local_dir`
- `cache_dir`: only needed for `backend=memmap`; this is a derived local cache
  that can be deleted and rebuilt

## 2) Residue-level embeddings

Use `embed_residue` config name (pooling disabled):

```bash
python -m profuse.embed_protein \
  --config-name embed_residue \
  dataset=profuse-cafa5 \
  encoder=esm1b \
  pooling=none \
  +embed_residue=profuse_cafa5_esm1b
```

Notes:
- residue-level output is ragged (`[L_i, D]` per protein)
- `embedding.write_parquet=true` is not supported for residue-level embeddings
- `embed_residue` now defaults to `dataset.loader_profile=low_ram`
- `embedding.shard_size=64` is the low-RAM default for residue export; raise it
  only if you want fewer shard files and can afford a larger in-flight buffer

## 2.1) Residue storage strategy

Use two different layouts for two different jobs:

- Archival/shareable format: `shard_*.pt` + `manifest.json` + `index.json`
- Training/runtime format: `backend=memmap` with a local `cache_dir`

The shard layout is what `profuse.embed_protein` writes and what you should keep
for long-term storage, sharing, or Hub upload. The memmap cache is derived from
those shards and is meant for local training only; it can be deleted and rebuilt
without losing the source embeddings.

Other residue backends still exist:
- `hdf5`: workable, but not the default recommendation for multi-epoch training
- `lmdb`: useful when you specifically want an LMDB deployment
- `shard`: archival/runtime compatibility only, not recommended for training

## 3) Hugging Face Hub upload

Set upload flags in config or via CLI:

```bash
python -m profuse.embed_protein \
  dataset=profuse-cafa5 \
  encoder=esm1b \
  pooling=mean \
  embedding.level=protein \
  embedding.output_dir=data/embeddings/profuse-cafa5-esm1b-all \
  embedding.push_to_hub=true \
  embedding.hf_repo_id=your-org/profuse-embeddings-profuse-cafa5-esm1b-all \
  embedding.hf_repo_type=dataset \
  embedding.hf_private=true \
  embedding.hf_token=${HF_TOKEN}
```

Upload behavior:
- always uploads shard files + `manifest.json` + `index.json`
- for protein-level with parquet: pushes parquet dataset split (`train`)
- otherwise: pushes a small manifest dataset row with shard metadata

Legacy compatibility:
- `embedding.repo_id` and `embedding.private` are still accepted
- preferred keys are `embedding.hf_repo_id` and `embedding.hf_private`

## 4) Consume generated embeddings in training

Point a precomputed feature config at the protein embedding archive. For the
default protein case, use `backend: in_memory` with `local_dir`:

```yaml
featuriser:
  _target_: profuse.features.featurizer.ProteinFeaturizer
  cfg:
    _target_: profuse.features.featurizer.ProteinFeaturizerConfig
    mode: sequence
    precomputed_cfg:
      _target_: profuse.features.precomputed_config.PrecomputedEmbeddingConfig
      feature_key: esm1b
      level: protein
      backend: in_memory
      local_dir: data/embeddings/profuse-cafa5-esm1b-all
      build_if_missing: false
```

Then train with a model using `PrecomputedProteinEncoder` (for example `model=esm_precomputed`).

If the protein archive is too large to keep fully resident in RAM, switch to
`backend: memmap` and keep the runtime cache separate from the archival
directory:

```yaml
precomputed_cfg:
  _target_: profuse.features.precomputed_config.PrecomputedEmbeddingConfig
  feature_key: esm1b
  level: protein
  backend: memmap
  local_dir: data/embeddings/profuse-cafa5-esm1b-all
  cache_dir: data/embeddings/profuse-cafa5-esm1b-all/cache
  base_name: embeddings
  build_if_missing: true
  overwrite: false
```

Protein-level defaults:
- `backend=in_memory` is still the simplest default for pooled embeddings
- move to `backend=memmap` when RAM pressure becomes the bottleneck
- the archival directory is the source of truth; the memmap cache is disposable

For residue-level training, switch to `backend: memmap` and keep the runtime
cache separate from the archival directory:

```yaml
precomputed_cfg:
  _target_: profuse.features.precomputed_config.PrecomputedEmbeddingConfig
  feature_key: hf
  level: residue
  backend: memmap
  manifest_path: data/embeddings/profuse-cafa5-esm1b-residue-all/manifest.json
  cache_dir: data/embeddings/profuse-cafa5-esm1b-residue-all/cache
  base_name: embeddings
  build_if_missing: true
  overwrite: false
```

Training defaults:
- protein-precomputed models keep the standard loader profile unless you override it
- `dataset.loader_profile=auto` resolves to `low_ram` for residue-precomputed models
- low-RAM means `num_workers=0`, `persistent_workers=false`, `prefetch_factor=null`
- use `dataset.loader_profile=standard` only when host RAM is ample and you want
  more dataloader concurrency

`local_dir` / `hf_repo_id` select the protein embedding archive source. Residue
training instead uses `manifest_path` plus `cache_dir`.

## 5) Quick validation checklist

1. `manifest.json` exists and has correct `embedding_dim`.
2. `index.json` length matches number of proteins.
3. Shard files listed in manifest exist on disk.
4. For Hub upload, target repo contains manifest/index/shards.
