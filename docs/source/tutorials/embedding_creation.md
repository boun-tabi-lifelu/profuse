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

Point a precomputed feature config to your manifest:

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
      manifest_path: data/embeddings/profuse-cafa5-esm1b-all/manifest.json
      cache_dir: data/embeddings/profuse-cafa5-esm1b-all
      build_if_missing: false
```

Then train with a model using `PrecomputedProteinEncoder` (for example `model=esm_precomputed`).

## 5) Quick validation checklist

1. `manifest.json` exists and has correct `embedding_dim`.
2. `index.json` length matches number of proteins.
3. Shard files listed in manifest exist on disk.
4. For Hub upload, target repo contains manifest/index/shards.
