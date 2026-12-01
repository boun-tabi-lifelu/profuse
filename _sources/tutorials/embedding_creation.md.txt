# Embedding Creation

`profuse embed` computes protein- or residue-level embeddings and can publish them to the Hugging Face Hub.

```bash
profuse embed
```

## Outputs

Depending on the config, profuse writes:
- `shard_*.pt` files (embedding shards)
- `manifest.json` (metadata + shard list)
- `index.json` (protein-to-shard index)
- `embeddings.parquet` (protein-level row dataset)

## 1) Protein-level embeddings

The default `embed_protein` config (pooling enabled):

```bash
profuse embed \
  dataset=profuse-cafa5 \
  encoder=esm1b \
  pooling=mean \
  +embed_protein=profuse_cafa5_esm1b
```

Equivalent explicit overrides:

```bash
profuse embed \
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
- `embed_protein` uses the throughput-oriented (standard) loader profile by default
- protein archives can include both shard files and `embeddings.parquet`

## 1.1) Protein storage

- Archival format: `shard_*.pt` + `manifest.json` + `index.json`
- Optional interchange format: `embeddings.parquet` for protein-level row data
- Training/runtime format: `backend=in_memory` or `backend=memmap`

`profuse.embed_protein` writes the archival files. For protein-level embeddings it can also write `embeddings.parquet`, which can be pushed to the Hub as a row dataset.

Training backends:
- `backend=in_memory`: for when the full pooled embedding table fits in host RAM
- `backend=memmap`: for large protein archives or limited host RAM; avoids duplicating a large in-memory table across worker processes

Path semantics for protein-level loading:
- `local_dir`: the archival directory to read
- `hf_repo_id`: remote source, used instead of `local_dir`
- `cache_dir`: only for `backend=memmap`; a derived local cache that can be deleted and rebuilt

## 2) Residue-level embeddings

Use the `embed_residue` config (pooling disabled):

```bash
profuse embed \
  --config-name embed_residue \
  dataset=profuse-cafa5 \
  encoder=esm1b \
  pooling=none \
  +embed_residue=profuse_cafa5_esm1b
```

Notes:
- residue-level output is ragged (`[L_i, D]` per protein)
- `embedding.write_parquet=true` is not supported for residue-level embeddings
- `embed_residue` uses `dataset.loader_profile=low_ram` by default
- `embedding.shard_size=64` is the low-RAM default for residue export; a larger value gives fewer shard files and a larger in-flight buffer

## 2.1) Residue storage

Residue embeddings are ragged and large; the suitable storage layout depends on the training pattern.

- `shard`: archival source of truth, written by `profuse.embed_protein`. Used for long-term storage and Hub upload, not for high-throughput training.
- `pt_files`: one tensor file per protein. For shuffled training with many DataLoader workers on fast local/shared storage. It preserves per-epoch protein reshuffling, but creates many files and depends on filesystem metadata performance.
- `hdf5`: compact single-file layout. For conversion, inspection and moderate-throughput runs. Fully shuffled batches become random reads into one large file.
- `lmdb`: single key-value database. One deployment artifact with random per-protein lookup and worker-safe reads. Build time and disk space are higher than for `pt_files`.
- `memmap`: contiguous local array plus index. For relatively local reads or as a rebuildable cache. Fully shuffled residue training may be random-I/O bound.
- prebatched cache: serialized ready-to-use batches. Training skips per-step embedding reads and padding, so it is the fastest option when batch size and composition are fixed. Proteins do not reshuffle across batches unless the cache is rebuilt or multiple cached epochs are kept.

For residue-attention models, start with `pt_files` and a high `num_workers`; move to the prebatched cache only when input preparation still dominates and fixed batch composition is acceptable.

## 3) Hugging Face Hub upload

Set the upload flags in the config or on the command line:

```bash
profuse embed \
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
- uploads shard files + `manifest.json` + `index.json`
- for protein-level embeddings with parquet: pushes the parquet dataset split (`train`)
- otherwise: pushes a small manifest dataset row with shard metadata

`embedding.repo_id` and `embedding.private` are accepted as aliases of `embedding.hf_repo_id` and `embedding.hf_private`.

## 4) Using generated embeddings in training

Point a precomputed feature config at the protein embedding archive. For protein-level embeddings, use `backend: in_memory` with `local_dir`:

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

Then train a model that uses `PrecomputedProteinEncoder` (for example `model=esm_precomputed`).

If the protein archive does not fit in RAM, use `backend: memmap` and keep the runtime cache separate from the archival directory:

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

For residue-level training with per-protein tensor files, convert an HDF5 store once and point the precomputed config at the generated store:

```bash
python scripts/convert_residue_hdf5_to_pt_files.py \
  --hdf5 data/embedding_store/profuse-cafa5-esm1b-residue-all-trimmed-hdf5/embeddings.h5 \
  --out-dir data/embedding_store/profuse-cafa5-esm1b-residue-all-trimmed-pt \
  --base-name embeddings
```

```yaml
precomputed_cfg:
  _target_: profuse.features.precomputed_config.PrecomputedEmbeddingConfig
  feature_key: esm1b
  level: residue
  backend: pt_files
  cache_dir: data/embedding_store/profuse-cafa5-esm1b-residue-all-trimmed-pt
  base_name: embeddings
```

Loader defaults in training:
- protein-precomputed models use the standard loader profile unless overridden
- `dataset.loader_profile=auto` resolves to `low_ram` for residue-precomputed models
- low-RAM means `num_workers=0`, `persistent_workers=false`, `prefetch_factor=null`
- `dataset.loader_profile=standard` gives more dataloader concurrency when host RAM allows

Typical high-throughput overrides for `pt_files`:

```bash
dataset.loader_profile=standard \
dataset.num_workers=16 \
dataset.persistent_workers=true \
dataset.prefetch_factor=4
```

`local_dir` / `hf_repo_id` select the protein embedding archive source. Residue training instead uses backend-specific local stores (`pt_files`, `hdf5`, `lmdb` or `memmap`).

## 5) Checking the output

1. `manifest.json` exists and has the correct `embedding_dim`.
2. The length of `index.json` matches the number of proteins.
3. The shard files listed in the manifest exist on disk.
4. After a Hub upload, the target repo contains the manifest, index and shards.
