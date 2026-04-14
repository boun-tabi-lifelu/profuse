import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

import hydra
import torch
import torch.multiprocessing as mp
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch.utils.data import DataLoader
from tqdm import tqdm

from profuse.data.modules.datamodule import ProteinDataModule
from profuse.data.modules.loader_defaults import resolve_loader_settings
from profuse.models.schema.inputs import BatchProteinInput
from profuse.models.schema.outputs import (
    BatchProteinEmbeddingOutput,
    BatchResidueEmbeddingOutput,
    ResidueEmbeddingOutput,
    ProteinEmbeddingOutput
)



logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Multiprocessing init (macOS)
# --------------------------------------------------------------------------- #

def init_mp() -> None:
    if sys.platform == "darwin":
        try:
            mp.set_start_method("spawn", force=True)
        except RuntimeError:
            # already set
            pass


def _create_datamodule(
    dataset_cfg: DictConfig,
    **dataset_overrides: Any,
) -> ProteinDataModule:
    """Build a datamodule from dataset config plus optional runtime overrides."""
    dataset_kwargs = {
        key: value for key, value in dataset_cfg.items()
        if not str(key).startswith("_")
    }
    ignored_keys = sorted(
        key for key in dataset_cfg.keys()
        if str(key).startswith("_")
    )
    if ignored_keys:
        logger.info("Ignoring dataset config metadata keys: %s", ignored_keys)
    if dataset_overrides:
        dataset_kwargs.update(dataset_overrides)
    return ProteinDataModule(**dataset_kwargs)


def _resolve_embedding_loader_config(
    dataset_cfg: DictConfig,
    *,
    device: str,
    level: str,
) -> Dict[str, Any]:
    requested_profile = str(dataset_cfg.get("loader_profile", "auto")).lower()
    resolved_profile = requested_profile
    if requested_profile == "auto":
        resolved_profile = "low_ram" if level == "residue" else "standard"

    resolved_loader_cfg = resolve_loader_settings(
        loader_profile=resolved_profile,
        num_workers=dataset_cfg.get("num_workers", None),
        pin_memory=dataset_cfg.get("pin_memory", None),
        persistent_workers=dataset_cfg.get("persistent_workers", None),
        prefetch_factor=dataset_cfg.get("prefetch_factor", None),
        accelerator=device,
    )

    logger.info(
        "Resolved embedding loader profile '%s' for level='%s': num_workers=%s, "
        "pin_memory=%s, persistent_workers=%s, prefetch_factor=%s",
        resolved_loader_cfg["loader_profile"],
        level,
        resolved_loader_cfg["num_workers"],
        resolved_loader_cfg["pin_memory"],
        resolved_loader_cfg["persistent_workers"],
        resolved_loader_cfg["prefetch_factor"],
    )
    return resolved_loader_cfg


# --------------------------------------------------------------------------- #
# Encoding helpers
# --------------------------------------------------------------------------- #

def _encode_batch(
    protein_encoder: torch.nn.Module,
    pooling: torch.nn.Module | None,
    batch: BatchProteinInput,
    level: str,
) -> BatchProteinEmbeddingOutput | BatchResidueEmbeddingOutput:
    """
    Run encoder (+ optional pooling) on a BatchProteinInput and return embeddings
    at the requested level.

    level: "protein" or "residue"
    """
    protein_repr = protein_encoder(batch)
    if isinstance(protein_repr, ResidueEmbeddingOutput):
        embeddings = protein_repr.embeddings
        if isinstance(embeddings, torch.Tensor) and embeddings.ndim == 2:
            # Single protein residue embeddings (L, D) -> batched (1, L, D)
            embeddings = embeddings.unsqueeze(0)

        protein_repr = BatchResidueEmbeddingOutput(
            embeddings=embeddings,
            sources=protein_repr.sources,
        )
    elif isinstance(protein_repr, ProteinEmbeddingOutput):
        protein_repr = BatchProteinEmbeddingOutput(
            embeddings=protein_repr.embeddings,
        )
    if isinstance(protein_repr, BatchResidueEmbeddingOutput):
        if level == "residue":
            return protein_repr
        if level == "protein":
            if pooling is None:
                raise ValueError(
                    "Requested protein-level embeddings from a residue-level encoder, "
                    "but no pooling was provided."
                )
            pooled = pooling(protein_repr)
            if not isinstance(pooled, BatchProteinEmbeddingOutput):
                raise TypeError(
                    f"Pooling must return BatchProteinEmbeddingOutput, got {type(pooled)}"
                )
            return pooled
        raise ValueError(f"Unknown level '{level}', expected 'protein' or 'residue'.")

    if isinstance(protein_repr, BatchProteinEmbeddingOutput):
        if level == "residue":
            raise ValueError(
                "Requested residue-level embeddings, but encoder returns "
                "BatchProteinEmbeddingOutput (no residue-level available)."
            )
        return protein_repr

    raise TypeError(
        "protein_encoder must return BatchResidueEmbeddingOutput or "
        f"BatchProteinEmbeddingOutput, got {type(protein_repr)}"
    )


def _iter_encode_loader(
    protein_encoder: torch.nn.Module,
    pooling: torch.nn.Module | None,
    loader: DataLoader,
    device: str,
    level: str,
) -> Iterator[Tuple[List[str], List[torch.Tensor]]]:
    """
    Streaming version of the encoding loop.

    Yields per-batch (protein_ids, embeddings):

      - protein_ids: List[str] of length B
      - embeddings:  List[Tensor]
          * protein-level: Tensor[D] per protein
          * residue-level: Tensor[L_i, D] per protein
    """
    protein_encoder.eval()
    protein_encoder.to(device)
    if pooling is not None:
        pooling.to(device)

    with torch.no_grad():
        for batch in tqdm(loader):
            if not isinstance(batch, BatchProteinInput):
                raise TypeError(
                    f"Expected BatchProteinInput from DataLoader.collate_fn, got {type(batch)}"
                )

            emb_out = _encode_batch(
                protein_encoder=protein_encoder,
                pooling=pooling,
                batch=batch,
                level=level,
            )

            emb = emb_out.embeddings
            batch_ids: List[str] = []
            batch_embs: List[torch.Tensor] = []

            if isinstance(emb, torch.Tensor):
                # Typically protein-level: (B, D)
                emb_cpu = emb.detach().cpu()
                for pid, e in zip(batch.protein_ids, emb_cpu):
                    batch_ids.append(pid)
                    batch_embs.append(e)
            else:
                # Ragged list-of-tensors (e.g. residue-level: [L_i, D])
                for pid, e in zip(batch.protein_ids, emb):
                    batch_ids.append(pid)
                    batch_embs.append(e.detach().cpu())

            yield batch_ids, batch_embs


# --------------------------------------------------------------------------- #
# Parquet export (protein-level only)
# --------------------------------------------------------------------------- #

def _export_parquet(
    *,
    output_dir: Path,
    shard_paths: List[str],
    parquet_filename: str = "embeddings.parquet",
    id_column: str = "protein_id",
    embedding_column: str = "embedding",
) -> Path:
    """
    Build a row dataset from protein-level shards and write to a parquet file.

    Expects shards of the form:
        {
          "ids": List[str],
          "embeddings": Tensor[N, D] or List[Tensor[D]]
        }

    Produces parquet with columns:
        id_column       -> List[str]
        embedding_column -> List[List[float]]  (1D embeddings)
    """
    try:
        from datasets import Dataset
    except ImportError as exc:
        raise RuntimeError(
            "write_parquet=True requires the `datasets` library to be installed."
        ) from exc

    all_ids: List[str] = []
    all_embs: List[List[float]] = []

    for rel in shard_paths:
        shard_path = output_dir / rel
        shard = torch.load(shard_path, map_location="cpu")

        ids = shard.get("ids")
        embs = shard.get("embeddings")

        if ids is None or embs is None:
            raise ValueError(
                f"Shard {shard_path} must contain 'ids' and 'embeddings' keys."
            )

        if isinstance(embs, torch.Tensor):
            # (N, D)
            if embs.ndim != 2:
                raise ValueError(
                    f"Shard {shard_path}: expected 2D tensor embeddings, got {tuple(embs.shape)}"
                )
            embs_np = embs.numpy()
            for pid, row in zip(ids, embs_np):
                all_ids.append(str(pid))
                all_embs.append(row.astype("float32").tolist())
        else:
            # list-of-1D tensors / arrays
            if len(ids) != len(embs):
                raise ValueError(
                    f"Shard {shard_path}: mismatch between ids ({len(ids)}) and "
                    f"embeddings ({len(embs)})"
                )
            for pid, e in zip(ids, embs):
                e = torch.as_tensor(e, dtype=torch.float32)
                if e.ndim != 1:
                    raise ValueError(
                        f"Shard {shard_path}: expected 1D embedding for id={pid}, "
                        f"got shape={tuple(e.shape)}"
                    )
                all_ids.append(str(pid))
                all_embs.append(e.numpy().tolist())

    if not all_ids:
        raise ValueError("No protein-level embeddings found when exporting parquet.")

    ds = Dataset.from_dict(
        {
            id_column: all_ids,
            embedding_column: all_embs,
        }
    )

    parquet_path = output_dir / parquet_filename
    ds.to_parquet(str(parquet_path))
    logger.info(
        "Wrote protein-level parquet dataset with %d rows to %s",
        len(all_ids),
        parquet_path,
    )
    return parquet_path


# --------------------------------------------------------------------------- #
# Hub push helper
# --------------------------------------------------------------------------- #

def _push_to_hub_from_local(
    *,
    output_dir: Path,
    shard_paths: List[str],
    model_name: str,
    level: str,
    embed_cfg: DictConfig,
    parquet_path: Path | None = None,
) -> None:
    """
    Push generated artifacts to the Hugging Face Hub.

    Always uploads:
      - manifest.json (if present)
      - index.json (if present)
      - shard .pt files

    Then:
      - If parquet_path is provided and exists (protein-level):
            -> push a row dataset from that parquet (split="train")
      - Else:
            -> push a tiny "manifest dataset" with a single train row:
                   {"shards": [...], "model_name": "...", "level": "..."}
    """
    # Support both current (`hf_*`) and legacy (`repo_id` / `private`) keys.
    repo_id: str | None = embed_cfg.get("hf_repo_id", embed_cfg.get("repo_id", None))
    if not repo_id:
        raise ValueError(
            "embedding.push_to_hub=True requires embedding.hf_repo_id "
            "(or legacy embedding.repo_id) to be set."
        )

    repo_type: str = embed_cfg.get("hf_repo_type", embed_cfg.get("repo_type", "dataset"))
    private: bool = bool(embed_cfg.get("hf_private", embed_cfg.get("private", False)))
    token: str | None = embed_cfg.get("hf_token", embed_cfg.get("token", None))

    try:
        from datasets import Dataset, DatasetDict, load_dataset
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise RuntimeError(
            "push_to_hub requested but `datasets` and `huggingface_hub` "
            "are not installed."
        ) from exc

    api = HfApi(token=token)
    api.create_repo(
        repo_id=repo_id,
        repo_type=repo_type,
        private=private,
        exist_ok=True,
    )

    # Upload raw files: manifest.json, index.json, shards
    manifest_path = output_dir / "manifest.json"
    index_path = output_dir / "index.json"

    files_to_upload: List[Tuple[Path, str]] = []
    if manifest_path.exists():
        files_to_upload.append((manifest_path, "manifest.json"))
    if index_path.exists():
        files_to_upload.append((index_path, "index.json"))

    for rel in shard_paths:
        local_path = output_dir / rel
        files_to_upload.append((local_path, rel))

    for local_path, path_in_repo in files_to_upload:
        api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=path_in_repo,
            repo_id=repo_id,
            repo_type=repo_type,
        )
    logger.info("Uploaded %d files to hub repo %s", len(files_to_upload), repo_id)

    # Dataset push:
    if parquet_path is not None and parquet_path.exists() and level == "protein":
        # Proper row dataset from parquet
        logger.info("Pushing protein-level parquet dataset to Hub from %s", parquet_path)
        ds_dict = load_dataset(
            "parquet",
            data_files={"train": str(parquet_path)},
        )
        ds_dict.push_to_hub(repo_id=repo_id, private=private, token=token)
        logger.info("Pushed parquet dataset to hub: %s (split='train')", repo_id)
    else:
        # Fallback: tiny manifest dataset
        logger.info(
            "No parquet dataset found or non-protein level; "
            "pushing tiny manifest dataset instead."
        )
        ds = Dataset.from_dict(
            {
                "shards": [shard_paths],
                "model_name": [model_name],
                "level": [level],
            }
        )
        DatasetDict({"train": ds}).push_to_hub(
            repo_id=repo_id,
            private=private,
            token=token,
        )
        logger.info("Pushed manifest dataset to hub: %s (split='train')", repo_id)


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #

@hydra.main(config_path="conf", config_name="embed_protein", version_base="1.1")
def main(cfg: DictConfig) -> None:
    """
    Generic embedding-generation script (streaming).

    Key config sections:

    encoder:
      _target_: profuse.models.encoders.sequence.esm.ESMProteinEncoder
      ...

    pooling:
      _target_: profuse.models.pooling.mean.MeanPooling
      # optional; only used when encoder returns residue-level

    dataset:
      # same as training datamodule
      ...

    embedding:
      level: "protein" or "residue"
      output_dir: "embeddings/esm2_650m_all"
      shard_size: 10000
      model_name: "esm2_650m_all"
      include_splits: ["train", "val", "test"]
      write_shards: true
      write_manifest: true
      write_index: true
      write_parquet: true       # <= only for level="protein"

      # Optional: HF Hub integration
      push_to_hub: false
      hf_repo_id: "your-org/profuse-embeddings-esm2-650m-all"
      hf_repo_type: "dataset"
      hf_private: false
      hf_token: null  # or rely on HF_TOKEN env var
    """
    logger.info("Hydra config:\n%s", cfg)

    device = cfg.get("device", "cpu")
    embed_cfg = cfg.embedding
    level: str = embed_cfg.get("level", "protein")
    loader_overrides = _resolve_embedding_loader_config(
        cfg.dataset,
        device=device,
        level=level,
    )

    # ------------------------ Instantiate model + DM ------------------------ #
    protein_encoder = instantiate(cfg.encoder)
    pooling = instantiate(cfg.pooling) if "pooling" in cfg and cfg.pooling is not None else None

    logger.info("Using protein encoder: %s", protein_encoder.__class__.__name__)
    if pooling is not None:
        logger.info("Using pooling module: %s", pooling.__class__.__name__)
    else:
        logger.info("No pooling module provided.")

    dm = _create_datamodule(
        cfg.dataset,
        device=device,
        **loader_overrides,
    )
    dm.setup(stage=None)

    split_names: List[str] = embed_cfg.get("include_splits", ["train", "val", "test"])
    model_name: str = embed_cfg.get("model_name", "unknown_encoder")
    shard_size: int = int(embed_cfg.get("shard_size", 10000))
    output_dir = Path(embed_cfg.get("output_dir", "embeddings"))
    output_dir.mkdir(parents=True, exist_ok=True)

    write_shards: bool = bool(embed_cfg.get("write_shards", True))
    write_manifest: bool = bool(embed_cfg.get("write_manifest", True))
    write_index: bool = bool(embed_cfg.get("write_index", True))
    write_parquet: bool = bool(embed_cfg.get("write_parquet", level == "protein"))
    push_to_hub: bool = bool(embed_cfg.get("push_to_hub", False))

    logger.info(
        "Embedding config: level=%s, model_name=%s, shard_size=%d, output_dir=%s",
        level,
        model_name,
        shard_size,
        output_dir,
    )
    logger.info(
        "Outputs: shards=%s, manifest=%s, index=%s, parquet=%s, push_to_hub=%s",
        write_shards,
        write_manifest,
        write_index,
        write_parquet,
        push_to_hub,
    )

    split_to_loader = {
        "train": dm.train_dataloader,
        "val": dm.val_dataloader,
        "test": dm.test_dataloader,
    }

    logger.info("Generating embeddings at level='%s' for splits=%s", level, split_names)

    # ------------------------ Streaming shard buffers ------------------------ #
    current_ids: List[str] = []
    current_embs: List[torch.Tensor] = []
    shard_paths: List[str] = []
    shard_idx: int = 0

    # For manifest: embedding_dim (works for both protein and residue)
    inferred_embedding_dim: int | None = embed_cfg.get("embedding_dim", None)

    # Each entry: {"id": str, "shard": str, "local_idx": int}
    index_entries: List[Dict[str, Any]] = []

    def infer_embedding_dim_if_needed(batch_embs: List[torch.Tensor]) -> None:
        nonlocal inferred_embedding_dim
        if inferred_embedding_dim is not None:
            return
        for e in batch_embs:
            if not isinstance(e, torch.Tensor):
                continue
            if e.dim() == 1:
                inferred_embedding_dim = int(e.size(0))
                logger.info("Inferred embedding_dim=%d from 1D embeddings", inferred_embedding_dim)
                return
            if e.dim() == 2:
                inferred_embedding_dim = int(e.size(-1))
                logger.info("Inferred embedding_dim=%d from 2D embeddings", inferred_embedding_dim)
                return

    def flush_shard(ids: List[str], embs: List[torch.Tensor]) -> None:
        nonlocal shard_idx, shard_paths, index_entries

        if not ids:
            return

        # Protein-level: all 1D → stack; residue-level: keep list-of-2D tensors
        if embs and all(isinstance(e, torch.Tensor) and e.dim() == 1 for e in embs):
            emb_payload: Any = torch.stack(embs, dim=0)  # (B, D)
        else:
            emb_payload = embs  # ragged residue-level [Tensor[L_i, D], ...]

        shard_fname = f"shard_{shard_idx:03d}.pt"
        shard_path = output_dir / shard_fname

        # 'ids' + 'embeddings' is compatible with both residue store and
        # BaseEmbeddingStore.collect_dense_embeddings (via 'ids' fallback).
        torch.save(
            {
                "ids": ids,
                "embeddings": emb_payload,
                "model_name": model_name,
                "level": level,
            },
            shard_path,
        )

        shard_paths.append(str(shard_path.relative_to(output_dir)))

        # Per-protein index entries for this shard
        for local_idx, pid in enumerate(ids):
            index_entries.append(
                {
                    "id": pid,
                    "shard": shard_fname,
                    "local_idx": int(local_idx),
                }
            )

        logger.info(
            "Saved shard %d with %d embeddings to %s",
            shard_idx,
            len(ids),
            shard_path,
        )
        shard_idx += 1

    # ------------------------ Iterate over splits, stream & shard ------------------------ #
    for split in split_names:
        if split not in split_to_loader:
            raise ValueError(
                f"Unknown split '{split}', expected one of {list(split_to_loader.keys())}"
            )
        logger.info("Processing split '%s'...", split)
        dl = split_to_loader[split]()
        logger.info(" (%d batches approx.)", len(dl))

        for batch_ids, batch_embs in _iter_encode_loader(
            protein_encoder=protein_encoder,
            pooling=pooling,
            loader=dl,
            device=device,
            level=level,
        ):
            infer_embedding_dim_if_needed(batch_embs)

            current_ids.extend(batch_ids)
            current_embs.extend(batch_embs)

            # While we have at least one full shard, flush it
            while len(current_ids) >= shard_size:
                shard_ids = current_ids[:shard_size]
                shard_embs = current_embs[:shard_size]

                flush_shard(shard_ids, shard_embs)

                # Keep leftovers in buffers
                current_ids = current_ids[shard_size:]
                current_embs = current_embs[shard_size:]

    # Flush leftovers
    if current_ids:
        flush_shard(current_ids, current_embs)
        current_ids, current_embs = [], []

    logger.info("Done streaming. Total shards: %d", shard_idx)

    # ------------------------ Manifest ------------------------ #
    manifest_path = output_dir / "manifest.json"

    if write_shards and write_manifest:
        if inferred_embedding_dim is None:
            raise ValueError(
                "Could not infer embedding_dim automatically; "
                "please set embedding.embedding_dim in config."
            )

        manifest: Dict[str, Any] = {
            "model_name": model_name,
            "embedding_dim": int(inferred_embedding_dim),
            "level": level,
            "shards": shard_paths,
        }

        with manifest_path.open("w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        logger.info("Wrote manifest to %s", manifest_path)
    else:
        logger.info("Skipping manifest because write_shards or write_manifest is False")

    # ------------------------ Per-protein index ------------------------ #
    index_path = output_dir / "index.json"

    if write_shards and write_index:
        with index_path.open("w", encoding="utf-8") as f:
            json.dump(index_entries, f, indent=2)
        logger.info("Wrote per-protein index with %d entries to %s", len(index_entries), index_path)
    else:
        logger.info("Skipping index because write_shards or write_index is False")

    # ------------------------ Parquet export ------------------------ #
    parquet_path: Path | None = None
    if write_parquet:
        if level == "residue":
            raise NotImplementedError(
                "write_parquet=True is not supported for level='residue' embeddings."
            )
        parquet_path = _export_parquet(
            output_dir=output_dir,
            shard_paths=shard_paths,
            parquet_filename="embeddings.parquet",
            id_column="protein_id",
            embedding_column="embedding",
        )

    # ------------------------ Unsupported: memmap here ------------------------ #
    if embed_cfg.get("write_memmap", False):
        raise NotImplementedError(
            "embed_protein.py (streaming version) does not build memmaps directly.\n"
            "Use MemmapEmbeddingStore.build_from_dataset / build_from_archive "
            "on the generated shards or parquet instead."
        )

    # ------------------------ Push to HF Hub (optional) ------------------------ #
    if push_to_hub:
        if not write_shards or not write_manifest:
            raise ValueError(
                "push_to_hub=True requires write_shards=True and write_manifest=True."
            )
        _push_to_hub_from_local(
            output_dir=output_dir,
            shard_paths=shard_paths,
            model_name=model_name,
            level=level,
            embed_cfg=embed_cfg,
            parquet_path=parquet_path,
        )
    else:
        logger.info("push_to_hub=False; skipping hub upload.")


if __name__ == "__main__":
    init_mp()
    from profuse.utils.hydra_plugins import register_experiments_searchpath
    register_experiments_searchpath()
    main()
