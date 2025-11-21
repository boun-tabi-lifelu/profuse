import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple
import sys
import hydra
import shutil
import torch.multiprocessing as mp
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from omegaconf import DictConfig
from hydra.utils import instantiate
import numpy as np
from profuse.data.modules.datamodule import ProteinDataModule
from profuse.models.schema.inputs import BatchProteinInput
from profuse.models.schema.outputs import (
    BatchResidueEmbeddingOutput,
    BatchProteinEmbeddingOutput,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def init_mp():
    if sys.platform == "darwin":
        try:
            mp.set_start_method("spawn", force=True)
        except RuntimeError:
            pass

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
    # Forward through encoder (any BaseProteinEncoder)
    protein_repr = protein_encoder(batch)

    if isinstance(protein_repr, BatchResidueEmbeddingOutput):
        if level == "residue":
            return protein_repr
        elif level == "protein":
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
        else:
            raise ValueError(f"Unknown level '{level}', expected 'protein' or 'residue'.")

    elif isinstance(protein_repr, BatchProteinEmbeddingOutput):
        if level == "residue":
            raise ValueError(
                "Requested residue-level embeddings, but encoder returns "
                "BatchProteinEmbeddingOutput (no residue-level available)."
            )
        # Already protein-level
        return protein_repr

    else:
        raise TypeError(
            f"protein_encoder must return BatchResidueEmbeddingOutput or "
            f"BatchProteinEmbeddingOutput, got {type(protein_repr)}"
        )


from typing import Iterator

def _iter_encode_loader(
    protein_encoder: torch.nn.Module,
    pooling: torch.nn.Module | None,
    loader: DataLoader,
    device: str,
    level: str,
) -> Iterator[Tuple[List[str], List[torch.Tensor]]]:
    """
    Streaming version of the encoding loop.

    Yields per-batch (protein_ids, embeddings) instead of accumulating everything.

    - protein_ids: List[str] of length B
    - embeddings:  List[Tensor], each tensor is:
        * for protein-level: shape (d,)
        * for residue-level: shape (L_i, d)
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
                # Typical protein-level: (B, d)
                # or flattened residue-level: (N_res_total, d) + some indexing,
                # but here we assume (B, d) for protein-level.
                emb_cpu = emb.detach().cpu()
                for pid, e in zip(batch.protein_ids, emb_cpu):
                    batch_ids.append(pid)
                    batch_embs.append(e)
            else:
                # List-of-tensors (ragged, e.g. residue-level)
                for pid, e in zip(batch.protein_ids, emb):
                    batch_ids.append(pid)
                    batch_embs.append(e.detach().cpu())

            yield batch_ids, batch_embs



@hydra.main(config_path="conf", config_name="embed_protein", version_base="1.1")
def main(cfg: DictConfig) -> None:
    """
    Generic embedding-generation script.

    Expects config sections:

    encoder:
      _target_: profuse.models.encoders.sequence.esm.ESMProteinEncoder
      # ... encoder-specific args ...

    pooling:  # Optional, only used when encoder returns residue-level
      _target_: profuse.models.pooling.mean.MeanPooling
      # ...

    dataset:
      # same as your training config, used for ProteinDataModule
      source: ...
      format: ...
      aspect: ...
      dataset_name: ...
      download_if_missing: true
      transform_labels: true
      num_classes: 489
      report_stats: true
      dataset_type: "sequence"   # or "structure"
      batch_size: 16
      num_workers: 4
      pin_memory: true
      shuffle_train: false
      device: ${device}

    embedding:
      level: "protein"              # "protein" or "residue"
      output_dir: "embeddings/esm2_650m_all"
      shard_size: 10000
      model_name: "esm2_650m_all"   # used in filenames & metadata
      include_splits: ["train", "val", "test"]
      write_manifest: true

    device: "cuda" or "cpu"
    """

    logger.info("Hydra config:\n%s", cfg)

    device = cfg.get("device", "cpu")
    embed_cfg = cfg.embedding

    # Instantiate encoder + optional pooling
    protein_encoder = instantiate(cfg.encoder)
    pooling = instantiate(cfg.pooling) if "pooling" in cfg and cfg.pooling is not None else None
    logger.info("Using protein encoder: %s", protein_encoder.__class__.__name__)
    if pooling is not None:
        logger.info("Using pooling module: %s", pooling.__class__.__name__)
    else:
        logger.info("No pooling module provided.")
    #  DataModule

    dm = ProteinDataModule(**cfg.dataset)
    if getattr(dm, "device", None) is None:
        dm.device = device
    dm.setup(stage=None)

    split_names: List[str] = embed_cfg.get("include_splits", ["train", "val", "test"])
    level: str = embed_cfg.get("level", "protein")
    model_name: str = embed_cfg.get("model_name", "unknown_encoder")
    shard_size: int = int(embed_cfg.get("shard_size", 10000))
    output_dir = Path(embed_cfg.get("output_dir", "embeddings"))
    output_dir.mkdir(parents=True, exist_ok=True)

    # which formats to write
    write_shards: bool = bool(embed_cfg.get("write_shards", True))
    write_manifest: bool = bool(embed_cfg.get("write_manifest", True))
    write_parquet: bool = bool(embed_cfg.get("write_parquet", level == "protein"))

    logger.info(
        "Embedding config: level=%s, model_name=%s, shard_size=%d, output_dir=%s",
        level,
        model_name,
        shard_size,
        output_dir,
    )
    logger.info(
        "Output formats: shards=%s, parquet=%s",
        write_shards,
        write_parquet,
    )

    split_to_loader = {
        "train": dm.train_dataloader,
        "val": dm.val_dataloader,
        "test": dm.test_dataloader,
    }

    all_ids: List[str] = []
    all_embs: List[torch.Tensor] = []

    logger.info("Generating embeddings at level='%s' for splits=%s", level, split_names)

    # -------------------------------------------------------------
    # Streaming buffers for shards
    # -------------------------------------------------------------
    current_ids: List[str] = []
    current_embs: List[torch.Tensor] = []
    shard_paths: List[str] = []
    shard_idx: int = 0

    # We'll infer embedding_dim from the first 1D embedding we see
    inferred_embedding_dim: int | None = embed_cfg.get("embedding_dim", None)

    def flush_shard() -> None:
        nonlocal current_ids, current_embs, shard_idx, shard_paths
        if not current_ids:
            return  # nothing to write

        # For protein-level: expect 1D tensors; for residue-level: ragged list
        if current_embs and all(isinstance(e, torch.Tensor) and e.dim() == 1 for e in current_embs):
            emb_tensor = torch.stack(current_embs, dim=0)  # (B, d)
        else:
            # Ragged residue-level / graph-level: store as list
            emb_tensor = current_embs

        shard_fname = f"{model_name}_shard_{shard_idx:03d}.pt"
        shard_path = output_dir / shard_fname

        torch.save(
            {
                "protein_ids": current_ids,
                "embeddings": emb_tensor,
                "model_name": model_name,
                "level": level,
            },
            shard_path,
        )

        shard_paths.append(str(shard_path.relative_to(output_dir)))
        logger.info(
            "Saved shard %d with %d embeddings to %s",
            shard_idx,
            len(current_ids),
            shard_path,
        )

        shard_idx += 1
        # Clear buffers
        current_ids = []
        current_embs = []

    # -------------------------------------------------------------
    # Iterate over splits, stream batches, and flush shards
    # -------------------------------------------------------------
    split_to_loader = {
        "train": dm.train_dataloader,
        "val": dm.val_dataloader,
        "test": dm.test_dataloader,
    }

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
            # Infer embedding_dim from the first 1D embedding
            if inferred_embedding_dim is None:
                for e in batch_embs:
                    if isinstance(e, torch.Tensor) and e.dim() == 1:
                        inferred_embedding_dim = int(e.size(0))
                        logger.info("Inferred embedding_dim=%d", inferred_embedding_dim)
                        break

            current_ids.extend(batch_ids)
            current_embs.extend(batch_embs)

            # If we've accumulated >= shard_size embeddings, flush one shard
            while len(current_ids) >= shard_size:
                shard_ids = current_ids[:shard_size]
                shard_embs = current_embs[:shard_size]

                # Temporarily set buffers and flush
                tmp_ids, tmp_embs = current_ids, current_embs
                current_ids = shard_ids
                current_embs = shard_embs
                flush_shard()

                # Restore remaining examples back to buffers
                current_ids = tmp_ids[shard_size:]
                current_embs = tmp_embs[shard_size:]

    # Flush any remaining embeddings after all splits
    flush_shard()

    logger.info("Done. Total shards: %d", shard_idx)

    # -------------------------------------------------------------
    # Build manifest (no need to keep all embeddings in memory)
    # -------------------------------------------------------------
    manifest: Dict[str, Any] | None = None
    if write_shards:
        if inferred_embedding_dim is None:
            # If we still didn't infer, user must specify it in config
            raise ValueError(
                "Could not infer embedding_dim automatically; "
                "please set embedding.embedding_dim in config."
            )

        manifest = {
            "model_name": model_name,
            "embedding_dim": int(inferred_embedding_dim),
            "level": level,
            "shards": shard_paths,
        }

        manifest_path = output_dir / "manifest.json"
        with manifest_path.open("w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        logger.info("Wrote manifest to %s", manifest_path)
    else:
        logger.info("Skipping shards because write_shards=False")


    # -------------------------------------------------------------
    # Optional local memmap (for training)
    # -------------------------------------------------------------
    if embed_cfg.get("write_memmap", False):
        from profuse.features.precomputed_store import build_memmap_from_tensors

        cache_dir = Path(embed_cfg.memmap_cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)

        build_memmap_from_tensors(
            ids=all_ids,
            embs=all_embs,
            out_dir=cache_dir,
            base_name=embed_cfg.memmap_base_name,
            overwrite=embed_cfg.memmap_overwrite,
        )
        logger.info("Wrote local memmap store to %s", cache_dir)

    # -------------------------------------------------------------
    # Optional: Parquet + push to HF
    # -------------------------------------------------------------
    if embed_cfg.get("push_to_hub", False):
        from huggingface_hub import HfApi, create_repo, upload_folder
        from datasets import Dataset, Features, Value, Sequence

        # Write Parquet only if requested and embeddings are fixed-size (protein-level)
        if write_parquet:
            if level != "protein":
                raise NotImplementedError(
                    "Parquet export is only implemented for level='protein'. "
                    "Use shards+manifest for residue/graph-level embeddings."
                )

            records = []
            for pid, emb in zip(all_ids, all_embs):
                if not isinstance(emb, torch.Tensor):
                    emb = torch.as_tensor(emb, dtype=torch.float32)
                if emb.dim() != 1:
                    raise ValueError(
                        f"Parquet export expects 1D embeddings, got shape={tuple(emb.shape)} "
                        f"for protein_id={pid}"
                    )
                emb_np = emb.detach().cpu().numpy().astype("float32")
                records.append(
                    {
                        "protein_id": pid,
                        "embedding": emb_np,
                        "model": model_name,
                        "level": level,
                    }
                )

            features = Features(
                {
                    "protein_id": Value("string"),
                    "embedding": Sequence(Value("float32")),  # 1D vector
                    "model": Value("string"),
                    "level": Value("string"),
                }
            )

            ds = Dataset.from_list(records, features=features)
            out_parquet = output_dir / "protein_embeddings.parquet"
            ds.to_parquet(str(out_parquet))
            logger.info("Wrote Parquet dataset to %s", out_parquet)
        else:
            logger.info("write_parquet=False; only shards will be pushed.")

        repo_id = embed_cfg.get("repo_id", None)
        if repo_id is None:
            raise ValueError("embedding.push_to_hub=True but embedding.repo_id is not set")

        private = bool(embed_cfg.get("private", False))
        token = embed_cfg.get("hf_token", None)

        api = HfApi(token=token)
        create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True, private=private)

        logger.info("Uploading folder %s to Hugging Face dataset repo %s", output_dir, repo_id)

        upload_folder(
            repo_id=repo_id,
            repo_type="dataset",
            folder_path=str(output_dir),
            path_in_repo=".",
            token=token,
        )

        logger.info("Push to hub complete for %s", repo_id)


if __name__ == "__main__":
    init_mp()
    main()
