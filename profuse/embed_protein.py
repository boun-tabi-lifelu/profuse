import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple
import sys
import hydra
import torch.multiprocessing as mp
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from omegaconf import DictConfig
from hydra.utils import instantiate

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


def _encode_loader(
    protein_encoder: torch.nn.Module,
    pooling: torch.nn.Module | None,
    loader: DataLoader,
    device: str,
    level: str,
) -> Tuple[List[str], List[torch.Tensor]]:
    """
    Run encoder (+ optional pooling) over a DataLoader and return global lists
    of (protein_ids, embeddings).
    """
    all_ids: List[str] = []
    all_embs: List[torch.Tensor] = []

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

            # Move labels/structures/etc. to GPU if needed
            # BatchProteinInput is a dataclass, so you may need to ensure internal
            # tensors are already on the correct device in collate_fn; if they are
            # still on CPU, adjust collate_fn accordingly.
            emb_out = _encode_batch(
                protein_encoder=protein_encoder,
                pooling=pooling,
                batch=batch,
                level=level,
            )

            emb = emb_out.embeddings

            if isinstance(emb, torch.Tensor):
                # (B, d) or (num_residues_total, d) — but we expect (B, d) here
                emb = emb.detach().cpu()
                for pid, e in zip(batch.protein_ids, emb):
                    all_ids.append(pid)
                    all_embs.append(e)
            else:
                # List-of-tensors; keep them ragged
                for pid, e in zip(batch.protein_ids, emb):
                    all_ids.append(pid)
                    all_embs.append(e.detach().cpu())

    return all_ids, all_embs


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

    logger.info(
        "Embedding config: level=%s, model_name=%s, shard_size=%d, output_dir=%s",
        level,
        model_name,
        shard_size,
        output_dir,
    )

    split_to_loader = {
        "train": dm.train_dataloader,
        "val": dm.val_dataloader,
        "test": dm.test_dataloader,
    }

    all_ids: List[str] = []
    all_embs: List[torch.Tensor] = []

    logger.info("Generating embeddings at level='%s' for splits=%s", level, split_names)

    for split in split_names:
        if split not in split_to_loader:
            raise ValueError(
                f"Unknown split '{split}', expected one of {list(split_to_loader.keys())}"
            )
        logger.info("Processing split '%s'...", split)
        dl = split_to_loader[split]()
        logger.info(" (%d batches approx.)", len(dl))

        split_ids, split_embs = _encode_loader(
            protein_encoder=protein_encoder,
            pooling=pooling,
            loader=dl,
            device=device,
            level=level,
        )
        logger.info("Split '%s': %d embeddings", split, len(split_ids))

        all_ids.extend(split_ids)
        all_embs.extend(split_embs)

    logger.info("Total embeddings across splits: %d", len(all_ids))

    #  Shard + save for HF
    shard_paths: List[str] = []
    shard_idx = 0

    # root for relative paths in manifest
    # assume output_dir = "<repo_root>/embeddings"
    repo_root = output_dir # .parent

    for start in range(0, len(all_ids), shard_size):
        end = start + shard_size
        shard_ids = all_ids[start:end]
        shard_embs = all_embs[start:end]

        if shard_embs and all(isinstance(e, torch.Tensor) and e.dim() == 1 for e in shard_embs):
            emb_tensor = torch.stack(shard_embs, dim=0)
        else:
            emb_tensor = shard_embs  # ragged / residue-level

        shard_fname = f"{model_name}_shard_{shard_idx:03d}.pt"
        shard_path = output_dir / shard_fname

        torch.save(
            {
                "protein_ids": shard_ids,
                "embeddings": emb_tensor,
                "model_name": model_name,
                "level": level,
            },
            shard_path,
        )

        # manifest wants paths relative to repo root
        rel_path = shard_path.relative_to(repo_root)
        shard_paths.append(str(rel_path))

        logger.info(
            "Saved shard %d with %d embeddings to %s",
            shard_idx,
            len(shard_ids),
            shard_path,
        )
        shard_idx += 1

    logger.info("Done. Total shards: %d", shard_idx)

    #  Manifest for HF dataset builder
    manifest = {
        "model_name": model_name,
        "embedding_dim": embed_cfg.get("embedding_dim", None),  # or infer from first tensor
        "level": level,
        "shards": shard_paths,
    }

    if manifest["embedding_dim"] is None:
        # try to infer from first non-empty embedding
        for e in all_embs:
            if isinstance(e, torch.Tensor) and e.dim() == 1:
                manifest["embedding_dim"] = int(e.size(0))
                break
        if manifest["embedding_dim"] is None:
            raise ValueError("Could not infer embedding_dim automatically; please set embedding.embedding_dim in config.")

    manifest_path = output_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    logger.info("Wrote manifest to %s", manifest_path)

 
    # Optional: Save local memmap under cache dir (NOT pushed to HF)
    if embed_cfg.get("write_memmap", False):
        from profuse.features.precomputed_store import build_memmap_from_tensors

        cache_dir = Path(embed_cfg.memmap_cache_dir)        # e.g. "cache/esm2_650m"
        cache_dir.mkdir(parents=True, exist_ok=True)

        build_memmap_from_tensors(
            ids=all_ids,
            embs=all_embs,
            out_dir=cache_dir,
            base_name=embed_cfg.memmap_base_name,           # "embeddings"
            overwrite=embed_cfg.memmap_overwrite,
        )

    #  Optional: push to Hugging Face Hub
    if embed_cfg.get("push_to_hub", False):
        from huggingface_hub import HfApi, create_repo, upload_folder
        repo_id = embed_cfg.get("repo_id", None)
        if repo_id is None:
            raise ValueError("embedding.push_to_hub=True but embedding.repo_id is not set")

        private = bool(embed_cfg.get("private", False))
        token = embed_cfg.get("hf_token", None)  # or rely on HF_TOKEN env var

        api = HfApi(token=token)
        create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True, private=private)

        logger.info("Uploading folder %s to Hugging Face dataset repo %s", repo_root, repo_id)

        upload_folder(
            repo_id=repo_id,
            repo_type="dataset",
            folder_path=str(output_dir),
            path_in_repo=".",      # upload entire repo_root contents
            token=token,
        )

        logger.info("Push to hub complete for %s", repo_id)


if __name__ == "__main__":
    init_mp()
    main()
