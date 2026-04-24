# profuse/features/embedding_archive.py
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch

from .precomputed_store import BaseEmbeddingStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EmbeddingArchiveSpec:
    """
    Location + HF metadata for a single embedding archive.

    Exactly one of `local_dir` or `hf_repo_id` must be set.
    """
    local_dir: Optional[Path] = None
    hf_repo_id: Optional[str] = None

    hf_config_name: Optional[str] = None
    hf_split: str = "train"
    hf_cache_dir: Optional[str] = None

    def validate(self) -> None:
        # XOR: one and only one of local_dir / hf_repo_id
        if (self.local_dir is None) == (self.hf_repo_id is None):
            raise ValueError(
                "EmbeddingArchiveSpec: exactly one of `local_dir` or `hf_repo_id` "
                "must be set."
            )


class EmbeddingArchive:
    """
    Canonical archive view for *protein-level* embeddings.

    It delegates all IO/schema details to `BaseEmbeddingStore.collect_dense_embeddings`.

    Supported formats (dense 1D embeddings):

    - HF dataset (dataset repo):
        * per-row: `<id_column>` + `<embedding_column>`, OR
        * single-row with 'shards' pointing to .pt shard files.

    - Local archive directory:
        * embeddings.parquet with `<id_column>` + `<embedding_column>`, OR
        * manifest.json with 'shards' listing .pt shard files.

    This class *only* describes:
      - where the archive lives (HF vs local),
      - which columns to treat as ids / embeddings,
      - optional id filtering.

    Actual data loading is centralized in BaseEmbeddingStore.collect_dense_embeddings.
    """

    def __init__(
        self,
        spec: EmbeddingArchiveSpec,
        *,
        id_column: str = "protein_id",
        embedding_column: str = "embedding",
    ) -> None:
        spec.validate()
        self.spec = spec
        self.id_column = id_column
        self.embedding_column = embedding_column

    # ---------------------- public API -------------------------------- #

    def load_all(
        self,
        filter_ids: Optional[Sequence[str]] = None,
    ) -> Tuple[List[str], List[torch.Tensor]]:
        """
        Load all (or a filtered subset of) embeddings into memory.

        Returns:
            ids  : List[str]
            embs : List[Tensor[D]]
        """
        return BaseEmbeddingStore.collect_dense_embeddings(
            hf_repo_id=self.spec.hf_repo_id,
            hf_config_name=self.spec.hf_config_name,
            hf_split=self.spec.hf_split,
            hf_cache_dir=self.spec.hf_cache_dir,
            local_dir=self.spec.local_dir,
            id_column=self.id_column,
            embedding_column=self.embedding_column,
            filter_ids=filter_ids,
        )

    def iter_embeddings(
        self,
        filter_ids: Optional[Sequence[str]] = None,
    ) -> Iterable[Tuple[str, torch.Tensor]]:
        """
        Streaming iterator.

        For now this is just a thin wrapper around `load_all`, but keeps
        the public API future-proof if you later want a truly streaming
        implementation.
        """
        ids, embs = self.load_all(filter_ids)
        yield from zip(ids, embs)


def push_local_embedding_archive_to_hub(
    *,
    output_dir: Path,
    shard_paths: List[str],
    model_name: str,
    level: str,
    embed_cfg: Mapping[str, Any],
    parquet_path: Path | None = None,
    upload_archive_files: bool = True,
) -> None:
    """
    Push a local embedding archive to a Hugging Face dataset repository.

    Optionally uploads archive metadata/raw files when present:
      - manifest.json
      - index.json
      - shard .pt files from ``shard_paths``

    Then publishes the dataset view:
      - protein-level parquet archives are pushed as a row dataset
      - other archives fall back to a tiny manifest dataset with shard paths
    """
    repo_id = embed_cfg.get("hf_repo_id", embed_cfg.get("repo_id", None))
    if not repo_id:
        raise ValueError(
            "embedding.push_to_hub=True requires embedding.hf_repo_id "
            "(or legacy embedding.repo_id) to be set."
        )

    repo_type = str(embed_cfg.get("hf_repo_type", embed_cfg.get("repo_type", "dataset")))
    private = bool(embed_cfg.get("hf_private", embed_cfg.get("private", False)))
    token = embed_cfg.get("hf_token", embed_cfg.get("token", None))

    try:
        from datasets import Dataset, DatasetDict, load_dataset
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise RuntimeError(
            "push_to_hub requested but `datasets` and `huggingface_hub` "
            "are not installed."
        ) from exc

    output_dir = Path(output_dir)
    api = HfApi(token=token)
    api.create_repo(
        repo_id=repo_id,
        repo_type=repo_type,
        private=private,
        exist_ok=True,
    )

    if upload_archive_files:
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
    else:
        logger.info("Skipping raw archive file upload for repo %s", repo_id)

    if parquet_path is not None and Path(parquet_path).exists() and level == "protein":
        logger.info("Pushing protein-level parquet dataset to Hub from %s", parquet_path)
        ds_dict = load_dataset(
            "parquet",
            data_files={"train": str(parquet_path)},
        )
        ds_dict.push_to_hub(repo_id=repo_id, private=private, token=token)
        logger.info("Pushed parquet dataset to hub: %s (split='train')", repo_id)
        return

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
