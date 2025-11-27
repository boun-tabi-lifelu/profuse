# profuse/features/embedding_archive.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import torch

from .precomputed_store import BaseEmbeddingStore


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
