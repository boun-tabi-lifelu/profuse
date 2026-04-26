"""
GO term featurizers — transform raw BatchGOInput into enriched BatchGOInput
by populating the `features` dict.

Mirrors the protein-side featurizer pattern
(ProteinFeaturizer enriches BatchProteinInput.features).
"""

from __future__ import annotations
import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Union

import torch

from profuse.features.base import BaseFeaturizer
from profuse.models.schema.inputs import BatchGOInput


class BaseGOFeaturizer(BaseFeaturizer, ABC):
    """Base class for GO term featurizers.

    Contract: ``forward(BatchGOInput) → BatchGOInput`` with ``.features``
    dict populated.  Subclasses must implement ``forward``.
    """

    def __init__(self):
        super().__init__()

    @abstractmethod
    def forward(self, go_input: BatchGOInput) -> BatchGOInput:
        raise NotImplementedError


class OneHotGOFeaturizer(BaseGOFeaturizer):
    """Maps string GO term IDs → integer indices using a ``term2id`` vocab.

    Deduplicates GO terms across the batch to produce a global candidate set,
    then stores:
      - ``features["indices"]``:    ``LongTensor(C,)`` of vocab indices
      - ``features["term_order"]``: ``List[str]`` of deduplicated GO terms

    Parameters
    ----------
    term2id : dict[str, int]
        Mapping from GO term string (e.g. ``"GO:0001234"``) to integer index.
    unknown_index : int or None
        Index to use for GO terms not found in ``term2id``.
        If ``None``, unknown terms raise a ``KeyError``.
    """

    def __init__(
        self,
        term2id: Dict[str, int],
        unknown_index: Optional[int] = None,
    ):
        super().__init__()
        self.term2id = term2id
        self.num_terms = len(term2id)
        self.unknown_index = unknown_index

    def forward(self, go_input: BatchGOInput) -> BatchGOInput:
        # Deduplicate GO terms across the batch, preserving order
        unique_terms: List[str] = list(dict.fromkeys(
            t for terms in go_input.go_terms for t in terms
        ))

        # Map to indices
        indices: List[int] = []
        for term in unique_terms:
            if term in self.term2id:
                indices.append(self.term2id[term])
            elif self.unknown_index is not None:
                indices.append(self.unknown_index)
            else:
                raise KeyError(
                    f"GO term '{term}' not in vocabulary "
                    f"(vocab size={self.num_terms}). "
                    f"Set unknown_index to handle OOV terms."
                )

        idx_tensor = torch.tensor(indices, dtype=torch.long)

        if go_input.features is None:
            go_input.features = {}

        go_input.features["indices"] = idx_tensor        # (C,)
        go_input.features["term_order"] = unique_terms   # List[str]
        return go_input

    def get_config(self) -> Dict:
        return {
            "num_terms": self.num_terms,
            "unknown_index": self.unknown_index,
        }


class PrecomputedGOEmbeddingFeaturizer(BaseGOFeaturizer):
    """
    Attach precomputed dense GO embeddings to ``BatchGOInput.features``.

    This is the GO-side equivalent of ``PrecomputedEmbeddingFeaturizer``:
    it resolves a keyed dense embedding store once at construction time, then
    fetches embeddings for the GO IDs present in each batch.

    The intended downstream encoder is ``PrecomputedGOEncoder``, which reads
    the configured GO feature tensor as already-computed GO embeddings.

    Alignment contract
    ------------------
    ``term2id`` is optional for lookup, but recommended for model training. When
    provided, candidate GO terms can be validated against the exact label map
    used by the dataset. In the common ``ProteinGOFusion`` path, the model
    auto-constructs candidate terms in ``label2id`` order; this featurizer then
    emits embeddings in that same order.
    """

    def __init__(
        self,
        *,
        local_dir: Optional[Union[str, Path]] = None,
        hf_repo_id: Optional[str] = None,
        hf_config_name: Optional[str] = None,
        hf_split: str = "train",
        hf_cache_dir: Optional[str] = None,
        term2id: Optional[Union[str, Path, Dict[str, int]]] = None,
        id_column: str = "go_id",
        embedding_column: str = "embedding",
        feature_key: str = "go_precomputed",
        backend: Literal["in_memory", "memmap"] = "in_memory",
        cache_dir: Optional[Union[str, Path]] = None,
        base_name: str = "go_embeddings",
        build_if_missing: bool = True,
        overwrite: bool = False,
        filter_ids: Optional[Sequence[str]] = None,
        deduplicate: bool = True,
        populate_descriptions: bool = False,
        unknown_index: Optional[int] = None,
        store: Optional[Any] = None,
    ) -> None:
        super().__init__()
        self.local_dir = Path(local_dir) if local_dir is not None else None
        self.hf_repo_id = hf_repo_id
        self.hf_config_name = hf_config_name
        self.hf_split = hf_split
        self.hf_cache_dir = hf_cache_dir
        self.id_column = id_column
        self.embedding_column = embedding_column
        self.feature_key = feature_key
        self.backend = backend
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.base_name = base_name
        self.build_if_missing = build_if_missing
        self.overwrite = overwrite
        self.filter_ids = list(filter_ids) if filter_ids else None
        self.deduplicate = deduplicate
        self.populate_descriptions = populate_descriptions
        self.unknown_index = unknown_index
        self.term2id = self._load_term2id(term2id)
        self.store = store if store is not None else self._build_store()

    @staticmethod
    def _load_term2id(
        term2id: Optional[Union[str, Path, Dict[str, int]]],
    ) -> Optional[Dict[str, int]]:
        if term2id is None:
            return None
        if isinstance(term2id, (str, Path)):
            with Path(term2id).open("r", encoding="utf-8") as handle:
                term2id = json.load(handle)
        return {str(term): int(idx) for term, idx in term2id.items()}

    def _build_store(self) -> Any:
        from profuse.features.precomputed_store import (
            InMemoryEmbeddingStore,
            MemmapEmbeddingStore,
        )

        if self.backend == "in_memory":
            return InMemoryEmbeddingStore.from_dataset(
                hf_repo_id=self.hf_repo_id,
                hf_config_name=self.hf_config_name,
                hf_split=self.hf_split,
                hf_cache_dir=self.hf_cache_dir,
                local_dir=self.local_dir,
                id_column=self.id_column,
                embedding_column=self.embedding_column,
                filter_ids=self.filter_ids,
            )

        if self.backend == "memmap":
            if self.cache_dir is None:
                raise ValueError(
                    "PrecomputedGOEmbeddingFeaturizer requires cache_dir for "
                    "backend='memmap'."
                )
            try:
                return MemmapEmbeddingStore.load_existing(
                    out_dir=self.cache_dir,
                    base_name=self.base_name,
                )
            except FileNotFoundError:
                if not self.build_if_missing:
                    raise
            return MemmapEmbeddingStore.build_from_dataset(
                out_dir=self.cache_dir,
                base_name=self.base_name,
                hf_repo_id=self.hf_repo_id,
                hf_config_name=self.hf_config_name,
                hf_split=self.hf_split,
                hf_cache_dir=self.hf_cache_dir,
                local_dir=self.local_dir,
                id_column=self.id_column,
                embedding_column=self.embedding_column,
                filter_ids=self.filter_ids,
                overwrite=self.overwrite,
            )

        raise ValueError(f"Unknown GO precomputed embedding backend: {self.backend}")

    def _validate_terms(self, terms: Sequence[str]) -> List[str]:
        normalized = [str(term) for term in terms]
        if self.term2id is None:
            return normalized

        missing = [term for term in normalized if term not in self.term2id]
        if missing and self.unknown_index is None:
            preview = ", ".join(missing[:10])
            raise KeyError(
                f"{len(missing)} GO terms are missing from term2id. "
                f"First missing terms: {preview}"
            )
        if missing:
            id2term = {idx: term for term, idx in self.term2id.items()}
            unknown_term = id2term.get(self.unknown_index)
            if unknown_term is None:
                raise KeyError(
                    f"unknown_index={self.unknown_index} is not present in term2id."
                )
            return [
                term if term in self.term2id else unknown_term
                for term in normalized
            ]
        return normalized

    def forward(self, go_input: BatchGOInput) -> BatchGOInput:
        if not go_input.go_terms:
            return go_input

        if go_input.features is None:
            go_input.features = {}

        if self.deduplicate:
            term_order = list(dict.fromkeys(
                term for terms in go_input.go_terms for term in terms
            ))
            term_order = self._validate_terms(term_order)
            embeddings = self.store.get_batch(term_order)
            if not isinstance(embeddings, torch.Tensor):
                raise TypeError(
                    "PrecomputedGOEmbeddingFeaturizer expected dense tensor "
                    f"embeddings for GO terms, got {type(embeddings)}."
                )
            embeddings = embeddings.to(self.device)
            go_input.features[self.feature_key] = embeddings
            go_input.features["term_order"] = term_order
            if self.populate_descriptions:
                go_input.descriptions = embeddings
            return go_input

        per_sample_terms = [self._validate_terms(terms) for terms in go_input.go_terms]
        flat_terms = [term for terms in per_sample_terms for term in terms]
        if not flat_terms:
            embeddings = torch.empty(0, 0, self.store.embedding_dim, device=self.device)
            go_input.features[self.feature_key] = embeddings
            if self.populate_descriptions:
                go_input.descriptions = embeddings
            return go_input

        flat_embeddings = self.store.get_batch(flat_terms)
        if not isinstance(flat_embeddings, torch.Tensor):
            raise TypeError(
                "PrecomputedGOEmbeddingFeaturizer expected dense tensor embeddings "
                f"for GO terms, got {type(flat_embeddings)}."
            )

        batch_size = len(per_sample_terms)
        max_len = max(len(terms) for terms in per_sample_terms)
        padded = torch.zeros(
            batch_size,
            max_len,
            self.store.embedding_dim,
            dtype=flat_embeddings.dtype,
        )
        lengths = torch.tensor([len(terms) for terms in per_sample_terms], dtype=torch.long)

        offset = 0
        for row_idx, terms in enumerate(per_sample_terms):
            count = len(terms)
            if count:
                padded[row_idx, :count] = flat_embeddings[offset : offset + count]
            offset += count

        padded = padded.to(self.device)
        lengths = lengths.to(self.device)
        go_input.features[self.feature_key] = padded
        go_input.features[f"{self.feature_key}__lengths"] = lengths
        go_input.features["term_order"] = per_sample_terms
        if self.populate_descriptions:
            go_input.descriptions = padded
        return go_input

    def get_config(self) -> Dict:
        return {
            "feature_key": self.feature_key,
            "backend": self.backend,
            "id_column": self.id_column,
            "embedding_column": self.embedding_column,
            "deduplicate": self.deduplicate,
            "populate_descriptions": self.populate_descriptions,
            "has_term2id": self.term2id is not None,
        }
