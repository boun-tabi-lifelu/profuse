"""
GO term featurizers — transform raw BatchGOInput into enriched BatchGOInput
by populating the `features` dict.

Mirrors the protein-side featurizer pattern
(ProteinFeaturizer enriches BatchProteinInput.features).
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Dict, List, Optional

import torch
import torch.nn as nn

from profuse.models.schema.inputs import BatchGOInput


class BaseGOFeaturizer(nn.Module, ABC):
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
