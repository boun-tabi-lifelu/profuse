"""
SimpleGOEncoder — learnable embedding layer for GO terms.

Reads pre-computed index features from ``BatchGOInput.features``,
typically populated by a GOFeaturizer (e.g. ``OneHotGOFeaturizer``).
"""

from typing import Dict, Any, Optional
import torch
import torch.nn as nn
from profuse.models.encoders.base import BaseGOEncoder
from profuse.models.schema.inputs import BatchGOInput
from profuse.models.schema.outputs import BatchGOEmbeddingOutput


class SimpleGOEncoder(BaseGOEncoder):
    """Learnable embedding encoder for GO terms.

    Expects ``go_input.features[feature_key]`` to contain a ``LongTensor``
    of GO term indices (shape ``(C,)`` for global candidates or ``(B, N)``
    for per-sample candidates).  This tensor is typically produced by
    :class:`~profuse.features.go_featurizer.OneHotGOFeaturizer`.

    Parameters
    ----------
    num_embeddings : int
        Size of the GO term vocabulary.
    embedding_dim : int
        Dimensionality of each embedding vector.
    feature_key : str
        Key in ``go_input.features`` that holds the index tensor.
    freeze : bool
        If ``True``, the embedding weights are frozen (non-trainable).
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        feature_key: str = "indices",
        freeze: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.feature_key = feature_key
        self.output_dim = embedding_dim

        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        if freeze:
            self.embedding.weight.requires_grad = False

    def forward(self, go_input: BatchGOInput) -> BatchGOEmbeddingOutput:
        if go_input.features is None or self.feature_key not in go_input.features:
            raise ValueError(
                f"SimpleGOEncoder expects go_input.features['{self.feature_key}'] "
                f"to contain a LongTensor of indices.  "
                f"Did you forget to add a GOFeaturizer (e.g. OneHotGOFeaturizer)?"
            )

        indices = go_input.features[self.feature_key]  # (C,) or (B, N)
        indices = indices.to(self.embedding.weight.device)
        embeddings = self.embedding(indices)  # (C, D) or (B, N, D)

        return BatchGOEmbeddingOutput(
            embeddings=embeddings,
            sources=["simple_go_embedding"],
        )

    def get_config(self) -> Dict[str, Any]:
        return {
            "num_embeddings": self.num_embeddings,
            "embedding_dim": self.embedding_dim,
            "feature_key": self.feature_key,
        }
