"""TransformerGOEncoder — contextualised GO term embeddings via self-attention.

Embeds GO term indices (from ``OneHotGOFeaturizer``) and passes them through a
transformer encoder so that every GO term can attend to every other GO term in
the candidate set.  This captures inter-term relationships that a simple
embedding lookup cannot.
"""

from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from profuse.models.encoders.base import BaseGOEncoder
from profuse.models.schema.inputs import BatchGOInput
from profuse.models.schema.outputs import BatchGOEmbeddingOutput
from profuse.models.architectures.transformer import TransformerEncoderArchitecture


class TransformerGOEncoder(BaseGOEncoder):
    """GO encoder: embedding + transformer encoder (self-attention).

    Reads ``go_input.features[feature_key]`` — a ``LongTensor`` of GO term
    indices, typically produced by
    :class:`~profuse.features.go_featurizer.OneHotGOFeaturizer`.

    Parameters
    ----------
    num_embeddings : int
        GO term vocabulary size.
    embedding_dim : int
        Dimension of the initial embedding lookup.
    num_heads : int
        Number of self-attention heads.
    num_layers : int
        Number of transformer encoder layers.
    dim_feedforward : int
        FFN inner dimension in each transformer layer.
    dropout : float
        Dropout rate for embeddings, positional encoding, and transformer.
    activation : str
        ``"relu"`` or ``"gelu"``.
    pre_norm : bool
        If ``True``, uses pre-LayerNorm ordering (more stable for deep stacks).
    output_dim : int or None
        If specified and different from ``embedding_dim``, a final linear
        projection is added.  Defaults to ``embedding_dim``.
    feature_key : str
        Key in ``go_input.features`` holding the index tensor.
    freeze_embedding : bool
        If ``True``, the embedding table is frozen (non-trainable).
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        activation: str = "relu",
        pre_norm: bool = False,
        output_dim: Optional[int] = None,
        feature_key: str = "indices",
        freeze_embedding: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.feature_key = feature_key
        self._output_dim = output_dim or embedding_dim

        # Embedding layer
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        if freeze_embedding:
            self.embedding.weight.requires_grad = False

        # Transformer encoder over the GO term sequence
        self.transformer = TransformerEncoderArchitecture(
            input_dim=embedding_dim,
            output_dim=self._output_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            pre_norm=pre_norm,
        )

    @property
    def output_dim(self) -> int:
        return self._output_dim

    def forward(self, go_input: BatchGOInput) -> BatchGOEmbeddingOutput:
        if go_input.features is None or self.feature_key not in go_input.features:
            raise ValueError(
                f"TransformerGOEncoder expects go_input.features['{self.feature_key}'] "
                f"to contain a LongTensor of GO term indices.  "
                f"Did you forget to add a GOFeaturizer (e.g. OneHotGOFeaturizer)?"
            )

        indices = go_input.features[self.feature_key]  # (C,) or (B, N)
        indices = indices.to(self.embedding.weight.device)

        emb = self.embedding(indices)  # (C, D) or (B, N, D)

        # Ensure 3-D: transformer expects (B, L, D)
        squeezed = False
        if emb.dim() == 1:
            emb = emb.unsqueeze(0).unsqueeze(0)  # (1, 1, D)
            squeezed = True
        elif emb.dim() == 2:
            emb = emb.unsqueeze(0)  # (1, C, D)
            squeezed = True

        out = self.transformer(emb)  # (B, L, output_dim)

        if squeezed:
            out = out.squeeze(0)  # back to (C, output_dim)

        return BatchGOEmbeddingOutput(
            embeddings=out,
            sources=["transformer_go_embedding"],
        )

    def get_config(self) -> Dict[str, Any]:
        return {
            "num_embeddings": self.num_embeddings,
            "embedding_dim": self.embedding_dim,
            "output_dim": self._output_dim,
            "feature_key": self.feature_key,
            "transformer": self.transformer.get_config(),
        }
