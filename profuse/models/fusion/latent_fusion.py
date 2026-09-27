# profuse/models/fusion/latent_fusion.py
"""Latent-space dot-product fusion using separate MLP branches."""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
import torch
import torch.nn as nn

from .base import BaseFusion, BaseFusionConfig
from profuse.models.schema.outputs import EmbeddingOutput
from profuse.models.architectures.mlp import MLPArchitecture


@dataclass
class LatentFusionConfig(BaseFusionConfig):
    """Configuration for LatentFusion."""
    latent_dim: int = 768
    hidden_dims: List[int] = field(default_factory=lambda: [1024])
    dropout: float = 0.2
    activation: str = "relu"
    pre_norm: Optional[str] = "bn"  # {"bn", "ln", None}

    def to_kwargs(self) -> Dict[str, Any]:
        return {
            "latent_dim": self.latent_dim,
            "hidden_dims": self.hidden_dims,
            "dropout": self.dropout,
            "activation": self.activation,
            "pre_norm": self.pre_norm,
        }


class LatentFusion(BaseFusion):
    """
    Two-branch fusion that projects inputs into a shared latent space
    via separate MLPArchitecture networks, then scores via dot product.

    Branch A (protein):  (B, d_protein) -> MLP -> (B, latent_dim)
    Branch B (label):    (C, d_label)   -> MLP -> (C, latent_dim)
    Output:              dot(A, B^T) -> (B, C) scores

    Also supports per-sample label tensors of shape (B, N, d_label).
    """

    def __init__(
        self,
        latent_dim: int = 768,
        hidden_dims: Optional[List[int]] = None,
        dropout: float = 0.2,
        activation: str = "relu",
        pre_norm: Optional[str] = "bn",
        # If input dims are known upfront, build immediately
        protein_dim: Optional[int] = None,
        label_dim: Optional[int] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.latent_dim = latent_dim
        self.hidden_dims = list(hidden_dims) if hidden_dims is not None else [1024]
        self.dropout = float(dropout)
        self.activation = activation
        self.pre_norm = pre_norm

        self._built = False
        self.protein_norm: Optional[nn.Module] = None
        self.label_norm: Optional[nn.Module] = None
        self.protein_branch: Optional[MLPArchitecture] = None
        self.label_branch: Optional[MLPArchitecture] = None
        # The emitted width is determined by the number of label embeddings,
        # not by the internal projection width.
        self.output_dim = None

        # Build eagerly if dims are provided
        if protein_dim is not None and label_dim is not None:
            self._build(protein_dim, label_dim)

    def _maybe_norm(self, dim: int) -> nn.Module:
        if self.pre_norm == "bn":
            return nn.BatchNorm1d(dim)
        if self.pre_norm == "ln":
            return nn.LayerNorm(dim)
        return nn.Identity()

    def _build(self, protein_dim: int, label_dim: int):
        self.protein_norm = self._maybe_norm(protein_dim)
        self.label_norm = self._maybe_norm(label_dim)

        self.protein_branch = MLPArchitecture(
            input_dim=protein_dim,
            output_dim=self.latent_dim,
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
            activation=self.activation,
        )
        self.label_branch = MLPArchitecture(
            input_dim=label_dim,
            output_dim=self.latent_dim,
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
            activation=self.activation,
        )
        self._built = True

    def forward(
        self,
        embeddings: EmbeddingOutput,
        label_embeddings: Optional[EmbeddingOutput] = None,
        **kwargs,
    ) -> EmbeddingOutput:
        """
        Parameters
        ----------
        embeddings : EmbeddingOutput
            Protein embeddings with shape (B, d_protein).
        label_embeddings : EmbeddingOutput
            Label (GO term) embeddings with shape (C, d_label) or (B, N, d_label).

        Returns
        -------
        EmbeddingOutput
            Dot-product scores as .embeddings with shape (B, C) or (B, N).
        """
        if label_embeddings is None:
            raise ValueError(
                "LatentFusion requires 'label_embeddings'. "
                "Pass GO term embeddings as the second argument."
            )

        x = embeddings.embeddings
        if isinstance(x, list):
            x = x if torch.is_tensor(x) else torch.stack(x)

        y = label_embeddings.embeddings
        if isinstance(y, list):
            y = y if torch.is_tensor(y) else torch.stack(y)

        # Lazy build on first forward
        if not self._built:
            self._build(x.shape[-1], y.shape[-1])
            self.to(x.device)

        # Project protein: (B, latent_dim)
        x = self.protein_norm(x)
        x = self.protein_branch(x)

        # Project labels: (C, latent_dim) or (B, N, latent_dim)
        if y.dim() == 2:
            y = self.label_norm(y)
            y = self.label_branch(y)
            scores = torch.matmul(x, y.T)  # (B, C)
        elif y.dim() == 3:
            # Per-sample: (B, N, d_label)
            B, N, D = y.shape
            y_flat = y.reshape(B * N, D)
            y_flat = self.label_norm(y_flat)
            y_flat = self.label_branch(y_flat)
            y = y_flat.reshape(B, N, self.latent_dim)
            # (B, 1, latent) * (B, N, latent) -> sum -> (B, N)
            scores = torch.sum(x.unsqueeze(1) * y, dim=-1)
        else:
            raise ValueError(
                f"Unexpected label embedding shape: {y.shape}. "
                f"Expected 2D (C, d) or 3D (B, N, d)."
            )

        srcs = []
        if embeddings.sources:
            srcs.extend(embeddings.sources if isinstance(embeddings.sources, list) else [embeddings.sources])
        if label_embeddings.sources:
            srcs.extend(label_embeddings.sources if isinstance(label_embeddings.sources, list) else [label_embeddings.sources])

        return EmbeddingOutput(
            embeddings=scores,
            sources="latent_fusion(" + ",".join(srcs) + ")" if srcs else "latent_fusion",
        )
