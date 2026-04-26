# profuse/models/fusion/latent_fusion.py
"""Latent-space dot-product fusion using separate MLP branches."""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
import torch
import torch.nn as nn
import torch.nn.functional as F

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
    scoring: str = "dot"  # {"dot", "cosine"}
    learn_term_bias: bool = False
    term_bias_init: float = 0.0
    term_bias_num_terms: Optional[int] = None
    norm_reg_weight: float = 0.0
    norm_reg_target: float = 1.0

    def to_kwargs(self) -> Dict[str, Any]:
        return {
            "latent_dim": self.latent_dim,
            "hidden_dims": self.hidden_dims,
            "dropout": self.dropout,
            "activation": self.activation,
            "pre_norm": self.pre_norm,
            "scoring": self.scoring,
            "learn_term_bias": self.learn_term_bias,
            "term_bias_init": self.term_bias_init,
            "term_bias_num_terms": self.term_bias_num_terms,
            "norm_reg_weight": self.norm_reg_weight,
            "norm_reg_target": self.norm_reg_target,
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
        scoring: str = "dot",
        learn_term_bias: bool = False,
        term_bias_init: float = 0.0,
        term_bias_num_terms: Optional[int] = None,
        norm_reg_weight: float = 0.0,
        norm_reg_target: float = 1.0,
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
        self.scoring = str(scoring)
        if self.scoring not in {"dot", "cosine"}:
            raise ValueError(f"Unsupported latent scoring: {self.scoring!r}")
        self.learn_term_bias = bool(learn_term_bias)
        self.term_bias_init = float(term_bias_init)
        self.term_bias_num_terms = (
            int(term_bias_num_terms) if term_bias_num_terms is not None else None
        )
        self.norm_reg_weight = float(norm_reg_weight)
        self.norm_reg_target = float(norm_reg_target)
        if self.learn_term_bias and self.term_bias_num_terms is not None:
            self.term_bias: Optional[nn.Parameter] = nn.Parameter(
                torch.full((self.term_bias_num_terms,), self.term_bias_init)
            )
        else:
            self.term_bias = None
        if self.learn_term_bias and self.term_bias_num_terms is None:
            raise ValueError(
                "LatentFusion learn_term_bias=True requires term_bias_num_terms "
                "so the bias parameter is registered before the optimizer is built."
            )
        self.last_norm_regularization: Optional[torch.Tensor] = None

        self._built = False
        self.protein_dim: Optional[int] = None
        self.label_dim: Optional[int] = None
        self.protein_norm: Optional[nn.Module] = None
        self.label_norm: Optional[nn.Module] = None
        self.protein_branch: Optional[MLPArchitecture] = None
        self.label_branch: Optional[MLPArchitecture] = None
        self.output_dim = latent_dim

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
        self.protein_dim = int(protein_dim)
        self.label_dim = int(label_dim)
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

        self.last_norm_regularization = self._compute_norm_regularization(x, y)

        if self.scoring == "cosine":
            if y.dim() == 2:
                scores = torch.matmul(F.normalize(x, dim=-1), F.normalize(y, dim=-1).T)
            else:
                scores = torch.sum(
                    F.normalize(x, dim=-1).unsqueeze(1) * F.normalize(y, dim=-1),
                    dim=-1,
                )

        scores = self._add_term_bias(scores)

        srcs = []
        if embeddings.sources:
            srcs.extend(embeddings.sources if isinstance(embeddings.sources, list) else [embeddings.sources])
        if label_embeddings.sources:
            srcs.extend(label_embeddings.sources if isinstance(label_embeddings.sources, list) else [label_embeddings.sources])

        return EmbeddingOutput(
            embeddings=scores,
            sources="latent_fusion(" + ",".join(srcs) + ")" if srcs else "latent_fusion",
        )

    def _compute_norm_regularization(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.norm_reg_weight <= 0:
            return x.new_zeros(())
        target = self.norm_reg_target
        x_penalty = (x.norm(dim=-1) - target).pow(2).mean()
        y_penalty = (y.norm(dim=-1) - target).pow(2).mean()
        return self.norm_reg_weight * (x_penalty + y_penalty)

    def _add_term_bias(self, scores: torch.Tensor) -> torch.Tensor:
        if not self.learn_term_bias:
            return scores

        num_terms = scores.shape[-1]
        if self.term_bias is None:
            raise RuntimeError("LatentFusion term_bias was not initialized.")
        if self.term_bias.numel() != num_terms:
            raise ValueError(
                "LatentFusion learned term bias was initialized for "
                f"{self.term_bias.numel()} terms, but received {num_terms} terms."
            )
        return scores + self.term_bias.to(device=scores.device, dtype=scores.dtype)

    def get_config(self) -> Dict[str, Any]:
        return {
            "_target_": "profuse.models.fusion.latent_fusion.LatentFusion",
            "latent_dim": self.latent_dim,
            "hidden_dims": list(self.hidden_dims),
            "dropout": self.dropout,
            "activation": self.activation,
            "pre_norm": self.pre_norm,
            "protein_dim": self.protein_dim,
            "label_dim": self.label_dim,
            "scoring": self.scoring,
            "learn_term_bias": self.learn_term_bias,
            "term_bias_init": self.term_bias_init,
            "term_bias_num_terms": self.term_bias_num_terms,
            "norm_reg_weight": self.norm_reg_weight,
            "norm_reg_target": self.norm_reg_target,
        }
