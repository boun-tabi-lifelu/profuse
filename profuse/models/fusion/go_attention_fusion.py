# profuse/models/fusion/go_attention_fusion.py

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any

import torch
import torch.nn as nn

from .base import BaseFusion, BaseFusionConfig
from profuse.models.schema.outputs import EmbeddingOutput
from profuse.models.architectures.mlp import MLPArchitecture


@dataclass
class GOAttentionFusionConfig(BaseFusionConfig):
    latent_dim: int = 512
    hidden_dims: List[int] = field(default_factory=lambda: [1024])
    dropout: float = 0.1
    activation: str = "relu"
    num_heads: int = 4
    pre_norm: Optional[str] = "ln"
    learn_term_bias: bool = True
    term_bias_init: float = 0.0
    term_bias_num_terms: Optional[int] = None

    def to_kwargs(self) -> Dict[str, Any]:
        return {
            "latent_dim": self.latent_dim,
            "hidden_dims": self.hidden_dims,
            "dropout": self.dropout,
            "activation": self.activation,
            "num_heads": self.num_heads,
            "pre_norm": self.pre_norm,
            "learn_term_bias": self.learn_term_bias,
            "term_bias_init": self.term_bias_init,
            "term_bias_num_terms": self.term_bias_num_terms,
        }


class GOAttentionFusion(BaseFusion):
    """
    GO-conditioned fusion.

    Protein embedding attends over GO embeddings:
        protein query -> GO keys/values

    Then each GO term is scored by a pairwise interaction MLP:
        score(p, go_i) = MLP([p_cond, go_i, p_cond * go_i, |p_cond - go_i|])

    Output:
        (B, C) logits/scores

    This avoids a protein-only per-term classifier shortcut.
    """

    def __init__(
        self,
        latent_dim: int = 512,
        hidden_dims: Optional[List[int]] = None,
        dropout: float = 0.1,
        activation: str = "relu",
        num_heads: int = 4,
        pre_norm: Optional[str] = "ln",
        learn_term_bias: bool = True,
        term_bias_init: float = 0.0,
        term_bias_num_terms: Optional[int] = None,
        protein_dim: Optional[int] = None,
        label_dim: Optional[int] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.latent_dim = int(latent_dim)
        self.hidden_dims = list(hidden_dims) if hidden_dims is not None else [1024]
        self.dropout = float(dropout)
        self.activation = activation
        self.num_heads = int(num_heads)
        self.pre_norm = pre_norm

        self.learn_term_bias = bool(learn_term_bias)
        self.term_bias_init = float(term_bias_init)
        self.term_bias_num_terms = (
            int(term_bias_num_terms) if term_bias_num_terms is not None else None
        )

        if self.learn_term_bias and self.term_bias_num_terms is None:
            raise ValueError(
                "GOAttentionFusion learn_term_bias=True requires "
                "term_bias_num_terms so the bias is registered before optimizer creation."
            )

        if self.learn_term_bias:
            self.term_bias = nn.Parameter(
                torch.full((self.term_bias_num_terms,), self.term_bias_init)
            )
        else:
            self.term_bias = None

        self._built = False
        self.protein_dim: Optional[int] = None
        self.label_dim: Optional[int] = None

        self.protein_norm: Optional[nn.Module] = None
        self.label_norm: Optional[nn.Module] = None
        self.protein_branch: Optional[MLPArchitecture] = None
        self.label_branch: Optional[MLPArchitecture] = None

        self.cross_attn: Optional[nn.MultiheadAttention] = None
        self.attn_norm: Optional[nn.LayerNorm] = None

        self.scorer: Optional[nn.Sequential] = None
        self.output_dim = 1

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

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=self.latent_dim,
            num_heads=self.num_heads,
            dropout=self.dropout,
            batch_first=True,
        )

        self.attn_norm = nn.LayerNorm(self.latent_dim)

        pair_dim = self.latent_dim * 4
        self.scorer = nn.Sequential(
            nn.Linear(pair_dim, self.latent_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.latent_dim, 1),
        )

        self._built = True

    def forward(
        self,
        embeddings: EmbeddingOutput,
        label_embeddings: Optional[EmbeddingOutput] = None,
        **kwargs,
    ) -> EmbeddingOutput:

        if label_embeddings is None:
            raise ValueError(
                "GOAttentionFusion requires 'label_embeddings'. "
                "Pass GO term embeddings as the second argument."
            )

        x = embeddings.embeddings
        if isinstance(x, list):
            x = x if torch.is_tensor(x) else torch.stack(x)

        y = label_embeddings.embeddings
        if isinstance(y, list):
            y = y if torch.is_tensor(y) else torch.stack(y)

        if y.dim() != 2:
            raise ValueError(
                f"GOAttentionFusion currently expects global GO embeddings of shape "
                f"(C, d_label), got {tuple(y.shape)}."
            )

        if not self._built:
            self._build(x.shape[-1], y.shape[-1])
            self.to(x.device)

        # Project protein and GO terms
        x = self.protein_norm(x)
        y = self.label_norm(y)

        p = self.protein_branch(x)   # (B, H)
        g = self.label_branch(y)     # (C, H)

        # Protein query attends over all GO embeddings
        q = p.unsqueeze(1)  # (B, 1, H)
        kv = g.unsqueeze(0).expand(p.size(0), -1, -1)  # (B, C, H)

        attended, _ = self.cross_attn(
            query=q,
            key=kv,
            value=kv,
            need_weights=False,
        )

        p_cond = self.attn_norm(q + attended).squeeze(1)  # (B, H)

        # Pairwise protein-GO scoring
        B = p_cond.size(0)
        C = g.size(0)

        p_exp = p_cond.unsqueeze(1).expand(B, C, self.latent_dim)
        g_exp = g.unsqueeze(0).expand(B, C, self.latent_dim)

        pair = torch.cat(
            [
                p_exp,
                g_exp,
                p_exp * g_exp,
                torch.abs(p_exp - g_exp),
            ],
            dim=-1,
        )

        scores = self.scorer(pair).squeeze(-1)  # (B, C)
        scores = self._add_term_bias(scores)

        srcs = []
        if embeddings.sources:
            srcs.extend(
                embeddings.sources
                if isinstance(embeddings.sources, list)
                else [embeddings.sources]
            )
        if label_embeddings.sources:
            srcs.extend(
                label_embeddings.sources
                if isinstance(label_embeddings.sources, list)
                else [label_embeddings.sources]
            )

        return EmbeddingOutput(
            embeddings=scores,
            sources="go_attention_fusion(" + ",".join(srcs) + ")"
            if srcs
            else "go_attention_fusion",
        )

    def _add_term_bias(self, scores: torch.Tensor) -> torch.Tensor:
        if not self.learn_term_bias:
            return scores

        num_terms = scores.shape[-1]
        if self.term_bias is None:
            raise RuntimeError("GOAttentionFusion term_bias was not initialized.")

        if self.term_bias.numel() != num_terms:
            raise ValueError(
                "GOAttentionFusion learned term bias was initialized for "
                f"{self.term_bias.numel()} terms, but received {num_terms} terms."
            )

        return scores + self.term_bias.to(device=scores.device, dtype=scores.dtype)

    def get_config(self) -> Dict[str, Any]:
        return {
            "_target_": "profuse.models.fusion.go_attention_fusion.GOAttentionFusion",
            "latent_dim": self.latent_dim,
            "hidden_dims": list(self.hidden_dims),
            "dropout": self.dropout,
            "activation": self.activation,
            "num_heads": self.num_heads,
            "pre_norm": self.pre_norm,
            "learn_term_bias": self.learn_term_bias,
            "term_bias_init": self.term_bias_init,
            "term_bias_num_terms": self.term_bias_num_terms,
            "protein_dim": self.protein_dim,
            "label_dim": self.label_dim,
        }