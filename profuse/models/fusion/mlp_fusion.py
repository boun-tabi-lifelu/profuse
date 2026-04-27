# profuse/models/fusion/mlp_fusion.py
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
import torch
import torch.nn as nn

from .base import BaseFusion, BaseFusionConfig
from profuse.models.schema.outputs import EmbeddingOutput
from profuse.models.architectures.mlp import MLPArchitecture  # your class
from profuse.models.utils import get_activation

class Residual(nn.Module):
    def __init__(self, fn: nn.Module):
        super().__init__()
        self.fn = fn
    def forward(self, x):  # x + f(x)
        return x + self.fn(x)

@dataclass
class MLPFusionConfig(BaseFusionConfig):
    # Per-branch MLP params (forwarded to MLPArchitecture)
    branch_hidden: List[int] = field(default_factory=lambda: [1024])
    branch_dropout: float = 0.3
    branch_activation: str = "elu"
    shared_weights: bool = False        # share the same MLP across branches of equal dim
    pre_input_norm: str = "bn"         # {"bn","ln",None}

    # After concat
    post_concat_dim: Optional[int] = None  # None -> keep concat size
    add_residual: bool = True
    residual_dropout: float = 0.1
    residual_activation: str = "elu"
    residual_norm: str = "bn"              # {"bn","ln"}

    def to_kwargs(self) -> Dict[str, Any]:
        return {
            "branch_hidden": self.branch_hidden,
            "branch_dropout": self.branch_dropout,
            "branch_activation": self.branch_activation,
            "shared_weights": self.shared_weights,
            "pre_input_norm": self.pre_input_norm,
            "post_concat_dim": self.post_concat_dim,
            "add_residual": self.add_residual,
            "residual_dropout": self.residual_dropout,
            "residual_activation": self.residual_activation,
            "residual_norm": self.residual_norm,
        }

class MLPFusion(BaseFusion):
    """
    Multi-branch fusion that reuses MLPArchitecture per branch, then concat (+ optional residual).
    """
    def __init__(
        self,
        branch_hidden=(1024,),
        branch_dropout=0.3,
        branch_activation="elu",
        shared_weights=True,
        pre_input_norm="bn",
        post_concat_dim: Optional[int] = None,
        add_residual=True,
        residual_dropout=0.1,
        residual_activation="elu",
        residual_norm="bn",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.branch_hidden = list(branch_hidden)
        self.branch_dropout = float(branch_dropout)
        self.branch_activation = branch_activation
        self.shared_weights = bool(shared_weights)
        self.pre_input_norm = pre_input_norm  # "bn" | "ln" | None
        self.post_concat_dim = post_concat_dim
        self.add_residual = bool(add_residual)
        self.residual_dropout = float(residual_dropout)
        self.residual_activation = residual_activation
        self.residual_norm = residual_norm

        self._built = False
        self.input_norms: Optional[nn.ModuleList] = None
        self.branches: Optional[nn.ModuleList] = None
        self.post_proj: Optional[nn.Linear] = None
        self.post_norm: Optional[nn.Module] = None
        self.post_residual: Optional[Residual] = None

    def _maybe_norm(self, dim: int) -> nn.Module:
        if self.pre_input_norm == "bn":
            return nn.BatchNorm1d(dim)
        if self.pre_input_norm == "ln":
            return nn.LayerNorm(dim)
        return nn.Identity()

    def _build(self, branches: List[torch.Tensor]):
        in_dims = [t.shape[-1] for t in branches]

        # per-branch input norm
        self.input_norms = nn.ModuleList([self._maybe_norm(d) for d in in_dims])

        # branch MLPs (share or not)
        if self.shared_weights:
            if not all(d == in_dims[0] for d in in_dims):
                raise ValueError("shared_weights=True requires equal per-branch dims.")
            shared = nn.Sequential(
                MLPArchitecture(
                    input_dim=in_dims[0],
                    output_dim=self.branch_hidden[-1],
                    hidden_dims=self.branch_hidden[:-1] or [],
                    dropout=self.branch_dropout,
                    activation=self.branch_activation,
                ),
                nn.BatchNorm1d(self.branch_hidden[-1]),
            )
            # store multiple references to the same module
            self.branches = nn.ModuleList([shared for _ in in_dims])
            out_dims = [self.branch_hidden[-1]] * len(in_dims)
        else:
            self.branches = nn.ModuleList([
                nn.Sequential(
                    MLPArchitecture(
                        input_dim=d,
                        output_dim=self.branch_hidden[-1],
                        hidden_dims=self.branch_hidden[:-1] or [],
                        dropout=self.branch_dropout,
                        activation=self.branch_activation,
                    ),
                    nn.BatchNorm1d(self.branch_hidden[-1])  # ← add normalization after MLP
                )
                for d in in_dims
            ])
            out_dims = [self.branch_hidden[-1]] * len(in_dims)

        concat_dim = sum(out_dims)
        final_dim = concat_dim if self.post_concat_dim is None else int(self.post_concat_dim)

        # optional post concat projection
        if self.post_concat_dim is not None and final_dim != concat_dim:
            self.post_proj = nn.Linear(concat_dim, final_dim)
            nn.init.xavier_uniform_(self.post_proj.weight)

        # optional residual
        if self.add_residual:
            self.post_norm = (
                nn.BatchNorm1d(final_dim) if self.residual_norm == "bn" else nn.LayerNorm(final_dim)
            )
            residual_norm = (
                nn.BatchNorm1d(final_dim) if self.residual_norm == "bn" else nn.LayerNorm(final_dim)
            )
            self.post_residual = Residual(
                nn.Sequential(
                    nn.Linear(final_dim, final_dim),
                    get_activation(self.residual_activation),
                    nn.Dropout(self.residual_dropout),
                    residual_norm,
                )
            )

        self.output_dim = final_dim
        self._built = True

    def forward(self, embeddings: EmbeddingOutput, **kwargs) -> EmbeddingOutput:
        # Normalize to list of tensors [B, Dk]
        if isinstance(embeddings.embeddings, torch.Tensor):
            branches = [embeddings.embeddings]
            srcs = [embeddings.sources] if isinstance(embeddings.sources, str) else embeddings.sources
        else:
            branches = list(embeddings.embeddings)
            srcs = embeddings.sources

        if not self._built:
            self._build(branches)
            self.to(branches[0].device)
        
        outs: List[torch.Tensor] = []
        for i, x in enumerate(branches):
            x = self.input_norms[i](x)
            outs.append(self.branches[i](x))

        fused = torch.cat(outs, dim=-1)
        if self.post_proj is not None:
            fused = self.post_proj(fused)
        if self.add_residual:
            fused = self.post_norm(fused)
            fused = self.post_residual(fused)
        return EmbeddingOutput(
            embeddings=fused,
            sources="mlp_fusion(" + ",".join(srcs if isinstance(srcs, list) else [str(srcs)]) + ")"
        )
