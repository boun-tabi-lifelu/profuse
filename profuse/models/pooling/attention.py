"""Multi-head attention pooling over residue embeddings.

Follows the SPROF-GO readout (Yuan et al., Brief. Bioinform. 2023,
https://github.com/biomed-AI/SPROF-GO, script/model.py): a per-residue MLP
projects residues to ``hidden_dim``; a small scorer gives ``num_heads``
attention logits per residue; each head softmax-pools the projected residues
over the sequence; the head outputs are concatenated.
"""

from typing import List, Optional

import torch
import torch.nn as nn

from .base import BasePooling
from ..schema.outputs import BatchResidueEmbeddingOutput, BatchProteinEmbeddingOutput


class MultiHeadAttentionPooling(BasePooling):
    """SPROF-GO-style residue readout: residue MLP + multi-head softmax pooling.

    Input: ``BatchResidueEmbeddingOutput`` with a padded ``(B, L, input_dim)``
    tensor. Padding is masked using ``batch_info`` when it is a ``(B, L)``
    mask, otherwise the lengths of ``residue_indices``; with neither, every
    position counts as a residue.

    Output: ``BatchProteinEmbeddingOutput`` of shape ``(B, num_heads * hidden_dim)``.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_heads: int = 8,
        attention_dim: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        if int(input_dim) <= 0:
            raise ValueError(f"MultiHeadAttentionPooling.input_dim must be positive, got {input_dim}.")
        if int(num_layers) < 1:
            raise ValueError(f"MultiHeadAttentionPooling.num_layers must be >= 1, got {num_layers}.")
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.attention_dim = int(attention_dim)
        self.dropout = float(dropout)
        self.output_dim = self.num_heads * self.hidden_dim

        # Per-residue MLP (SPROF-GO input_block + hidden_block).
        layers: List[nn.Module] = [
            nn.LayerNorm(self.input_dim, eps=1e-6),
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.LeakyReLU(),
        ]
        for _ in range(self.num_layers - 1):
            layers.extend([
                nn.LayerNorm(self.hidden_dim, eps=1e-6),
                nn.Dropout(self.dropout),
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.LeakyReLU(),
            ])
        if self.num_layers > 1:
            layers.append(nn.LayerNorm(self.hidden_dim, eps=1e-6))
        self.residue_mlp = nn.Sequential(*layers)

        # Attention scorer: one logit per residue per head (SPROF-GO ATFC).
        self.attention = nn.Sequential(
            nn.Linear(self.hidden_dim, self.attention_dim),
            nn.LeakyReLU(),
            nn.LayerNorm(self.attention_dim, eps=1e-6),
            nn.Linear(self.attention_dim, self.num_heads),
        )

    @staticmethod
    def _valid_mask(
        residue_embeddings: BatchResidueEmbeddingOutput,
        batch_size: int,
        seq_len: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        """(B, L) bool mask, True for real residues; None if nothing is padded."""
        batch_info = getattr(residue_embeddings, "batch_info", None)
        if isinstance(batch_info, torch.Tensor):
            mask = batch_info.squeeze(-1) if batch_info.dim() == 3 else batch_info
            if mask.shape != (batch_size, seq_len):
                raise ValueError(
                    f"batch_info mask shape {tuple(mask.shape)} does not match "
                    f"embeddings (B={batch_size}, L={seq_len})."
                )
            return mask.to(device=device).bool()

        residue_indices = getattr(residue_embeddings, "residue_indices", None)
        if residue_indices is None:
            return None
        lengths = torch.tensor(
            [len(idx) if idx is not None else seq_len for idx in residue_indices],
            device=device,
        )
        return torch.arange(seq_len, device=device).unsqueeze(0) < lengths.unsqueeze(1)

    def forward(
        self, residue_embeddings: BatchResidueEmbeddingOutput, **kwargs
    ) -> BatchProteinEmbeddingOutput:
        x = residue_embeddings.embeddings
        if not isinstance(x, torch.Tensor) or x.dim() != 3:
            raise ValueError(
                "MultiHeadAttentionPooling expects a single padded (B, L, D) tensor, "
                f"got {type(x)} with shape {getattr(x, 'shape', None)}."
            )
        batch_size, seq_len, _ = x.shape

        h = self.residue_mlp(x)                      # (B, L, H)
        logits = self.attention(h)                   # (B, L, heads)
        mask = self._valid_mask(residue_embeddings, batch_size, seq_len, x.device)
        if mask is not None:
            logits = logits.masked_fill(~mask.unsqueeze(-1), torch.finfo(logits.dtype).min)
        weights = torch.softmax(logits, dim=1).transpose(1, 2)  # (B, heads, L)
        pooled = torch.bmm(weights, h)               # (B, heads, H)
        return BatchProteinEmbeddingOutput(
            embeddings=pooled.flatten(start_dim=1),
            sources=residue_embeddings.sources,
        )
