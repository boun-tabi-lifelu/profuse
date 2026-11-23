"""Transformer encoder and decoder architectures for the profuse framework.

These are modality-agnostic building blocks. Wrap them in domain-specific
encoders (e.g. ``TransformerGOEncoder``) for use in the model pipeline.
"""

import math
from typing import Optional

import torch
import torch.nn as nn

from .base import BaseArchitecture


# ── helpers ─────────────────────────────────────────────────────────────

class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding (Vaswani et al., 2017)."""

    def __init__(self, d_model: int, max_len: int = 8192, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input of shape ``(B, L, D)``."""
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


def _get_activation(name: str) -> str:
    """Map user-friendly activation names to those accepted by PyTorch."""
    return {"relu": "relu", "gelu": "gelu"}.get(name, name)


# ── Transformer Encoder ────────────────────────────────────────────────

class TransformerEncoderArchitecture(BaseArchitecture):
    """Transformer encoder (self-attention stack).

    Input : ``(B, L, input_dim)``
    Output: ``(B, L, output_dim)``  — contextualised sequence.

    Parameters
    ----------
    input_dim : int
        Dimension of input features. If different from ``d_model``, a linear
        projection is applied.
    output_dim : int
        Dimension of the output. If different from ``d_model``, a linear
        projection is applied.
    d_model : int
        Internal hidden dimension of the transformer (default: same as ``input_dim``).
    num_heads : int
        Number of attention heads.
    num_layers : int
        Number of encoder layers.
    dim_feedforward : int
        Dimension of the feedforward sublayer.
    dropout : float
        Dropout applied inside the transformer and positional encoding.
    activation : str
        ``"relu"`` or ``"gelu"``.
    pre_norm : bool
        If ``True``, use pre-LayerNorm (more stable training).
    max_len : int
        Maximum sequence length for positional encoding.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        d_model: Optional[int] = None,
        num_heads: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        activation: str = "relu",
        pre_norm: bool = False,
        max_len: int = 8192,
        **kwargs,
    ):
        # d_model defaults to input_dim when not specified
        self._d_model = d_model or input_dim
        super().__init__(input_dim, output_dim, **kwargs)

        self.num_heads = num_heads
        self.num_layers = num_layers
        self.dim_feedforward = dim_feedforward
        self.dropout_rate = dropout
        self.activation = activation
        self.pre_norm = pre_norm

        # Optional projections
        self.input_proj = (
            nn.Linear(input_dim, self._d_model)
            if input_dim != self._d_model
            else nn.Identity()
        )
        self.output_proj = (
            nn.Linear(self._d_model, output_dim)
            if self._d_model != output_dim
            else nn.Identity()
        )

        # Positional encoding
        self.pos_enc = SinusoidalPositionalEncoding(self._d_model, max_len, dropout)

        # Transformer encoder
        norm = nn.LayerNorm(self._d_model) if pre_norm else None
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self._d_model,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=_get_activation(activation),
            batch_first=True,
            norm_first=pre_norm,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, norm=norm
        )

    def forward(
        self,
        x: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        x : Tensor
            Shape ``(B, L, input_dim)``.
        src_key_padding_mask : BoolTensor, optional
            Shape ``(B, L)``. ``True`` positions are **ignored**.

        Returns
        -------
        Tensor of shape ``(B, L, output_dim)``.
        """
        x = self.input_proj(x)
        x = self.pos_enc(x)
        x = self.encoder(x, src_key_padding_mask=src_key_padding_mask)
        x = self.output_proj(x)
        return x

    def get_config(self) -> dict:
        config = super().get_config()
        config.update({
            "d_model": self._d_model,
            "num_heads": self.num_heads,
            "num_layers": self.num_layers,
            "dim_feedforward": self.dim_feedforward,
            "dropout": self.dropout_rate,
            "activation": self.activation,
            "pre_norm": self.pre_norm,
        })
        return config


# ── Transformer Decoder ────────────────────────────────────────────────

class TransformerDecoderArchitecture(BaseArchitecture):
    """Transformer decoder (self-attention + cross-attention stack).

    Input : target ``(B, T, input_dim)``, memory ``(B, S, memory_dim)``
    Output: ``(B, T, output_dim)``

    Parameters
    ----------
    input_dim : int
        Dimension of target input features.
    output_dim : int
        Dimension of the output.
    memory_dim : int
        Dimension of the encoder memory; projected to ``d_model`` if different.
    d_model : int
        Internal hidden dimension (default: same as ``input_dim``).
    num_heads, num_layers, dim_feedforward, dropout, activation, pre_norm, max_len
        Same semantics as :class:`TransformerEncoderArchitecture`.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        memory_dim: int,
        d_model: Optional[int] = None,
        num_heads: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        activation: str = "relu",
        pre_norm: bool = False,
        max_len: int = 8192,
        **kwargs,
    ):
        self._d_model = d_model or input_dim
        super().__init__(input_dim, output_dim, **kwargs)

        self.memory_dim = memory_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.dim_feedforward = dim_feedforward
        self.dropout_rate = dropout
        self.activation = activation
        self.pre_norm = pre_norm

        # Projections
        self.input_proj = (
            nn.Linear(input_dim, self._d_model)
            if input_dim != self._d_model
            else nn.Identity()
        )
        self.memory_proj = (
            nn.Linear(memory_dim, self._d_model)
            if memory_dim != self._d_model
            else nn.Identity()
        )
        self.output_proj = (
            nn.Linear(self._d_model, output_dim)
            if self._d_model != output_dim
            else nn.Identity()
        )

        # Positional encoding (for target)
        self.pos_enc = SinusoidalPositionalEncoding(self._d_model, max_len, dropout)

        # Transformer decoder
        norm = nn.LayerNorm(self._d_model) if pre_norm else None
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=self._d_model,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=_get_activation(activation),
            batch_first=True,
            norm_first=pre_norm,
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer, num_layers=num_layers, norm=norm
        )

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        tgt : Tensor
            Target sequence, shape ``(B, T, input_dim)``.
        memory : Tensor
            Encoder output, shape ``(B, S, memory_dim)``.
        tgt_key_padding_mask : BoolTensor, optional
            Shape ``(B, T)``. ``True`` positions ignored.
        memory_key_padding_mask : BoolTensor, optional
            Shape ``(B, S)``. ``True`` positions ignored.

        Returns
        -------
        Tensor of shape ``(B, T, output_dim)``.
        """
        tgt = self.input_proj(tgt)
        tgt = self.pos_enc(tgt)
        memory = self.memory_proj(memory)

        out = self.decoder(
            tgt,
            memory,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        )
        return self.output_proj(out)

    def get_config(self) -> dict:
        config = super().get_config()
        config.update({
            "d_model": self._d_model,
            "memory_dim": self.memory_dim,
            "num_heads": self.num_heads,
            "num_layers": self.num_layers,
            "dim_feedforward": self.dim_feedforward,
            "dropout": self.dropout_rate,
            "activation": self.activation,
            "pre_norm": self.pre_norm,
        })
        return config
