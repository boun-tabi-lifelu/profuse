import math
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from dataclasses import dataclass

from profuse.models.utils import get_initializer
from profuse.models.utils import get_activation


def _odd(k: int) -> int:
    # ensure odd kernel for clean "same" padding; min 3
    return k if k % 2 == 1 else max(3, k - 1)


class MultiKernelCNN(nn.Module):
    """
    Multi-kernel 1D CNN for protein sequences.

    Input:
      x: [B, L, C] (C=in_channels), lengths: Optional[LongTensor[B]]

    Per-branch:
      Conv1d(C->F, k, padding='same'|'valid') → (BN) → Act → (Dropout) → GlobalMaxPool
    Output: concat over branches → [B, F * n_kernels]
    """
    def __init__(
        self,
        in_channels: int = 23,
        nb_filters: int = 512,
        kernel_sizes: Optional[Sequence[int]] = None,   # e.g., [9,17,...,129]
        min_kernel: int = 8,
        max_kernel: int = 128,                          # inclusive with step
        step: int = 8,
        padding: str = "same",                          # {"same","valid"}
        activation: str = "relu",
        use_batch_norm: bool = True,
        dropout: float = 0.0,
        initializer: Optional[str] = "glorot_normal",
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.nb_filters = int(nb_filters)
        self.padding = padding
        self.use_bn = bool(use_batch_norm)
        self.act = get_activation(activation)
        self.drop = nn.Dropout(dropout) if dropout and dropout > 0 else nn.Identity()
        self.initializer = initializer  # ← was missing

        # kernels: explicit list OR inclusive range; odd-ify for "same"
        if kernel_sizes is not None and len(kernel_sizes) > 0:
            ks = [int(k) for k in kernel_sizes]
        else:
            if min_kernel <= 0 or max_kernel <= 0 or step <= 0:
                raise ValueError("min_kernel, max_kernel, step must be positive")
            ks = list(range(int(min_kernel), int(max_kernel) + 1, int(step)))  # inclusive

        self.kernel_sizes: List[int] = [_odd(k) if padding == "same" else k for k in ks]
        if len(self.kernel_sizes) == 0:
            raise ValueError("No kernels configured for MultiKernelCNN.")

        # branches
        self.branches = nn.ModuleList()
        for k in self.kernel_sizes:
            pad = (k // 2) if self.padding == "same" else 0
            conv = nn.Conv1d(self.in_channels, self.nb_filters, kernel_size=k, padding=pad, bias=True)
            bn = nn.BatchNorm1d(self.nb_filters) if self.use_bn else nn.Identity()
            self.branches.append(nn.Sequential(conv, bn, self.act, self.drop, nn.AdaptiveMaxPool1d(1)))

        # init
        init_fn = get_initializer(self.initializer)
        if init_fn is not None:
            for m in self.modules():
                if isinstance(m, nn.Conv1d):
                    init_fn(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

        self.output_dim = self.nb_filters * len(self.kernel_sizes)

    def masked_global_max(self, y: torch.Tensor, lengths: Optional[torch.Tensor]) -> torch.Tensor:
        if lengths is None:
            return F.adaptive_max_pool1d(y, 1).squeeze(-1)
        B, F, Lp = y.shape
        device = y.device
        idx = torch.arange(Lp, device=device).view(1, 1, Lp).expand(B, 1, Lp)
        valid = (idx < lengths.view(B, 1, 1)).to(y.dtype)
        y_masked = y.masked_fill(valid == 0, float("-inf"))
        y_masked[y_masked == float("-inf")] = -1e30
        return y_masked.max(dim=-1).values  # [B, F]

    def forward(self, x: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        if x.dim() != 3 or x.size(-1) != self.in_channels:
            raise ValueError(f"Expected x=[B, L, {self.in_channels}], got {tuple(x.shape)}")
        x = x.transpose(1, 2).contiguous()  # [B, C, L]

        feats: List[torch.Tensor] = []
        for branch in self.branches:
            y = branch[:-1](x)  # conv->bn->act->drop → [B, F, L']
            if lengths is None or self.padding == "valid":
                y = branch[-1](y).squeeze(-1)
            else:
                y = self.masked_global_max(y, lengths)
            feats.append(y)
        return torch.cat(feats, dim=-1)  # [B, F*K]