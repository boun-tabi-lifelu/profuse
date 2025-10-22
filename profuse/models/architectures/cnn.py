import math
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from profuse.models.utils import get_initializer

class MultiKernelCNN(nn.Module):
    """
    Multi-kernel CNN for protein sequences.

    Input:  (B, MAXLEN, 21)  # sequence-first as in Keras
    Internally reshaped to: (B, 21, MAXLEN) for nn.Conv1d

    Branches:
      For k in range(8, max_kernel, 8):
        Conv1d( in_ch=21, out_ch=nb_filters, kernel_size=k, padding=0 )
        MaxPool1d( kernel_size = MAXLEN - k + 1 )  --> length 1
        Flatten -> (B, nb_filters)

    Concatenate all branches along feature dim -> (B, nb_filters * n_kernels)

    """
    def __init__(self, in_channels: int, nb_filters: int, max_kernel: int, MAXLEN: int, initializer: str = None):
        super().__init__()
        # self.debug_shapes = debug_shapes

        self.in_channels = in_channels
        self.MAXLEN = MAXLEN
        self.nb_filters = nb_filters
        self.kernels: List[int] = list(range(8, max_kernel, 8))

        # Convolutional branches for each 
        self.convs = nn.ModuleList([
            nn.Conv1d(
                in_channels=self.in_channels,
                out_channels=self.nb_filters,
                kernel_size=k,
                padding=0,
            )
            for k in self.kernels
        ])

        # Initialize conv weights if requested
        self._init_weights(get_initializer(initializer))


    def _init_weights(self, init_fn):
        if init_fn is None:
            return
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                init_fn(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, MAXLEN, 21) -> (B, 21, MAXLEN)
        x = x.transpose(1, 2)

        branch_feats = []
        B, _, L = x.shape

        for conv, k in zip(self.convs, self.kernels):
            h = conv(x)  # (B, nb_filters, L - k + 1)
            # if self.debug_shapes:
            #     print(f"conv(k={k}):", tuple(h.shape))

            # Global max pool over sequence length
            pool_size = L - k + 1
            h = F.max_pool1d(h, kernel_size=pool_size)  # (B, nb_filters, 1)
            h = h.squeeze(-1)  # (B, nb_filters)
            branch_feats.append(h)

        # TODO: consider alternative merging strategies 
        # Concatenate features from all branches
        net = torch.cat(branch_feats, dim=1)  # (B, nb_filters * n_kernels)
        return net


