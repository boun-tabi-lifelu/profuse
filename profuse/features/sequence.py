from typing import Union, Optional
import math
from torch import Tensor
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch, Data

"""
https://github.com/a-r-j/ProteinWorkshop/blob/main/proteinworkshop/features/sequence_features.py
"""

def amino_acid_one_hot(
    x: Union[Batch, Data], num_classes: int = 23
) -> torch.Tensor:
    """Returns one-hot encoding of amino acid sequence.

    :param x: Protein data object containing a ``residue_type`` attribute.
    :type x: Union[Batch, Data]
    :param num_classes: Number of classes to encode, defaults to 23
    :type num_classes: int, optional
    :returns: One-hot encoding of amino acid sequence
    :rtype: torch.Tensor
    """
    return F.one_hot(x.residue_type, num_classes=num_classes).float()


def _sinusoidal_positional_encoding(length: int, dim: int, device: Optional[torch.device]=None) -> Tensor:
    """Standard transformer-style sinusoidal encodings: [length, dim]."""
    pe = torch.zeros(length, dim, device=device)
    position = torch.arange(0, length, dtype=torch.float, device=device).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, dim, 2, device=device).float() * (-math.log(10000.0) / dim))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe
