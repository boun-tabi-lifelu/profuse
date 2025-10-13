from __future__ import annotations
from typing import Literal
import torch.nn as nn

ActivationType = Literal["relu", "gelu", "elu", "leaky_relu", "tanh", "sigmoid", "identity"]

def get_activation(name: ActivationType) -> nn.Module:
    name = name.lower()
    if name == "relu":        return nn.ReLU()
    if name == "gelu":        return nn.GELU()
    if name == "elu":         return nn.ELU()
    if name == "leaky_relu":  return nn.LeakyReLU(0.1)
    if name == "tanh":        return nn.Tanh()
    if name == "sigmoid":     return nn.Sigmoid()
    if name == "identity":    return nn.Identity()
    raise ValueError(f"Unknown activation: {name}")