from __future__ import annotations
from typing import Literal
import torch
import torch.nn as nn
import torch 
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


def get_initializer(name):
    """
    Map a few common Keras initializer names to PyTorch initializers.
    Returns a function(weight_tensor) that initializes in-place.
    """
    if not name:
        return None
    name = str(name).lower()
    if "he_uniform" in name or "variance_scaling_uniform" in name:
        return lambda w: nn.init.kaiming_uniform_(w, nonlinearity="relu")
    if "he_normal" in name or "variance_scaling" in name:
        return lambda w: nn.init.kaiming_normal_(w, nonlinearity="relu")
    if "glorot_uniform" in name or "xavier_uniform" in name:
        return lambda w: nn.init.xavier_uniform_(w)
    if "glorot_normal" in name or "xavier_normal" in name:
        return lambda w: nn.init.xavier_normal_(w)
    if "uniform" == name:
        return lambda w: nn.init.uniform_(w, a=-0.05, b=0.05)
    if "normal" == name:
        return lambda w: nn.init.normal_(w, mean=0.0, std=0.05)
    return None
    
def load_torch_checkpoint(path: str, map_location: str = "cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)
    except Exception as exc:
        message = str(exc).lower()
        if "weights_only" not in message and "weights only" not in message:
            raise
        return torch.load(path, map_location=map_location, weights_only=False)
