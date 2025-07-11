"""Multi-layer perceptron architecture implementation."""

from typing import List, Optional

import torch
import torch.nn as nn

from .base import BaseArchitecture


class MLPArchitecture(BaseArchitecture):
    """Multi-layer perceptron architecture.
    
    A simple feedforward neural network with multiple layers, dropout,
    and activation functions. This architecture can be used for both
    protein and GO term encoding.
    """
    
    def __init__(self, input_dim: int, output_dim: int, 
                 hidden_dims: List[int], dropout: float = 0.1,
                 activation: str = "relu", **kwargs):
        """Initialize the MLP architecture.
        
        Args:
            input_dim: Dimension of the input features
            output_dim: Dimension of the output features
            hidden_dims: List of hidden layer dimensions
            dropout: Dropout probability for regularization
            activation: Activation function to use ('relu', 'gelu', 'tanh', 'silu')
            **kwargs: Additional arguments passed to BaseArchitecture
        """
        super().__init__(input_dim, output_dim, **kwargs)
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.activation = activation
        
        # Build the MLP layers
        self.layers = self._build_layers()
    
    def _build_layers(self) -> nn.ModuleList:
        """Build the MLP layers."""
        layers = nn.ModuleList()
        
        # Input layer
        prev_dim = self.input_dim
        
        # Hidden layers
        for hidden_dim in self.hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                self._get_activation(),
                nn.Dropout(self.dropout)
            ])
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, self.output_dim))
        
        return layers
    
    def _get_activation(self) -> nn.Module:
        """Get the activation function."""
        if self.activation == "relu":
            return nn.ReLU()
        elif self.activation == "gelu":
            return nn.GELU()
        elif self.activation == "tanh":
            return nn.Tanh()
        elif self.activation == "silu":
            return nn.SiLU()
        else:
            raise ValueError(f"Unsupported activation: {self.activation}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the MLP.
        
        Args:
            x: Input tensor of shape (batch_size, input_dim)
            
        Returns:
            Output tensor of shape (batch_size, output_dim)
        """
        for layer in self.layers:
            x = layer(x)
        return x
    
    def get_config(self) -> dict:
        """Get the configuration of the MLP architecture."""
        config = super().get_config()
        config.update({
            "hidden_dims": self.hidden_dims,
            "dropout": self.dropout,
            "activation": self.activation
        })
        return config 