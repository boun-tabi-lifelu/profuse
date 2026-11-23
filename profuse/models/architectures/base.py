"""Base architecture classes for the profuse deep learning framework."""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import torch
import torch.nn as nn


class BaseArchitecture(nn.Module, ABC):
    """Base class for neural network architectures.
    
    This class defines the interface that all architecture implementations
    must follow. It separates the neural network structure from the modality
    it processes, allowing the same architecture to be used for different
    types of inputs (proteins, GO terms, etc.).
    """
    
    def __init__(self, input_dim: int, output_dim: int, **kwargs):
        """Initialize the architecture.
        
        Args:
            input_dim: Dimension of the input features
            output_dim: Dimension of the output features
            **kwargs: Additional architecture-specific parameters
        """
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self._validate_dimensions()
    
    def _validate_dimensions(self):
        """Validate input and output dimensions."""
        if self.input_dim <= 0:
            raise ValueError(f"input_dim must be positive, got {self.input_dim}")
        if self.output_dim <= 0:
            raise ValueError(f"output_dim must be positive, got {self.output_dim}")
    
    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the architecture.
        
        Args:
            x: Input tensor of shape (batch_size, input_dim)
            
        Returns:
            Output tensor of shape (batch_size, output_dim)
        """
        pass
    
    def get_config(self) -> Dict[str, Any]:
        """Get the configuration of the architecture.
        
        Returns:
            Dictionary containing the architecture configuration
        """
        return {
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "architecture_type": self.__class__.__name__
        }
    
    def __repr__(self) -> str:
        """String representation of the architecture."""
        config = self.get_config()
        return f"{self.__class__.__name__}({config})" 