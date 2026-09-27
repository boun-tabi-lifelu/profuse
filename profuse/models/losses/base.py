"""Base objective classes for the ProFuSE deep learning framework."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, Dict, List, Optional
from hydra.utils import instantiate

import torch
import torch.nn as nn


class BaseObjective(nn.Module, ABC):
    """Base class for learning objectives.
    
    This class defines the interface that all objective implementations
    must follow. It provides a unified way to compute losses for
    different types of learning tasks.
    """
    
    def __init__(self, **kwargs):
        """Initialize the objective.
        
        Args:
            **kwargs: Additional objective-specific parameters
        """
        super().__init__()
    
    @abstractmethod
    def compute_loss(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute the loss between predictions and targets.
        
        Args:
            predictions: Model predictions
            targets: Ground truth targets
            
        Returns:
            Loss tensor (scalar)
        """
        pass
    
    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """Forward pass through the objective.
        
        This is an alias for the compute_loss method to maintain PyTorch compatibility.
        
        Args:
            predictions: Model predictions
            targets: Ground truth targets
            
        Returns:
            Loss tensor
        """
        return self.compute_loss(predictions, targets, **kwargs)
    
    def get_config(self) -> Dict[str, Any]:
        """Get the configuration of the objective.
        
        Returns:
            Dictionary containing the objective configuration
        """
        return {
            "objective_type": self.__class__.__name__
        }

    def initialize_from_training_records(self, records: Sequence) -> bool:
        """Initialize optional dataset-dependent state.

        Returns ``True`` when state was initialized. Objectives that do not
        require dataset-level initialization use this no-op implementation.
        """
        return False

    @classmethod
    def from_config(cls, config):
        """Instantiate the objective from a config."""
        return instantiate(config)
