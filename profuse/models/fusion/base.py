from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, List
from ..schema.outputs import EmbeddingOutput
import torch.nn as nn

class BaseFusion(nn.Module, ABC):
    """Base class for fusion mechanisms."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    
    @abstractmethod
    def forward(self, embeddings: EmbeddingOutput, **kwargs) -> EmbeddingOutput:
        """Forward pass."""
        pass

    def validate_inputs(self, required: List[str], **kwargs):
        for name in required:
            if kwargs.get(name) is None: 
                raise ValueError(f"{name} is required for {self.__class__.__name__}")
