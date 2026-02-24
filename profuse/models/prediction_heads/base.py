from abc import ABC, abstractmethod
import torch.nn as nn
from typing import Dict, Any, Optional
from ..schema.outputs import BatchEmbeddingOutput, BatchAnnotationOutput

class BasePredictionHead(nn.Module, ABC):
    """Base class for all prediction heads."""
    
    @abstractmethod
    def forward(self, embeddings: BatchEmbeddingOutput, go_embeddings: Optional[BatchEmbeddingOutput] = None) -> BatchAnnotationOutput:
        """Forward pass."""
        pass

    @abstractmethod
    def get_config(self) -> Dict[str, Any]:
        """Get the configuration of the prediction head."""
        pass