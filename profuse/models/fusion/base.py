from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, List
from dataclasses import dataclass
from ..schema.outputs import EmbeddingOutput
import torch.nn as nn
import torch


@dataclass
class BaseFusionConfig:
    # ConcatFusion has no args today; keep for future extensibility
    def to_kwargs(self) -> Dict[str, Any]:
        return {}
    

class BaseFusion(nn.Module, ABC):
    """Base class for fusion mechanisms."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.output_dim: Optional[int] = None  # to be set by subclasses if known
    
    @abstractmethod
    def forward(self, embeddings: EmbeddingOutput, **kwargs) -> EmbeddingOutput:
        """Forward pass."""
        pass

    def validate_inputs(self, required: List[str], **kwargs):
        for name in required:
            if kwargs.get(name) is None: 
                raise ValueError(f"{name} is required for {self.__class__.__name__}")

class ConcatFusion(BaseFusion):
    """Concatenation fusion mechanism."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    
    def forward(self, embeddings: EmbeddingOutput, **kwargs) -> EmbeddingOutput:
        # embeddings.embeddings is a List[Tensor] or Tensor
        
        if isinstance(embeddings.embeddings, torch.Tensor):
            fused = embeddings.embeddings
        else:
            fused = torch.cat(embeddings.embeddings, dim=-1)

        self.output_dim = fused.shape[-1]
        return EmbeddingOutput(
            embeddings=fused,
            sources="fused(" + ",".join(embeddings.sources) + ")"
        )