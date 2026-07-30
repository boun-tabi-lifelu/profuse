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
    """Concatenation fusion mechanism.

    Parameters
    ----------
    output_dim : int or None
        If the concatenated output dimension is known at construction time,
        pass it here so callers (e.g. BaseModel._infer_function_head_input_dim)
        can query it before the first forward pass. When None the value is
        inferred and cached on the first call to forward().
    """
    def __init__(self, output_dim: Optional[int] = None, **kwargs):
        super().__init__(**kwargs)
        self.output_dim = output_dim

    def forward(self, embeddings: EmbeddingOutput) -> EmbeddingOutput:
        if isinstance(embeddings.embeddings, torch.Tensor):
            fused = embeddings.embeddings
        else:
            fused = torch.cat(embeddings.embeddings, dim=-1)

        self.output_dim = fused.shape[-1]
        return EmbeddingOutput(
            embeddings=fused,
            sources="fused(" + ",".join(embeddings.sources) + ")"
        )