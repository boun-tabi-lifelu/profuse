"""Base encoder classes for the ProFuSE deep learning framework."""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
from ..schema.inputs import BatchProteinInput, BatchGOInput
from ..schema.outputs import BatchResidueEmbeddingOutput, BatchProteinEmbeddingOutput, BatchEmbeddingOutput, BatchGOEmbeddingOutput
import torch
import torch.nn as nn


class BaseProteinEncoder(nn.Module, ABC):
    """Base class for protein encoders.
    
    This class extends BaseEncoder with protein-specific functionality
    and validation. It can handle various protein modalities like
    sequence, structure, interaction, and literature.
    """
    
    def __init__(self, **kwargs):
        """Initialize the protein encoder.
        
        Args:
            **kwargs: Additional encoder-specific parameters
        """
        super().__init__(**kwargs)    

    
    def get_config(self) -> Dict[str, Any]:
        """Get the configuration of the protein encoder."""
        return {}
    
    @abstractmethod
    def forward(self, protein_input: BatchProteinInput, **kwargs) -> BatchResidueEmbeddingOutput | BatchProteinEmbeddingOutput:
        """Forward pass."""
        pass

class PrecomputedProteinEncoder(BaseProteinEncoder):
    """
    A lightweight encoder that treats BatchProteinInput.features as the
    protein-level embedding and wraps it in a BatchProteinEmbeddingOutput.

    Use this in configs when you want to bypass heavy encoders and rely on
    precomputed embeddings loaded from Hugging Face or disk.
    """

    def __init__(self, source_name: str = "precomputed"):
        super().__init__()
        self.source_name = source_name

    def forward(self, protein_input: BatchProteinInput, **kwargs) -> BatchResidueEmbeddingOutput | BatchProteinEmbeddingOutput:
        if protein_input.features is None:
            raise ValueError(
                "PrecomputedProteinEncoder expects BatchProteinInput.features "
                "to be set (precomputed embeddings). Got None."
            )
        emb = protein_input.features  # (B, d)
        if emb.dim() != 2:
            return BatchResidueEmbeddingOutput(
                embeddings=emb,
                sources=[self.source_name],
            )
        elif not isinstance(emb, torch.Tensor):
            raise TypeError(
                f"PrecomputedProteinEncoder expected features to be a torch.Tensor, "
                f"but got {type(emb)}"
            )
            
        return BatchProteinEmbeddingOutput(
            embeddings=emb,
            sources=[self.source_name],
        )


class BaseGOEncoder(nn.Module, ABC):
    """Base class for GO term encoders.
    
    This class extends BaseEncoder with GO term-specific functionality
    and validation. It can handle various GO term representations like
    embeddings, text descriptions, and hierarchical structures.
    """
    
    def __init__(self, **kwargs):
        """Initialize the GO encoder.
        
        Args:
            **kwargs: Additional encoder-specific parameters
        """
        super().__init__(**kwargs)

    
    def get_config(self) -> Dict[str, Any]:
        """Get the configuration of the GO encoder."""
        config = super().get_config()
        return config 
    
    @abstractmethod
    def forward(self, go_input: BatchGOInput) -> BatchGOEmbeddingOutput:
        """Forward pass."""
        pass

class PrecomputedGOEncoder(BaseGOEncoder):
    """
    A lightweight encoder that treats BatchGOInput.descriptions as the
    GO term embeddings and wraps it in a BatchGOEmbeddingOutput.

    Use this in configs when you want to bypass heavy encoders and rely on
    precomputed embeddings loaded from Hugging Face or disk.
    """

    def __init__(self, source_name: str = "precomputed"):
        super().__init__()
        self.source_name = source_name

    def forward(self, go_input: BatchGOInput) -> BatchGOEmbeddingOutput:
        if go_input.descriptions is None:
            raise ValueError(
                "PrecomputedGOEncoder expects BatchGOInput.descriptions "
                "to be set (precomputed embeddings). Got None."
            )
        emb = go_input.descriptions  # (B, d)
        if not isinstance(emb, torch.Tensor):
            raise TypeError(
                f"PrecomputedGOEncoder expected descriptions to be a torch.Tensor, "
                f"but got {type(emb)}"
            )
            
        return BatchGOEmbeddingOutput(
            embeddings=emb,
            sources=[self.source_name],
        )
    
    
class MultiModalEncoder(nn.Module, ABC):
    """Base class for multi-modal encoders.
    
    This class extends BaseEncoder with multi-modal functionality
    and validation. It can handle various protein modalities like
    sequence, structure, interaction, and literature.
    Can we use this to encode the protein and go term together?

    """
    
    def __init__(self, encoders: nn.ModuleDict, **kwargs):
        """Initialize the multi-modal encoder.

        Args:
            encoders: Dictionary of encoders for different modalities
            **kwargs: Additional encoder-specific parameters
        """
        super().__init__(**kwargs)
        self.encoders = encoders

    @abstractmethod
    def forward(self, protein_input: BatchProteinInput, go_input: Optional[BatchGOInput] = None) -> BatchEmbeddingOutput:
        """Forward pass."""
        pass

    def get_config(self) -> Dict[str, Any]:
        """Get the configuration of the multi-modal encoder."""
        config = super().get_config()
        config["encoders"] = {k: v.get_config() for k, v in self.encoders.items()}
        return config
    
    def __repr__(self):
        return f"{self.__class__.__name__}(encoders={self.encoders})"
    
    def __str__(self):
        return self.__repr__()
    