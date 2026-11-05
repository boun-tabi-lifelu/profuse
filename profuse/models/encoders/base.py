"""Base encoder classes for the ProFuSE deep learning framework."""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
from ..schema.inputs import BatchProteinInput, BatchGOInput
from ..schema.outputs import BatchResidueEmbeddingOutput, BatchProteinEmbeddingOutput, BatchEmbeddingOutput, BatchGOEmbeddingOutput
import torch
import torch.nn as nn


def zero_padded_residues(embeddings: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Zero positions at or past each protein's length in a padded (B, L, D) tensor.

    PLM encoders drop the BOS/EOS columns with ``[:, 1:-1]``, which only removes
    the longest sequence's EOS; shorter sequences keep their EOS and padding
    tokens. Zeroing them matches the zero-padded precomputed residue stores.
    """
    positions = torch.arange(embeddings.shape[1], device=embeddings.device)
    is_residue = positions.unsqueeze(0) < lengths.to(embeddings.device).unsqueeze(1)
    return embeddings.masked_fill(~is_residue.unsqueeze(-1), 0.0)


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
    """Encoder that reads precomputed protein-level embeddings from batch features.

    Parameters
    ----------
    feature_key : str
        **Required.** Key in ``protein_input.features`` that holds the
        precomputed embedding tensor.  Must match the ``feature_key`` used
        by the upstream ``PrecomputedEmbeddingFeaturizer`` / DataModule.
    source_name : str or None
        Human-readable name for provenance tracking.  Defaults to
        *feature_key* when not provided.
    output_dim : int or None
        Width of the precomputed embeddings, exposed to downstream modules.
    level : {"protein", "residue"}
        Whether the input tensor is protein-level or residue-level.
    """

    def __init__(
        self,
        feature_key: str,
        source_name: Optional[str] = None,
        output_dim: Optional[int] = None,
        level: str = "protein",
    ):
        super().__init__()
        if not feature_key:
            raise ValueError(
                "PrecomputedProteinEncoder requires an explicit, non-empty "
                "feature_key (e.g. 'esm2_8m_hf', 'esm1b_hf').  "
                "Set protein_encoder.feature_key in your model config."
            )
        self.feature_key = feature_key
        self.source_name = source_name or feature_key
        if level not in {"protein", "residue"}:
            raise ValueError(
                f"PrecomputedProteinEncoder level must be 'protein' or 'residue', got {level!r}."
            )
        self.level = level
        if output_dim is not None and int(output_dim) <= 0:
            raise ValueError(
                f"PrecomputedProteinEncoder.output_dim must be positive, got {output_dim}."
            )
        self.output_dim = int(output_dim) if output_dim is not None else None

    # ------------------------------------------------------------------ #
    # Config serialisation
    # ------------------------------------------------------------------ #
    def get_config(self) -> Dict[str, Any]:
        """Return config dict — used by checkpoint saving to record the
        feature_key this encoder was trained with."""
        return {
            "feature_key": self.feature_key,
            "source_name": self.source_name,
            "level": self.level,
            "output_dim": self.output_dim,
        }

    # ------------------------------------------------------------------ #
    # Forward
    # ------------------------------------------------------------------ #
    def forward(self, protein_input: BatchProteinInput) -> BatchProteinEmbeddingOutput | BatchResidueEmbeddingOutput:
        feats = protein_input.features
        if not isinstance(feats, dict) or self.feature_key not in feats:
            available = list(feats.keys()) if isinstance(feats, dict) else None
            raise ValueError(
                f"PrecomputedProteinEncoder expected features['{self.feature_key}'], "
                f"but got keys={available}.  "
                f"Ensure that your PrecomputedEmbeddingConfig.feature_key "
                f"(featuriser / DataModule) matches "
                f"protein_encoder.feature_key='{self.feature_key}'."
            )
        emb = feats[self.feature_key]
        if not isinstance(emb, torch.Tensor):
            raise ValueError(
                f"Expected tensor for features['{self.feature_key}'], "
                f"got {type(emb)} with shape {getattr(emb, 'shape', None)}"
            )

        if self.level == "residue":
            if emb.dim() != 3:
                raise ValueError(
                    f"Expected (B, L, d) tensor for residue features['{self.feature_key}'], "
                    f"got shape {getattr(emb, 'shape', None)}"
                )
            lengths = feats.get(f"{self.feature_key}__lengths")
            residue_indices = None
            if isinstance(lengths, torch.Tensor):
                residue_indices = [list(range(int(length.item()))) for length in lengths]
            return BatchResidueEmbeddingOutput(
                embeddings=emb,
                residue_indices=residue_indices,
                sources=[self.source_name],
            )

        if emb.dim() != 2:
            raise ValueError(
                f"Expected (B, d) tensor for features['{self.feature_key}'], "
                f"got {type(emb)} with shape {getattr(emb, 'shape', None)}"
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
        return {} 
    
    @abstractmethod
    def forward(self, go_input: BatchGOInput) -> BatchGOEmbeddingOutput:
        """Forward pass."""
        pass

class PrecomputedGOEncoder(BaseGOEncoder):
    """
    A lightweight encoder that treats a GO feature tensor as precomputed
    embeddings and wraps it in a BatchGOEmbeddingOutput.

    Use this in configs when you want to bypass heavy encoders and rely on
    precomputed embeddings loaded from Hugging Face or disk.

    ``feature_key`` selects the input tensor, ``source_name`` identifies its
    provenance (defaulting to ``feature_key``), and ``output_dim`` exposes the
    tensor width to downstream modules.
    """

    def __init__(
        self,
        feature_key: str,
        source_name: Optional[str] = None,
        output_dim: Optional[int] = None,
    ):
        super().__init__()
        if not feature_key:
            raise ValueError(
                "PrecomputedGOEncoder requires an explicit, non-empty feature_key."
            )
        if output_dim is not None and int(output_dim) <= 0:
            raise ValueError(
                f"PrecomputedGOEncoder.output_dim must be positive, got {output_dim}."
            )
        self.source_name = source_name or feature_key
        self.feature_key = feature_key
        self.output_dim = int(output_dim) if output_dim is not None else None

    def get_config(self) -> Dict[str, Any]:
        return {
            "feature_key": self.feature_key,
            "source_name": self.source_name,
            "output_dim": self.output_dim,
        }

    def forward(self, go_input: BatchGOInput) -> BatchGOEmbeddingOutput:
        emb = None
        if go_input.features is not None and self.feature_key in go_input.features:
            emb = go_input.features[self.feature_key]
        elif go_input.descriptions is not None:
            # Backward-compatible fallback for older callers that placed
            # precomputed tensors in the descriptions field.
            emb = go_input.descriptions

        if emb is None:
            raise ValueError(
                "PrecomputedGOEncoder expects precomputed embeddings in "
                f"BatchGOInput.features['{self.feature_key}']."
            )
        if not isinstance(emb, torch.Tensor):
            raise TypeError(
                f"PrecomputedGOEncoder expected embeddings to be a torch.Tensor, "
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
