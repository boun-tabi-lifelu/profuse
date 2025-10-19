from dataclasses import dataclass
from typing import List, Optional, Union
import torch


@dataclass
class EmbeddingOutput:
    """Base class for embedding outputs."""
    embeddings: Union[torch.Tensor, List[torch.Tensor]]
    """Tensor of shape (L, d) containing embeddings for L residues."""
    sources: Optional[List[str]] = None
    """Optional: sources of the embeddings. e.g., 'ESM2-650M-L33', 'GVP'"""

@dataclass
class ResidueEmbeddingOutput(EmbeddingOutput):
    """Embeddings at the residue (amino-acid) level for a protein. Supports multiple layers."""
    embeddings: Union[torch.Tensor, List[torch.Tensor]]
    """Tensor of shape (L, d) containing embeddings for L residues."""
    residue_indices: Optional[List[int]] = None
    """Optional: original indices of residues (e.g., if any padding or trimming applied)."""
    sources: Optional[List[str]] = None
    """Optional: sources of the embeddings. e.g., 'ESM2-650M-L33', 'GVP'"""


@dataclass
class ProteinEmbeddingOutput(EmbeddingOutput):
    """Embedding at the whole-protein level."""
    embeddings: Union[torch.Tensor, List[torch.Tensor]]
    """Tensor of shape (d,) or (batch, d) representing protein-level features."""
    sources: Optional[List[str]] = None
    """Optional: sources of the embeddings. e.g., 'ESM2-650M-L33', 'GVP'"""
    

@dataclass
class GOEmbeddingOutput(EmbeddingOutput):
    """Embedding(s) for GO terms (labels)."""
    embeddings: Union[torch.Tensor, List[torch.Tensor]]
    """Tensor of shape (N, d) for N GO terms, each embedded in d-dim space."""
    sources: Optional[List[str]] = None
    """Optional: sources of the embeddings."""
    term_ids: Optional[List[str]] = None
    """List of GO term IDs corresponding to each embedding (same order as in tensor)."""


@dataclass
class FusionOutput(EmbeddingOutput):
    """Output of a fusion mechanism, e.g., label-aware attention results."""
    embeddings: Union[torch.Tensor, List[torch.Tensor]]
    """Tensor of shape (L, d) containing embeddings for L residues."""
    sources: Optional[List[str]] = None
    """Optional: sources of the embeddings. e.g., 'ESM2-650M-L33', 'GVP'"""


@dataclass
class AnnotationOutput:
    """Final output containing protein function prediction results."""
    scores: torch.Tensor
    """Raw prediction scores for each GO term (shape: C or (batch, C))."""
    probabilities: Optional[torch.Tensor] = None
    """Optional probability scores (e.g., after sigmoid) for each GO term."""
    protein_id: Optional[str] = None
    """Protein identifier"""

from dataclasses import dataclass
from typing import List, Optional, Union
import torch

@dataclass
class BatchEmbeddingOutput:
    """Batched embedding output."""
    embeddings: Union[torch.Tensor, List[torch.Tensor]]
    """Each entry is a (d,) tensor or list of (d,) tensors."""
    sources: Optional[List[str]] = None

@dataclass
class BatchResidueEmbeddingOutput(BatchEmbeddingOutput):
    """Batched residue-level embeddings for multiple proteins. 
    Multi-source/modalities are supported as a list of tensors.
    """
    embeddings: Union[torch.Tensor, List[torch.Tensor]]
    """Each entry is for one protein; can be a single tensor (L, d) or list of tensors (L, d) for multi-layer."""
    residue_indices: Optional[List[Optional[List[int]]]] = None
    """List of residue index lists per protein (None if not used)."""
    sources: Optional[List[str]] = None
    """Sources of embeddings, can be shared or inferred from model."""
    batch_info: Optional[torch.Tensor] = None
    """Tensor indicating protein membership for each residue in the batch."""


@dataclass
class BatchProteinEmbeddingOutput(BatchEmbeddingOutput):
    """Batched whole-protein embeddings, each possibly multi-layer or multi-source."""
    embeddings: Union[torch.Tensor, List[torch.Tensor]]
    """Each entry is a (d,) tensor or list of (d,) tensors."""
    sources: Optional[List[str]] = None


@dataclass
class BatchGOEmbeddingOutput(BatchEmbeddingOutput):
    """Batched GO term embeddings. Handles variable terms per protein and multi-view per term."""
    embeddings: Union[torch.Tensor, List[torch.Tensor]]
    """Each entry is a (N, d) tensor or list of (N, d) tensors for N GO terms."""
    term_ids: Optional[List[List[str]]] = None
    """GO term IDs for each item in the batch."""
    sources: Optional[List[str]] = None


@dataclass
class BatchFusionOutput(BatchEmbeddingOutput):
    """Batched output from a fusion mechanism (e.g., label-aware attention). """
    embeddings: Union[torch.Tensor, List[torch.Tensor]]
    """Each entry is (L, d) or list of (L, d) tensors (e.g., multi-layer fusion per protein)."""
    sources: Optional[List[str]] = None


@dataclass
class BatchAnnotationOutput:
    """Final prediction output for batched proteins."""
    logits: torch.Tensor
    """(B, C) raw scores for each protein and GO term."""
    probabilities: Optional[torch.Tensor] = None
    """Optional (B, C) probabilities (e.g., after sigmoid)."""
    protein_ids: Optional[List[str]] = None
    """List of protein identifiers"""
