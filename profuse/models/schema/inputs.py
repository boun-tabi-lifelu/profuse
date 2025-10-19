from dataclasses import dataclass
from typing import Optional, List, Any

@dataclass
class ProteinInput:
    """Container for protein data across multiple modalities."""
    protein_id: Optional[str] = None
    """Protein identifier"""
    sequence: Optional[str] = None
    """Amino acid sequence (string of one-letter codes)"""
    structure: Optional[Any] = None
    """Structural data (e.g., graph or coordinate info for a protein structure)"""
    domains: Optional[List[str]] = None
    """Domain/family identifiers or features"""
    interactions: Optional[Any] = None
    """Interaction network data (e.g., graph of protein-protein interactions)"""
    text: Optional[str] = None
    """Textual description or literature context for the protein (if available)"""
    features: Optional[Any] = None
    """Precomputed features (if any)"""

@dataclass
class GOInput:
    """Container for GO term data used for label embeddings."""
    go_terms: List[str]
    """List of GO term identifiers"""
    descriptions: Optional[List[str]] = None
    """Optional list of textual descriptions corresponding to each GO ID"""
    ontology_graph: Optional[Any] = None
    """Optional GO ontology graph or subgraph (for hierarchical encoding)"""

from dataclasses import dataclass
from typing import Optional, List, Any, Union

@dataclass
class BatchProteinInput:
    """Batched container for protein data across multiple modalities."""
    protein_ids: Optional[List[str]] = None
    """List of protein identifiers"""
    sequences: Optional[List[str]] = None
    """List of amino acid sequences"""
    structures: Optional[Union[List[Any], Any]] = None 
    """List of structural data (e.g., graphs or coordinate sets)"""
    domains: Optional[List[List[str]]] = None
    """List of domain/family feature lists"""
    interactions: Optional[List[Any]] = None
    """List of interaction graphs or data structures"""
    texts: Optional[List[str]] = None
    """List of textual descriptions for each protein"""
    labels: Optional[List[List[int]]] = None
    """List of one-hot encoded labels for each protein"""

    features: Optional[List[Any]] = None
    """List of precomputed features for each protein"""

    @classmethod
    def from_list(cls, inputs: List[ProteinInput]) -> "BatchProteinInput":
        # TODO: handle structrures that are pyg batch objects
        return cls(
            sequences=[inp.sequence for inp in inputs if inp.sequence is not None],
            structures=[inp.structure for inp in inputs if inp.structure is not None],
            domains=[inp.domains for inp in inputs if inp.domains is not None],
            interactions=[inp.interactions for inp in inputs if inp.interactions is not None],
            texts=[inp.text for inp in inputs if inp.text is not None],
            labels=[inp.labels for inp in inputs if inp.labels is not None],
            features=[inp.features for inp in inputs if inp.features is not None],
        )

@dataclass
class BatchGOInput:
    """Batched container for GO term data."""
    go_terms: List[List[str]]
    """List of GO term lists for each protein"""
    descriptions: Optional[List[List[str]]] = None
    """Optional list of description lists (per protein or per GO term)"""
    ontology_graphs: Optional[List[Any]] = None
    """Optional list of ontology subgraphs per input (or shared across batch)"""

    @classmethod
    def from_list(cls, inputs: List[GOInput]) -> "BatchGOInput":
        return cls(
            go_ids=[inp.go_ids for inp in inputs if inp.go_ids is not None],
            descriptions=[inp.descriptions for inp in inputs if inp.descriptions is not None],
            ontology_graphs=[inp.ontology_graph for inp in inputs if inp.ontology_graph is not None],
        )
