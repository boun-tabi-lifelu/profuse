from typing import Optional, Dict, List, Literal, Union
from dataclasses import dataclass, field

OntologyAspect = Literal["MFO", "BPO", "CCO"]
StructureSource = Literal["pdb", "afdb"]

@dataclass
class StructureInfo:
    """
    Structure information for a protein.
    """
    source: StructureSource
    structure_id: str                 # e.g., "1AKE_A" or "AF-P00533-F1"
    chain: Optional[str] = None
    resolution: Optional[float] = None
    coverage: Optional[float] = None
    length: Optional[int] = None
    path: Optional[str] = None
    metadata: Dict[str, Union[str, float]] = field(default_factory=dict)

@dataclass
class GOAnnotation:
    """
    GO annotation for a protein.
    """
    term_id: str
    aspect: OntologyAspect
    evidence_code: Optional[str] = None

@dataclass
class ProteinRecord:
    """
    Protein record containing protein sequence, GO annotations, and structure information.
    """
    uid: str                          # UniProt ID
    sequence: Optional[str] = None
    go_annotations: List[GOAnnotation] = field(default_factory=list)
    structures: List[StructureInfo] = field(default_factory=list)
    preferred_structure_id: Optional[str] = None
    taxon_id: Optional[str] = None
    taxon_name: Optional[str] = None
    metadata: Dict[str, Union[str, float, int]] = field(default_factory=dict)

    def get_go_terms(self, aspect: Optional[OntologyAspect] = None) -> List[str]:
        """
        Get GO terms for a protein.
        """
        if aspect:
            return [a.term_id for a in self.go_annotations if a.aspect == aspect]
        return [a.term_id for a in self.go_annotations]

    def get_best_structure(self) -> Optional[StructureInfo]:
        """
        Get the best structure for a protein. 
        UniProt has multiple structures for a protein, and we need to choose the best one.
        We use the following criteria:
        - Resolution: higher is better
        - Coverage: higher is better
        - UniProt %70 coverage is need to be satisfied for choosing the best structure.
        - UniProt 90% identity is need to be satisfied for transfering the annotions
        If there are multiple structures with the same resolution, coverage, and length, we choose the first one.
        """
        pass # TODO: implement this # see issue #31  

@dataclass
class ProteinDataset:
    """
    Protein dataset containing protein records.
    """
    records: Dict[str, ProteinRecord] = field(default_factory=dict)

    def get_sequences(self) -> Dict[str, str]:
        """
        Get protein sequences for a dataset.
        Args:
            None
        Returns:
            Dict[str, str]: Dictionary mapping UniProt IDs to their protein sequences.
        """
        return {uid: rec.sequence for uid, rec in self.records.items()}

    def get_annotations(self, aspect: Optional[OntologyAspect] = None) -> Dict[str, List[str]]:
        """
        Get GO terms for a dataset.
        Args:
            aspect (Optional[OntologyAspect]): Optional ontology aspect to filter GO terms.
        Returns:
            Dict[str, List[str]]: Dictionary mapping UniProt IDs to their GO terms.
        """
        return {uid: rec.get_go_terms(aspect) for uid, rec in self.records.items()}

    def get_preferred_structures(self) -> Dict[str, StructureInfo]:
        """
        Get the preferred structures for a dataset.
        Args:
            None
        Returns:
            Dict[str, StructureInfo]: Dictionary mapping UniProt IDs to their preferred structures.
        """
        return {
            uid: rec.get_best_structure()
            for uid, rec in self.records.items()
            if rec.get_best_structure() is not None
        }

    def add_record(self, record: ProteinRecord):
        """
        Add a protein record to the dataset.
        Args:
            record (ProteinRecord): Protein record to add to the dataset.
        Returns:
            None
        """
        if record.uid in self.records:
            raise ValueError(f"Protein record with UID {record.uid} already exists in the dataset.")
        self.records[record.uid] = record

