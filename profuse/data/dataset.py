import json
import logging
import re
import numpy as np
import pandas as pd
from collections import defaultdict
from typing import Optional, Dict, List, Literal, Union, Callable, Iterator, Any, Iterable, Tuple, Set
from dataclasses import dataclass, field
from pathlib import Path
from dataclasses import asdict, is_dataclass
from Bio.SeqRecord import SeqRecord
from Bio.Seq import Seq
from Bio import SeqIO
import copy
from profuse.data.sequence_utils import cdhit_wrapper
from profuse.data.goontology import GOOntology

try:
    from graphein.protein.utils import download_pdb_multiprocessing, download_alphafold_structure
except ModuleNotFoundError:
    download_pdb_multiprocessing = None  # type: ignore[assignment]
    download_alphafold_structure = None  # type: ignore[assignment]

try:
    import h5py
except ImportError:
    h5py = None  # type: ignore

try:
    import lmdb
except ImportError:
    lmdb = None  # type: ignore

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)
OntologyAspect = Literal["MFO", "BPO", "CCO"]
StructureSource = Literal["pdb", "afdb"]
AnnotationLayout = Literal["long", "flat", "auto"]
EvidenceType = Optional[Union[str, List[str]]]
DatasetSaveFormat = Literal["json", "csv", "parquet", "hdf5", "lmdb"]
DatasetLoadFormat = Literal["json", "parquet", "hdf5", "lmdb"]


def _json_safe_metadata(value: Any) -> Any:
    """Convert dataset metadata to deterministic JSON-compatible values."""
    if isinstance(value, dict):
        return {str(k): _json_safe_metadata(v) for k, v in value.items()}
    if isinstance(value, (set, frozenset)):
        return sorted(_json_safe_metadata(v) for v in value)
    if isinstance(value, tuple):
        return [_json_safe_metadata(v) for v in value]
    if isinstance(value, list):
        return [_json_safe_metadata(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value

def _evidence_codes_to_list(evidence_code) -> List[str]:
    """Normalize evidence_code field to a list of strings."""
    if evidence_code is None:
        return []
    if isinstance(evidence_code, str):
        if '|' in evidence_code:
            return [x.strip() for x in evidence_code.split('|') if x.strip()]
        return [evidence_code]
    if isinstance(evidence_code, (list, tuple, set)):
        return [str(x) for x in evidence_code]
    # fallback
    return [str(evidence_code)]


def _effective_structure_coverage(structure: "StructureInfo") -> float:
    """Estimate coverage, preferring explicit coverage and falling back to residue spans."""
    if structure.coverage is not None:
        try:
            return float(structure.coverage)
        except (TypeError, ValueError):
            pass

    try:
        length = int(structure.length or 0)
        start = int((structure.metadata or {}).get("start", 0) or 0)
        end = int((structure.metadata or {}).get("end", 0) or 0)
        if length > 0 and end >= start >= 1:
            covered = min(length, end) - max(1, start) + 1
            return max(0.0, min(1.0, covered / float(length)))
    except (TypeError, ValueError, AttributeError):
        pass

    return 0.0


def _effective_structure_resolution(structure: "StructureInfo") -> float:
    """Estimate resolution, penalizing missing values so resolved structures win ties."""
    if structure.resolution is not None:
        try:
            return float(structure.resolution)
        except (TypeError, ValueError):
            pass
    return float("inf")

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
    method: Optional[str] = None
    length: Optional[int] = None
    path: Optional[str] = None
    file_key: Optional[str] = None
    metadata: Dict[str, Union[str, float]] = field(default_factory=dict)

@dataclass
class GOAnnotation:
    """
    GO annotation for a protein.
    """
    term_id: str
    aspect: Optional[OntologyAspect] = None
    evidence_code: EvidenceType = None

    def __post_init__(self):
        # Normalize evidence_code to a list
        self.evidence_code = _evidence_codes_to_list(self.evidence_code)

@dataclass
class ProteinRecord:
    """
    Protein record containing protein sequence, GO annotations, and structure information.
    """
    uid: str                          # UniProt ID
    sequence: Optional[str] = None
    labels: Optional[List[int]] = None
    go_annotations: List[GOAnnotation] = field(default_factory=list)
    structures: Dict[str, StructureInfo] = field(default_factory=dict)
    preferred_structure_id: Optional[str] = None  # key into `structures`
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
        Get the best available structure for a protein.

        Preference order:
        - Use `preferred_structure_id` if it is already set.
        - Otherwise rank PDB structures by highest coverage, then lowest resolution.
        - If no PDB structure is available, fall back to the best remaining structure.
        """
        if not self.structures:
            return None

        if self.preferred_structure_id and self.preferred_structure_id in self.structures:
            return self.structures[self.preferred_structure_id]

        def _rank(item: tuple[str, StructureInfo]) -> tuple[float, float, str, str]:
            _, structure = item
            coverage = _effective_structure_coverage(structure)
            resolution = _effective_structure_resolution(structure)
            return (-coverage, resolution, structure.structure_id or "", structure.chain or "")

        pdb_candidates = [
            (key, structure)
            for key, structure in self.structures.items()
            if (structure.source or "").lower() == "pdb"
        ]
        candidates = pdb_candidates if pdb_candidates else list(self.structures.items())
        return min(candidates, key=_rank)[1]

def dataclass_to_dict(obj):
    if isinstance(obj, list):
        return [dataclass_to_dict(o) for o in obj]
    elif is_dataclass(obj):
        return asdict(obj)
    elif isinstance(obj, dict):
        return {k: dataclass_to_dict(v) for k, v in obj.items()}
    else:
        return obj

def dict_to_protein_record(d):
    structures = _deserialize_structures(d.get("structures", {}))

    return ProteinRecord(
        uid=d["uid"],
        sequence=d.get("sequence"),
        labels=d.get("labels"),
        go_annotations=[GOAnnotation(**a) for a in d.get("go_annotations", [])],
        structures=structures,
        preferred_structure_id=d.get("preferred_structure_id"),
        taxon_id=d.get("taxon_id"),
        taxon_name=d.get("taxon_name"),
        metadata=d.get("metadata", {}),
    )


def _deserialize_structures(structures_raw: Any) -> Dict[str, StructureInfo]:
    """Reconstruct structure metadata from JSON-style dicts or flat table strings."""
    if isinstance(structures_raw, dict):
        return {
            key: StructureInfo(**value) if isinstance(value, dict) else value
            for key, value in structures_raw.items()
        }

    if structures_raw is None:
        return {}

    if isinstance(structures_raw, float) and pd.isna(structures_raw):
        return {}

    if isinstance(structures_raw, str):
        entries = [entry.strip() for entry in structures_raw.split(";") if entry.strip()]
    elif isinstance(structures_raw, (list, tuple, set)):
        entries = [str(entry).strip() for entry in structures_raw if str(entry).strip()]
    else:
        logger.debug("Skipping unsupported structures field type: %s", type(structures_raw))
        return {}

    structures: Dict[str, StructureInfo] = {}
    for entry in entries:
        source, separator, structure_id = entry.partition(":")
        if not separator:
            logger.debug("Skipping malformed structure entry without source prefix: %s", entry)
            continue

        source = source.strip().lower()
        structure_id = structure_id.strip()
        if not source or not structure_id:
            continue

        structures[f"{source}:{structure_id}"] = StructureInfo(
            source=source,
            structure_id=structure_id,
        )

    return structures

@dataclass
class ProteinDataset:
    """
    Protein dataset containing protein records.
    """
    records: Dict[str, ProteinRecord] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __add__(self, other: "ProteinDataset") -> "ProteinDataset":
        """
        Concatenate two ProteinDataset objects with the `+` operator.

        Behaviour:
        - Returns a NEW ProteinDataset.
        - Keeps ALL records, even if some protein IDs appear in both datasets.
        - When duplicates are found, the later copy is stored under a dict key suffixed
          with _1, _2, etc. Only the key changes: record.uid keeps the real protein ID,
          and every ID-returning method and writer uses record.uid.
        - Split info stored in ProteinRecord.metadata remains untouched.

        Example:
            ds_all = train_ds + val_ds + test_ds
        """
        if not isinstance(other, ProteinDataset):
            raise TypeError(f"Can only add ProteinDataset, got {type(other)}")
        rename_count = 0
        merged = ProteinDataset()
        merged.records = {}
        merged.metadata = {**self.metadata, **other.metadata}

        # Helper to generate unique ids
        def _unique_uid(uid: str, existing: set[str]) -> str:
            if uid not in existing:
                return uid
            i = 1
            new_uid = f"{uid}_{i}"
            while new_uid in existing:
                i += 1
                new_uid = f"{uid}_{i}"
            return new_uid

        existing_ids = set()

        # Add records from self
        for uid, rec in self.records.items():
            merged.records[uid] = rec
            existing_ids.add(uid)

        # Add records from other, renaming duplicates
        for uid, rec in other.records.items():
            new_uid = _unique_uid(uid, existing_ids)
            if new_uid != uid:
                rename_count += 1
                logger.warning("Renaming duplicate protein ID '%s' to '%s'", uid, new_uid)
                # Clone the record under the suffixed key; record.uid stays the real ID.
                new_rec = copy.deepcopy(rec)
                merged.records[new_uid] = new_rec
            else:
                merged.records[uid] = rec
            existing_ids.add(new_uid)
        if rename_count > 0:
            logger.info("Total renamed protein IDs due to duplicates: %d", rename_count)
        return merged
    

    def _unique_uid_records(self) -> Iterator[ProteinRecord]:
        """
        Yield one record per protein ID (record.uid), in insertion order.

        A merged dataset (see __add__) holds one record per split for a protein listed
        in several splits; only the first of them is yielded.
        """
        seen: Set[str] = set()
        for rec in self.records.values():
            if rec.uid in seen:
                continue
            seen.add(rec.uid)
            yield rec

    def get_protein_ids(self) -> List[str]:
        """
        Get all protein IDs in the dataset.

        IDs are record.uid values, each listed once, not the dict keys: a protein that
        appears in several splits of a merged dataset is stored under a suffixed key
        (<uid>_1) but is still one protein.

        Returns:
            List of protein IDs
        """
        return [rec.uid for rec in self._unique_uid_records()]

    def get_sequences(self) -> Dict[str, str | None]:
        """
        Get protein sequences mapped by UniProt ID (record.uid).

        Returns:
            Dict[str, str | None]: Dictionary mapping UniProt IDs to their protein sequences.
        """
        return {rec.uid: rec.sequence for rec in self._unique_uid_records()}
    
    def get_go_terms(self, aspect: Optional[OntologyAspect] = None) -> List[str]:
        """
        Get GO terms for a dataset.
        Args:
            aspect (Optional[OntologyAspect]): Optional ontology aspect to filter GO terms.
        Returns:
            List[str]: List of GO terms.
        """
        if aspect:
            return sorted({ann.term_id for record in self.records.values() for ann in record.go_annotations if ann.aspect == aspect})
        else:
            return sorted({ann.term_id for record in self.records.values() for ann in record.go_annotations})
    
    def get_annotations(self, aspect: Optional[OntologyAspect] = None) -> Dict[str, List[str]]:
        """
        Get GO terms for a dataset.
        Args:
            aspect (Optional[OntologyAspect]): Optional ontology aspect to filter GO terms.
        Returns:
            Dict[str, List[str]]: Dictionary mapping UniProt IDs (record.uid) to their GO
            terms. A protein with one record per split gets the union of their terms.
        """
        merged: Dict[str, Dict[str, None]] = {}
        for rec in self.records.values():
            merged.setdefault(rec.uid, {}).update(dict.fromkeys(rec.get_go_terms(aspect)))
        return {uid: list(terms) for uid, terms in merged.items()}
        
        
    def get_class_weights(self) -> Dict[int, float]:
        """
        Estimate class weights for multi-label classification using inverse frequency:
            weight[c] = n_samples / (n_positive[c])
        
        Returns:
            Dict[int, float]: Mapping from class index to weight.
        """
  

        # Collect one-hot label vectors
        label_matrix = []
        for record in self.records.values():
            if record.labels is None:
                continue
            if all(isinstance(x, (int, float)) for x in record.labels):
                label_matrix.append(record.labels)
            else:
                raise ValueError("Expected labels to be multi-hot encoded. Call transform_labels(..., multi_hot=True) first.")

        if not label_matrix:
            raise ValueError("No label data found. Make sure you called transform_labels with multi_hot=True.")

        label_matrix = np.array(label_matrix)
        n_samples, n_classes = label_matrix.shape

        # Count positives per class
        positives_per_class = np.sum(label_matrix, axis=0)  # shape: [n_classes]

        # Avoid division by zero (e.g., class never appears)
        weights = {}
        for c in range(n_classes):
            if positives_per_class[c] == 0:
                weights[c] = 0.0
            else:
                weights[c] = n_samples / positives_per_class[c]

        return weights
    
    def get_total_proteins(self) -> int:
        """
        Get the total number of proteins in the dataset.
        
        Returns:
            Number of proteins
        """
        return len(self.records)

 
    def get_protein_record(self, protein_id: str) -> Optional[ProteinRecord]:
        """
        Get a specific protein record by ID.
        
        Args:
            protein_id: Protein identifier
            
        Returns:
            ProteinRecord if found, None otherwise
        """
        return self.records.get(protein_id)

    def get_sequence(self, protein_id: str) -> Optional[str]:
        """
        Get the protein sequence for a given protein ID.
        
        Args:
            protein_id: Protein identifier
            
        Returns:
            Protein sequence if available, None otherwise
        """
        record = self.get_protein_record(protein_id)
        return record.sequence if record else None
    
    def get_number_of_go_terms(self, protein_id: str, aspect: Optional[OntologyAspect] = None) -> Optional[int]:
        """
        Get the count of GO terms for a specific protein.
        
        Args:
            protein_id: Protein identifier
            aspect: Optional GO aspect to filter by
            
        Returns:
            Number of GO terms or None if protein not found
        """
        if aspect and aspect not in ["MFO", "BPO", "CCO"]:
            raise ValueError(f"Unsupported aspect: '{aspect}'. Supported: MFO, BPO, CCO")
        record = self.get_protein_record(protein_id)
        if record is None:
            logger.warning(f"Protein ID not found: {protein_id}")
            return None
        
        if aspect:
            return len([ann for ann in record.go_annotations if ann.aspect == aspect])
        else:
            return len(record.go_annotations)

    def get_all_go_terms(self, protein_id: str) -> Optional[Dict[str, List[str]]]:
        """
        Get all GO terms for a protein organized by aspect.
        
        Args:
            protein_id: Protein identifier
            
        Returns:
            Dictionary mapping aspects to lists of GO terms, or None if protein not found
        """
        record = self.get_protein_record(protein_id)
        if record is None:
            logger.warning(f"Protein ID not found: {protein_id}")
            return None
        
        result = {"MFO": [], "BPO": [], "CCO": []}
        for annotation in record.go_annotations:
            result[annotation.aspect].append(annotation.term_id)
        
        return result

    def get_preferred_structures(self) -> Dict[str, StructureInfo | None]:
        """
        Get the preferred structures for a dataset.
        Args:
            None
        Returns:
            Dict[str, StructureInfo]: Dictionary mapping UniProt IDs to their preferred structures.
        """
        preferred: Dict[str, StructureInfo | None] = {}
        for record in self._unique_uid_records():
            best_structure = record.get_best_structure()
            if best_structure is not None:
                preferred[record.uid] = best_structure
        return preferred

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
    

    
    def _filter_by_func(self, filter_func: Callable[[ProteinRecord], bool], inplace: bool = True) -> "ProteinDataset":
        """
        Filter the dataset by a function.
        """
        if inplace:
            self.records = {id: record for id, record in self.records.items() if filter_func(record)}
            return self
        else:
            filtered_records: Dict[str, ProteinRecord] = {}
            for uid, record in self.records.items():
                record_copy = copy.deepcopy(record)
                if filter_func(record_copy):
                    filtered_records[uid] = record_copy
            return ProteinDataset(filtered_records)
        
    def filter_by_aspect(self, aspect: OntologyAspect, inplace: bool = True) -> "ProteinDataset":
        """
        Filter the dataset to keep only proteins with GO annotations from the specified aspect.
        Also removes annotations from other aspects for each protein.
        
        Args:
            aspect (OntologyAspect): GO aspect to retain ("MFO", "BPO", or "CCO").
            inplace (bool): If True, modify the dataset in place. If False, return a new filtered dataset.
        
        Returns:
            ProteinDataset: The filtered dataset.
        """
        def filter_func(record: ProteinRecord) -> bool:
            # Keep only annotations of the desired aspect
            record.go_annotations = [a for a in record.go_annotations if a.aspect == aspect]
            return bool(record.go_annotations)  # Only keep if there is at least one

        return self._filter_by_func(filter_func, inplace)

    def filter_by_aspects(self, aspects: Iterable[str], inplace: bool = True) -> "ProteinDataset":
        wanted = set(aspects)
        def filter_func(record: ProteinRecord) -> bool:
            # keep only annotations in wanted; drop others
            record.go_annotations = [a for a in record.go_annotations if a.aspect in wanted]
            return bool(record.go_annotations)
        return self._filter_by_func(filter_func, inplace)

    def apply_aspects_from_map(self, go2aspect: Dict[str, str]) -> int:
        """
        Fill/overwrite annotation.aspect using a GO_ID -> aspect map.
        Returns the number of annotations updated.
        """
        updated = 0
        for rec in self.records.values():
            for ann in rec.go_annotations:
                asp = go2aspect.get(ann.term_id)
                if asp and ann.aspect != asp:
                    ann.aspect = asp
                    updated += 1
        return updated
    
    def filter_by_go_terms(self, go_terms: List[str], inplace: bool = True) -> "ProteinDataset":
        """
        Filter the dataset by GO terms.
        """
        raise NotImplementedError("Filter by GO terms is not implemented yet.")
 
    def filter_by_evidence(self, evidence_codes: List[str], inplace: bool = True) -> "ProteinDataset":
        """
        Filter the dataset by evidence codes.
        Args:
            evidence_codes (List[str]): List of evidence codes to filter by.
            inplace (bool): Whether to filter the dataset in place.
        Returns:
            ProteinDataset: Filtered dataset.
        """        
        allowed_codes = [code.upper() for code in evidence_codes]
        def process(records: Dict[str, ProteinRecord]) -> Dict[str, ProteinRecord]:
            out = {}
            for uid, record in records.items():
                kept = []
                for a in record.go_annotations or []:
                    codes = _evidence_codes_to_list(a.evidence_code)
                    if any(c.upper() in allowed_codes for c in codes):
                        kept.append(a)

                if not kept:
                    continue  # drop this protein
                if inplace:
                    record.go_annotations = kept
                    out[uid] = record
                else:
                    r = copy.deepcopy(record)
                    r.go_annotations = kept
                    out[uid] = r
            return out

        if inplace:
            self.records = process(self.records)
            return self
        else:
            return ProteinDataset(process(self.records))
        
    
    def filter_by_protein_ids(self, protein_ids: Union[List[str], set[str]], inplace: bool = True) -> "ProteinDataset":
        """
        Filter the dataset by protein IDs.
        Args:
            protein_ids (List[str]): List of protein IDs to filter by.
            inplace (bool): Whether to filter the dataset in place.
        Returns:
            ProteinDataset: Filtered dataset.
        """
        def filter_func(record: ProteinRecord) -> bool:
            return record.uid in protein_ids
        return self._filter_by_func(filter_func, inplace)
    
    def filter_by_species(self, species: str, inplace: bool = True) -> "ProteinDataset":
        """
        Filter the dataset by species.
        Args:
            species (str): Species to filter by.
            inplace (bool): Whether to filter the dataset in place.
        Returns:
            ProteinDataset: Filtered dataset.
        """
        def filter_func(record: ProteinRecord) -> bool:
            return record.taxon_id == species
        return self._filter_by_func(filter_func, inplace)
    
    def filter_by_structure_source(self, structure_source: StructureSource, inplace: bool = True) -> "ProteinDataset":
        """
        Filter the dataset by structure source.
        Args:
            structure_source (StructureSource): Structure source to filter by.
            inplace (bool): Whether to filter the dataset in place.
        Returns:
            ProteinDataset: Filtered dataset.
        """
        def filter_func(record: ProteinRecord) -> bool:
            selected_structures = {
                key: structure
                for key, structure in record.structures.items()
                if structure.source == structure_source
            }
            record.structures = selected_structures
            if record.preferred_structure_id not in selected_structures:
                record.preferred_structure_id = None
            return bool(selected_structures)
        return self._filter_by_func(filter_func, inplace)
       
    def filter_by_taxon_id(self, taxon_id: str, inplace: bool = True) -> "ProteinDataset":
        """
        Filter the dataset by taxon ID.
        Args:
            taxon_id (str): Taxon ID to filter by.
            inplace (bool): Whether to filter the dataset in place.
        Returns:
            ProteinDataset: Filtered dataset.
        """
        def filter_func(record: ProteinRecord) -> bool:
            return record.taxon_id == taxon_id
        return self._filter_by_func(filter_func, inplace)
        
    def filter_redundant_sequences(self, threshold: float = 0.95, inplace: bool = True) -> "ProteinDataset":
        """
        Filter the dataset by redundant sequences.
        Args:
            threshold (float): Threshold for CD-HIT clustering.
            inplace (bool): Whether to filter the dataset in place.
        Returns:
            ProteinDataset: Filtered dataset.
        """
        # get sequences and ids
        sequences = self.get_sequences()
        ids = list(sequences.keys())
        # use cdhit to cluster sequences
        _, cluster2pdb = cdhit_wrapper(ids, sequences.values(), threshold)

        # Get representative protein IDs (first one in each cluster)
        representatives = set(cluster[0] for cluster in cluster2pdb.values())
        def filter_func(record: ProteinRecord) -> bool:
            return record.uid in representatives
        
        return self._filter_by_func(filter_func, inplace)
    
    def get_split(self, split: Literal["train", "val", "test"]) -> "ProteinDataset":
        """
        Get a split of the dataset, keyed by record.uid.

        In a merged dataset a protein listed in several splits is stored under a
        suffixed key (<uid>_1, see __add__). Within one split its ID is unique, so the
        returned split is keyed by the real ID again and key-based lookups
        (``split.records[uid]``) agree with get_protein_ids().
        """
        part = self._filter_by_func(lambda r: r.metadata.get("split") == split, inplace=False)
        uids = [rec.uid for rec in part.records.values()]
        if len(set(uids)) == len(uids):
            part.records = {rec.uid: rec for rec in part.records.values()}
        else:
            logger.warning(
                "Split '%s' holds %d records but only %d distinct protein IDs; keeping the "
                "stored keys.",
                split,
                len(uids),
                len(set(uids)),
            )
        return part

    def filter_best_structures(self, inplace: bool = True) -> "ProteinDataset":
        """
        Filter the dataset by best structures.
        """
        target = self if inplace else copy.deepcopy(self)

        for record in target.records.values():
            if not record.structures:
                continue

            selected_key: Optional[str] = None
            if record.preferred_structure_id in record.structures:
                selected_key = record.preferred_structure_id
            else:
                best_structure = record.get_best_structure()
                if best_structure is None:
                    continue
                for key, structure in record.structures.items():
                    if structure == best_structure:
                        selected_key = key
                        break

            if selected_key is None:
                continue

            record.structures = {selected_key: record.structures[selected_key]}
            record.preferred_structure_id = selected_key

        return target
    

    def filter_annotations_from_uniprot(self) -> "ProteinDataset":
        pass # TODO: implement this

    def compute_go_support(
        self,
        *,
        aspects: Iterable[OntologyAspect] = ("MFO", "BPO", "CCO"),
    ) -> Dict[str, Dict[str, int]]:
        """
        Compute protein-level support for each GO term (after propagation).
        A protein contributes at most 1 count to a GO term.

        Args:
            aspects: Aspects to include (defaults to all three).

        Returns:
            { aspect: { GO_ID: support_count, ... }, ... }
        """
        from collections import Counter

        aspects = tuple(aspects)
        # Per-aspect counters of GO_ID -> #proteins
        support: Dict[str, Counter] = {a: Counter() for a in aspects}

        for rec in self.records.values():
            # Collect unique terms per aspect for this protein
            per_aspect_terms: Dict[str, Set[str]] = {a: set() for a in aspects}
            for ann in rec.go_annotations:
                asp = ann.aspect
                if asp in per_aspect_terms and ann.term_id:
                    per_aspect_terms[asp].add(ann.term_id)

            # Update counters with unique terms from this protein
            for a in aspects:
                if per_aspect_terms[a]:
                    support[a].update(per_aspect_terms[a])

        # Convert Counters to plain dicts for a stable, JSON-serializable return
        return {a: dict(support[a]) for a in aspects}
    
    def manage_obsolete_terms(
        self,
        go_ontology: 'GOOntology',
        strategy: Literal["remove", "replace", "keep"] = "replace",
        inplace: bool = True
    ) -> Tuple["ProteinDataset", Dict[str, int]]:
        """
        Handle obsolete GO terms in the dataset based on strategy.
        
        This method uses the obsolete term information collected during GOOntology.load()
        to clean dataset annotations BEFORE aspect mapping.
        
        Args:
            go_ontology: A preloaded GOOntology instance (with obsolete terms collected)
            strategy: How to handle obsolete terms:
                - "remove": Remove obsolete terms from annotations
                - "replace": Replace with replaced_by term if available, else remove
                - "keep": Keep obsolete terms as-is (aspect will remain None)
            inplace: If False, returns a deep-copied dataset with updates
        
        Returns:
            Tuple of (dataset, stats) where stats contains:
                - "obsolete_found": number of obsolete terms found
                - "obsolete_removed": number of terms removed
                - "obsolete_replaced": number of terms replaced
                - "obsolete_kept": number of obsolete terms kept
        """
        import copy
        from collections import defaultdict
    
        ds = self if inplace else copy.deepcopy(self)
    
        stats = {
            "obsolete_found": 0,
            "obsolete_removed": 0,
            "obsolete_replaced": 0,
            "obsolete_kept": 0,
            "duplicates_merged": 0
        }
    
        for uid, rec in ds.records.items():
            # Track term_id -> evidence codes for merging
            term_to_evidence: Dict[str, set] = defaultdict(set)
            term_to_aspect: Dict[str, Optional[str]] = {}
        
            # First pass: handle obsolete terms and collect evidence
            temp_annotations = []
            for ann in rec.go_annotations:
                # Get current evidence as set
                current_evidence = set(ann.evidence_code) if isinstance(ann.evidence_code, list) else {ann.evidence_code} if ann.evidence_code else set()
            
                if go_ontology.is_obsolete(ann.term_id):
                    stats["obsolete_found"] += 1
                
                    new_term = go_ontology.handle_obsolete_term(ann.term_id, strategy)
                
                    if new_term is None:
                        # Remove
                        stats["obsolete_removed"] += 1
                        continue
                    elif new_term != ann.term_id:
                        # Replaced
                        stats["obsolete_replaced"] += 1
                        ann.term_id = new_term
                        # Aspect will be set in fix_go_aspects
                    else:
                        # Term kept as-is (will have None aspect)
                        stats["obsolete_kept"] += 1
            
                # Collect evidence for this term
                term_to_evidence[ann.term_id].update(current_evidence)
                term_to_aspect[ann.term_id] = ann.aspect
                temp_annotations.append(ann)
        
            # Second pass: merge duplicates
            final_annotations = []
            seen_terms = set()
        
            for ann in temp_annotations:
                if ann.term_id in seen_terms:
                    # Duplicate - skip it (evidence already merged)
                    stats["duplicates_merged"] += 1
                    continue
            
                seen_terms.add(ann.term_id)
            
                # Set merged evidence codes
                ann.evidence_code = sorted(list(term_to_evidence[ann.term_id]))
                ann.aspect = term_to_aspect[ann.term_id]
                final_annotations.append(ann)
        
            rec.go_annotations = final_annotations
    
        return ds, stats
    
    def align_go_aspects(
        self,
        go_ontology: GOOntology,
        *,
        aspects: Iterable[OntologyAspect] = ("MFO", "BPO", "CCO"),
        inplace: bool = True,
        return_seeds: bool = False,
    ) -> Tuple["ProteinDataset", Dict[str, int]] | Tuple["ProteinDataset", Dict[str, int], Dict[str, Dict[str, list[str]]]]:
        """
        Ensure each GOAnnotation.aspect matches the GO DAG (via GOOntology.aspect_of),
        and (optionally) return per-aspect seeds for later propagation.

        Args:
            go_ontology: A preloaded GOOntology instance.
            aspects: Which aspects to consider.
            inplace: If False, returns a deep-copied dataset with updates.
            return_seeds: If True, also returns {aspect: {uid: [term_ids...]}} built during the pass.

        Returns:
            (dataset, stats) or (dataset, stats, seeds_by_aspect)
                stats = {"aspect_updates": int}
        """
        import copy

        ds = self if inplace else copy.deepcopy(self)
        aspects = tuple(aspects)
        records = ds.records

        aspect_cache: Dict[str, Optional[OntologyAspect]] = {}  # GO ID -> aspect
        seeds_by_aspect: Dict[str, Dict[str, list[str]]] = {a: defaultdict(list) for a in aspects}
        updated_aspects = 0

        for uid, rec in records.items():
            for ann in rec.go_annotations:
                asp = aspect_cache.get(ann.term_id)
                if asp is None:
                    asp = go_ontology.aspect_of(ann.term_id)
                    aspect_cache[ann.term_id] = asp

                if asp and ann.aspect != asp:
                    ann.aspect = asp
                    updated_aspects += 1

                if asp in aspects:
                    seeds_by_aspect[asp][uid].append(ann.term_id)

        stats = {"aspect_updates": updated_aspects}
        if return_seeds:
            return ds, stats, seeds_by_aspect
        else:
            return ds, stats

    def propagate_go_annotations(
        self,
        go_ontology: GOOntology,
        *,
        aspects: Iterable[OntologyAspect] = ("MFO", "BPO", "CCO"),
        inplace: bool = True,
    ) -> Tuple["ProteinDataset", Dict[str, int]]:
        """
        Batch-propagate GO annotations per aspect after ensuring aspects are correct via fix_go_aspects().

        - Always returns (dataset, stats), where dataset == self if inplace=True, otherwise a deep copy.
        - Preserves evidence codes and ensures deterministic ordering of propagated annotations.

        Args:
            go_ontology: A preloaded GOOntology instance.
            aspects: Iterable of ontology aspects ("MFO", "BPO", "CCO").
            inplace: Whether to modify the current dataset or return a new propagated copy.

        Returns:
            Tuple[ProteinDataset, Dict[str, int]]:
                dataset: the modified (or copied) dataset
                stats: dictionary with keys like {"aspect_updates": int}
        """

        #  Fix aspects and collect propagation seeds (honors `inplace`)
        ds, fix_stats, seeds_by_aspect = self.align_go_aspects(
            go_ontology=go_ontology,
            aspects=aspects,
            inplace=inplace,
            return_seeds=True,
        )


        aspects = tuple(aspects)
        records = ds.records

        # Batch propagation (only once per aspect)
        propagated_by_aspect: Dict[str, Dict[str, Set[str]]] = {}
        for aspect in aspects:
            batch = seeds_by_aspect.get(aspect, {})
            propagated_by_aspect[aspect] = (
                go_ontology.propagate_annotations(aspect, batch) if batch else {}
            )

        #  Write back propagated annotations
        for aspect in aspects:
            result = propagated_by_aspect.get(aspect, {})
            if not result:
                continue

            for uid, gos in result.items():
                rec = records[uid]

                # skip if identical
                current_terms = {a.term_id for a in rec.go_annotations if a.aspect == aspect}
                if current_terms == gos:
                    continue

                # preserve others and evidence codes
                others = [a for a in rec.go_annotations if a.aspect != aspect]
                evidence_by_term = {
                    a.term_id: a.evidence_code
                    for a in rec.go_annotations
                    if a.aspect == aspect
                }

                rec.go_annotations = others + [
                    GOAnnotation(term_id=tid, aspect=aspect, evidence_code=evidence_by_term.get(tid))
                    for tid in sorted(gos)
                ]

        # Always return both dataset and stats
        return ds, fix_stats
    
    def prune_go_terms_by_support(
        self,
        min_support: int,
        *,
        aspects: Iterable[OntologyAspect] = ("MFO", "BPO", "CCO"),
        inplace: bool = True,
    ) -> Tuple["ProteinDataset", Dict[str, int]]:
        """
        Remove GO annotations whose protein-level support < min_support.

        Assumes propagation already ran (so pruning reflects propagated space).

        Returns:
            stats: {"removed_terms": int, "kept_terms": int}
            (counts are unique GO IDs across aspects, not per-annotation rows)
        """
        aspects = tuple(aspects)
        support = self.compute_go_support(aspects=aspects)
        keep_by_aspect: Dict[str, Set[str]] = {
            a: {go for go, cnt in support[a].items() if cnt >= min_support}
            for a in aspects
        }

        # Track unique GO IDs removed/kept (not counts of rows)
        removed_terms: Set[str] = set()
        kept_terms: Set[str] = set()

        def process_record(rec: ProteinRecord) -> list[GOAnnotation]:
            others = [ann for ann in rec.go_annotations if ann.aspect not in aspects]
            by_aspect = {a: [] for a in aspects}
            for ann in rec.go_annotations:
                if ann.aspect in by_aspect:
                    by_aspect[ann.aspect].append(ann)

            rebuilt = []
            for a in aspects:
                if not by_aspect[a]:
                    continue
                kept = [ann for ann in by_aspect[a] if ann.term_id in keep_by_aspect[a]]
                removed_terms.update({ann.term_id for ann in by_aspect[a] if ann.term_id not in keep_by_aspect[a]})
                kept_terms.update({ann.term_id for ann in kept})
                rebuilt.extend(kept)

            return others + rebuilt

        if inplace:
            for rec in self.records.values():
                rec.go_annotations = process_record(rec)
            return self, {"removed_terms": len(removed_terms), "kept_terms": len(kept_terms)}
        else:
            new_ds = ProteinDataset()
            for uid, rec in self.records.items():
                new_rec = copy.deepcopy(rec)
                new_rec.go_annotations = process_record(new_rec)
                new_ds.records[uid] = new_rec
            # you can choose to return new_ds and stats; here we return stats only
            return new_ds, {"removed_terms": len(removed_terms), "kept_terms": len(kept_terms)}

    def filter_go_terms(self, exclude_go_terms: List[str], exclude_generic: bool = False, inplace: bool = True) -> "ProteinDataset":
        """
        Filter the dataset by GO terms to exclude.
        Args:
            exclude_go_terms (List[str]): List of GO terms to exclude.
            exclude_generic (bool): Whether to exclude generic GO terms (e.g., "GO:0008150").
            inplace (bool): Whether to filter the dataset in place.
        Returns:
            ProteinDataset: Filtered dataset.
        """        
        excluded_set = set(exclude_go_terms) 
        if exclude_generic:
            generic_terms = {"GO:0008150", "GO:0003674", "GO:0005575"}  # BPO, MFO, CCO root terms
            excluded_set.update(generic_terms)
        def process(records: Dict[str, ProteinRecord]) -> Dict[str, ProteinRecord]:
            out = {}
            for uid, record in records.items():
                kept = [a for a in record.go_annotations or [] if a.term_id not in excluded_set]

                if not kept:
                    continue  # drop this protein
                if inplace:
                    record.go_annotations = kept
                    out[uid] = record
                else:
                    r = copy.deepcopy(record)
                    r.go_annotations = kept
                    out[uid] = r
            return out

        if inplace:
            self.records = process(self.records)
            return self
        else:
            return ProteinDataset(process(self.records))

    def filter_go_terms_to_allowed(
        self,
        allowed_go_terms: Iterable[str],
        inplace: bool = True,
    ) -> Tuple["ProteinDataset", Dict[str, int]]:
        """
        Keep only GO annotations whose term IDs are present in an allowlist.

        This is useful after loading a GO OBO file: label maps must only contain
        terms that exist in the same ontology-derived embedding archive.
        """
        allowed_set = set(allowed_go_terms)
        removed_terms: Set[str] = set()
        kept_terms: Set[str] = set()
        removed_annotations = 0
        dropped_records = 0

        def process(records: Dict[str, ProteinRecord]) -> Dict[str, ProteinRecord]:
            nonlocal removed_annotations, dropped_records
            out: Dict[str, ProteinRecord] = {}
            for uid, record in records.items():
                annotations = record.go_annotations or []
                kept = [ann for ann in annotations if ann.term_id in allowed_set]
                removed = [ann for ann in annotations if ann.term_id not in allowed_set]

                if removed:
                    removed_annotations += len(removed)
                    removed_terms.update(ann.term_id for ann in removed)
                kept_terms.update(ann.term_id for ann in kept)

                if not kept:
                    dropped_records += 1
                    continue

                if inplace:
                    record.go_annotations = kept
                    out[uid] = record
                else:
                    copied = copy.deepcopy(record)
                    copied.go_annotations = kept
                    out[uid] = copied
            return out

        if inplace:
            self.records = process(self.records)
            ds = self
        else:
            ds = ProteinDataset(process(self.records))

        return ds, {
            "removed_terms": len(removed_terms),
            "kept_terms": len(kept_terms),
            "removed_annotations": removed_annotations,
            "dropped_records": dropped_records,
        }


    def from_records(records: List[ProteinRecord]) -> "ProteinDataset":
        """
        Create a ProteinDataset from a list of ProteinRecords.
        Args:
            records (List[ProteinRecord]): List of ProteinRecords.
        Returns:
            ProteinDataset: Created ProteinDataset.
        """
        dataset = ProteinDataset()
        for record in records:
            dataset.add_record(record)
        return dataset

    def _as_rows(self) -> Iterator[Dict[str, Any]]:
        """Yield one flat dict per protein record (for CSV/Parquet export)."""
        for rec in self.records.values():
            # Collect annotations once to keep arrays aligned
            anns = [a for a in rec.go_annotations if a.term_id]

            go_ids      = ";".join(a.term_id for a in anns)
            go_aspects  = ";".join((a.aspect or "") for a in anns)
            go_codes = ";".join("|".join(_evidence_codes_to_list(a.evidence_code)) for a in anns)
            # structures: note .values() to iterate over StructureInfo, not keys
            structs = ";".join(
                f"{s.source}:{s.structure_id}"
                for s in rec.structures.values()
                if s.source and s.structure_id
            )

            yield {
                "uid":        rec.uid,
                "sequence":   rec.sequence,
                "taxon_id":   rec.taxon_id,
                "go_terms":   go_ids,
                "go_aspects": go_aspects,   # NEW: keep aspect information
                "go_codes":   go_codes,
                "structures": structs,
                # optional: if you already store split in metadata
                "split":     rec.metadata.get("split"),
            }

    

    @staticmethod
    def _resolve_load_path(input_path: Path, format: DatasetLoadFormat) -> Path:
        """
        Resolve dataset path when a directory is provided.
        """
        if not input_path.is_dir():
            return input_path

        if format == "lmdb":
            # If this directory already looks like an LMDB env, use it directly.
            if (input_path / "data.mdb").exists():
                return input_path
            return input_path / "dataset.lmdb"

        if format == "hdf5":
            h5_candidate = input_path / "dataset.h5"
            if h5_candidate.exists():
                return h5_candidate
            return input_path / "dataset.hdf5"

        return input_path / f"dataset.{format}"

    @staticmethod
    def infer_load_format(input_path: Union[str, Path]) -> DatasetLoadFormat:
        """Infer dataset storage format from a file path or benchmark dataset directory."""
        input_path = Path(input_path)

        if input_path.is_dir():
            candidates: List[Tuple[Path, DatasetLoadFormat]] = [
                (input_path / "dataset.json", "json"),
                (input_path / "dataset.h5", "hdf5"),
                (input_path / "dataset.hdf5", "hdf5"),
                (input_path / "dataset.lmdb", "lmdb"),
                (input_path / "dataset.parquet", "parquet"),
            ]
            for candidate, load_format in candidates:
                if candidate.exists():
                    return load_format
            if (input_path / "data.mdb").exists():
                return "lmdb"
            raise ValueError(
                f"Unsupported dataset format in directory: {input_path}. "
                "Expected dataset.json, dataset.parquet, dataset.h5, dataset.hdf5, or dataset.lmdb."
            )

        suffix = input_path.suffix.lower()
        suffix_to_format: Dict[str, DatasetLoadFormat] = {
            ".json": "json",
            ".parquet": "parquet",
            ".pq": "parquet",
            ".h5": "hdf5",
            ".hdf5": "hdf5",
            ".lmdb": "lmdb",
        }
        try:
            return suffix_to_format[suffix]
        except KeyError as exc:
            raise ValueError(
                f"Unsupported dataset format: {suffix or '<none>'}. "
                "Use .json, .parquet, .h5, .hdf5, or .lmdb."
            ) from exc

    @classmethod
    def load_from_path(
        cls,
        input_path: Union[str, Path],
        *,
        format: Optional[DatasetLoadFormat] = None,
    ) -> "ProteinDataset":
        """Load a dataset from a supported file path or dataset directory."""
        input_path = Path(input_path)
        load_format = format or cls.infer_load_format(input_path)
        resolved_path = cls._resolve_load_path(input_path, load_format)

        if load_format == "parquet":
            return cls.load_parquet(resolved_path)

        dataset = cls()
        dataset.load(input_path=resolved_path, format=load_format)
        return dataset

    @staticmethod
    def _serialize_record_to_json(record: ProteinRecord) -> str:
        return json.dumps(dataclass_to_dict(record), separators=(",", ":"))

    def _save_json(self, output_path: Path) -> None:
        with open(output_path, "w") as f:
            json.dump(
                {uid: dataclass_to_dict(record) for uid, record in self.records.items()},
                f,
                indent=2,
            )

    def _load_json(self, input_path: Path) -> None:
        with open(input_path, "r") as f:
            data = json.load(f)
            for uid, record_dict in data.items():
                self.records[uid] = dict_to_protein_record(record_dict)

    def _save_hdf5(self, output_path: Path) -> None:
        if h5py is None:
            raise ImportError("h5py is required for HDF5 dataset export. pip install h5py")

        if not output_path.suffix:
            output_path = output_path.with_suffix(".h5")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        uids = list(self.records.keys())
        payloads = [
            self._serialize_record_to_json(self.records[uid])
            for uid in uids
        ]
        vlen_utf8 = h5py.string_dtype(encoding="utf-8")

        with h5py.File(output_path, "w") as f:
            f.attrs["schema"] = "profuse_protein_dataset_v1"
            f.attrs["num_records"] = len(uids)
            f.attrs["dataset_metadata_json"] = json.dumps(
                _json_safe_metadata(self.metadata),
                separators=(",", ":"),
            )
            f.create_dataset("uids", data=np.asarray(uids, dtype=object), dtype=vlen_utf8)
            f.create_dataset("records_json", data=np.asarray(payloads, dtype=object), dtype=vlen_utf8)

    def _load_hdf5(self, input_path: Path) -> None:
        if h5py is None:
            raise ImportError("h5py is required for HDF5 dataset import. pip install h5py")

        with h5py.File(input_path, "r") as f:
            if "uids" not in f or "records_json" not in f:
                raise ValueError(f"Invalid HDF5 layout in {input_path}. Missing 'uids' or 'records_json'.")

            uid_values = f["uids"][:]
            record_values = f["records_json"][:]
            if len(uid_values) != len(record_values):
                raise ValueError(
                    f"Invalid HDF5 layout in {input_path}. uids and records_json have different lengths."
                )

            for uid_raw, record_raw in zip(uid_values, record_values):
                uid = uid_raw.decode("utf-8") if isinstance(uid_raw, (bytes, np.bytes_)) else str(uid_raw)
                payload = (
                    record_raw.decode("utf-8")
                    if isinstance(record_raw, (bytes, np.bytes_))
                    else str(record_raw)
                )
                self.records[uid] = dict_to_protein_record(json.loads(payload))

            meta_raw = f.attrs.get("dataset_metadata_json")
            if meta_raw is not None:
                try:
                    if isinstance(meta_raw, (bytes, np.bytes_)):
                        meta_raw = meta_raw.decode("utf-8")
                    self.metadata = json.loads(str(meta_raw))
                except Exception:
                    logger.warning("Could not parse dataset_metadata_json from %s", input_path)

    @staticmethod
    def _estimate_lmdb_map_size(serialized_records: List[Tuple[str, bytes]], metadata_json: bytes) -> int:
        payload_bytes = 0
        for uid, payload in serialized_records:
            payload_bytes += len(uid.encode("utf-8")) + len(payload) + 64
        payload_bytes += len(metadata_json) + 4096
        # Keep a healthy margin for B+ tree overhead and future updates.
        return max(128 * 1024 * 1024, int(payload_bytes * 2.0))

    def _save_lmdb(self, output_path: Path) -> None:
        if lmdb is None:
            raise ImportError("lmdb is required for LMDB dataset export. pip install lmdb")

        if not output_path.suffix:
            output_path = output_path.with_suffix(".lmdb")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        uids = list(self.records.keys())
        serialized_records = [
            (uid, self._serialize_record_to_json(self.records[uid]).encode("utf-8"))
            for uid in uids
        ]

        metadata_json = json.dumps(
            _json_safe_metadata(self.metadata),
            separators=(",", ":"),
        ).encode("utf-8")
        meta_json = json.dumps(
            {"schema": "profuse_protein_dataset_v1", "num_records": len(serialized_records)},
            separators=(",", ":"),
        ).encode("utf-8")
        ids_json = json.dumps(uids, separators=(",", ":")).encode("utf-8")

        map_size = self._estimate_lmdb_map_size(serialized_records, metadata_json)
        attempts = 0

        while True:
            env = lmdb.open(
                str(output_path),
                map_size=map_size,
                subdir=True,
                create=True,
                lock=True,
                sync=True,
                metasync=True,
                readahead=False,
                meminit=False,
                max_dbs=1,
            )
            try:
                with env.begin(write=True) as txn:
                    txn.put(b"__meta__", meta_json)
                    txn.put(b"__dataset_metadata__", metadata_json)
                    txn.put(b"__ids__", ids_json)
                    for uid, payload in serialized_records:
                        txn.put(uid.encode("utf-8"), payload)
                env.sync()
                env.close()
                break
            except lmdb.MapFullError:
                env.close()
                attempts += 1
                if attempts > 5:
                    raise
                map_size *= 2
                logger.warning("LMDB map_size too small, retrying with map_size=%d bytes", map_size)
            except Exception:
                env.close()
                raise

    def _load_lmdb(self, input_path: Path) -> None:
        if lmdb is None:
            raise ImportError("lmdb is required for LMDB dataset import. pip install lmdb")

        env = lmdb.open(
            str(input_path),
            readonly=True,
            lock=False,
            readahead=True,
            meminit=False,
            max_readers=256,
        )
        try:
            with env.begin(write=False) as txn:
                ids_raw = txn.get(b"__ids__")
                if ids_raw is not None:
                    ids = json.loads(ids_raw.decode("utf-8"))
                else:
                    ids = []
                    cursor = txn.cursor()
                    for key, _ in cursor:
                        if key.startswith(b"__"):
                            continue
                        ids.append(key.decode("utf-8"))
                    ids.sort()

                meta_raw = txn.get(b"__dataset_metadata__")
                if meta_raw is not None:
                    try:
                        self.metadata = json.loads(meta_raw.decode("utf-8"))
                    except Exception:
                        logger.warning("Could not parse __dataset_metadata__ from %s", input_path)

                for uid in ids:
                    payload = txn.get(uid.encode("utf-8"))
                    if payload is None:
                        logger.warning("Missing LMDB payload for uid=%s in %s", uid, input_path)
                        continue
                    self.records[uid] = dict_to_protein_record(json.loads(payload.decode("utf-8")))
        finally:
            env.close()

    @staticmethod
    def _infer_save_format_from_suffix(output_path: Path, fmt: DatasetSaveFormat) -> DatasetSaveFormat:
        """
        Infer save format from file extension when one is present.

        This keeps explicit `fmt` support while making calls like
        `dataset.save(path / "dataset.json")` behave as expected.
        """
        suffix = output_path.suffix.lower()
        suffix_to_fmt: Dict[str, DatasetSaveFormat] = {
            ".json": "json",
            ".csv": "csv",
            ".parquet": "parquet",
            ".h5": "hdf5",
            ".hdf5": "hdf5",
            ".lmdb": "lmdb",
        }
        inferred = suffix_to_fmt.get(suffix)
        return inferred if inferred is not None else fmt

    def save(self, output_path: Path, *, fmt: DatasetSaveFormat = "hdf5") -> None:
        """
        Save the dataset in one of the supported formats.

        Notes
        -----
        If `fmt` is left at the default (`"hdf5"`), we infer format from
        `output_path` suffix when possible:
        - `.json` -> `json`
        - `.csv` -> `csv`
        - `.parquet` / `.pq` -> `parquet`
        - `.lmdb` -> `lmdb`
        Otherwise we keep `hdf5`.

        `csv` and `parquet` store the flat table from `_as_rows`: each record's split
        name is kept, but the rest of record.metadata is not, in particular the
        per-record split metadata read from `<split>.txt` (record.metadata["splits"],
        e.g. temporal NK/LK flags and aspects). Storing it would need an extra JSON
        column. Use `hdf5`, `lmdb` or `json` to keep it.
        """
        output_path = Path(output_path)
        fmt = self._infer_save_format_from_suffix(output_path, fmt)
        logger.info("Saving dataset to %s with format %s", output_path, fmt)

        if fmt == "csv":
            df = pd.DataFrame(list(self._as_rows()))
            df.to_csv(output_path, index=False)
            return

        if fmt == "parquet":
            df = pd.DataFrame(list(self._as_rows()))
            df.to_parquet(output_path, index=False)
            return

        if fmt == "json":
            try:
                self._save_json(output_path)
                logger.info("Successfully saved dataset to %s", output_path)
            except Exception as e:
                logger.error("Error saving dataset: %s", e)
                raise Exception(f"Error saving dataset: {e}")
            return

        if fmt == "hdf5":
            self._save_hdf5(output_path)
            logger.info("Successfully saved dataset to %s", output_path)
            return

        if fmt == "lmdb":
            self._save_lmdb(output_path)
            logger.info("Successfully saved dataset to %s", output_path)
            return

        raise ValueError(f"Unsupported format: {fmt}")

    def load(self, input_path: Union[str, Path], format: DatasetLoadFormat = "hdf5") -> None:
        """
        Load the dataset from JSON/Parquet/HDF5/LMDB storage.
        Args:
            input_path (Path): Path to the input file or directory.
            format (DatasetLoadFormat): Format of the input data.
        """
        input_path = self._resolve_load_path(Path(input_path), format)
        logger.info("Loading dataset from %s with format %s", input_path, format)

        if format == "parquet":
            loaded = self.load_parquet(input_path)
            self.records = loaded.records
            self.metadata = loaded.metadata
            return

        if format == "json":
            self._load_json(input_path)
            return

        if format == "hdf5":
            self._load_hdf5(input_path)
            return

        if format == "lmdb":
            self._load_lmdb(input_path)
            return

        raise ValueError(f"Unsupported format: {format}")


    def save_protein_ids(self, output_path: Path) -> None:
        """
        Save all protein IDs in the dataset.

        Behaviour
        ---------
        IDs are record.uid values, each written once (for a protein with one record per
        split in a merged dataset, the first record is used).

        • If no record has metadata["splits"], saves a plain TXT (one UID per line).
        • Otherwise saves a CSV:
            - One row per UID.
            - Each split_type (temporal, sequence_similarity, etc.) is flattened:
                * <split_type> (bool): record participates in that split.
                * <split_type>_<field> for each scalar metadata field.
                * For list/set fields, creates boolean one-hot columns like
                  <split_type>_<field>_<value>.
        """

        # detect if any record contains split metadata
        has_split_metadata = any(
            getattr(rec, "metadata", {}).get("splits")
            for rec in self.records.values()
        )

        # fallback: plain text file
        if not has_split_metadata:
            if not output_path.suffix:
                output_path = output_path.with_suffix(".txt")
            with open(output_path, "w") as f:
                for uid in self.get_protein_ids():
                    f.write(uid + "\n")
            return

        def _normalize_split_type(split_type: Any) -> str:
            if split_type is None:
                return "temporal"
            s = str(split_type).strip()
            return s if s else "temporal"

        # collect all split types and potential fields / categorical values
        all_split_types: set[str] = set()
        field_values: dict[tuple[str, str], set[str]] = {}  # (split_type, field) -> set of possible categorical values
        scalar_fields: dict[str, set[str]] = {}  # split_type -> set of scalar field names

        for rec in self.records.values():
            splits = getattr(rec, "metadata", {}).get("splits", {}) or {}
            for split_type, split_info in splits.items():
                split_type_norm = _normalize_split_type(split_type)
                all_split_types.add(split_type_norm)
                if not isinstance(split_info, dict):
                    continue
                for field, value in split_info.items():
                    if isinstance(value, (list, set, tuple)):
                        field_values.setdefault((split_type_norm, field), set()).update(str(v) for v in value)
                    else:
                        scalar_fields.setdefault(split_type_norm, set()).add(field)

        # construct rows
        rows = []
        for rec in self._unique_uid_records():
            row: dict[str, object] = {"uid": rec.uid}
            splits_raw = getattr(rec, "metadata", {}).get("splits", {}) or {}
            splits: dict[str, Any] = {
                _normalize_split_type(split_type): split_info
                for split_type, split_info in splits_raw.items()
            }

            for split_type in sorted(all_split_types):
                info = splits.get(split_type, {}) or {}
                row[split_type] = split_type in splits

                # scalar fields
                for field in sorted(scalar_fields.get(split_type, [])):
                    col = f"{split_type}_{field}"
                    row[col] = info.get(field)

                # one-hot list/set fields
                for (st, field), possible_vals in field_values.items():
                    if st != split_type:
                        continue
                    values = {str(v) for v in info.get(field, [])}
                    for v in possible_vals:
                        col = f"{split_type}_{field}_{v}"
                        row[col] = v in values

            rows.append(row)

        df = pd.DataFrame(rows)

        if not output_path.suffix:
            output_path = output_path.with_suffix(".csv")
        df.to_csv(output_path, index=False)


    def save_sequences_as_fasta(self, output_path: Path) -> None:
        """
        Save all protein sequences in the dataset as a FASTA file.

        Headers are record.uid values, each written once (for a protein with one record
        per split in a merged dataset, the first record's sequence is used).

        Args:
            output_path (Path): Path to the output FASTA file.
        """
        records = []
        for record in self._unique_uid_records():
            if record.sequence:
                seq_record = SeqRecord(Seq(record.sequence), id=record.uid, description="")
                records.append(seq_record)
        SeqIO.write(records, output_path, "fasta")

    @staticmethod
    def _parse_bool(value: Any) -> bool:
        """Robust boolean parser for CSV values."""
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, np.integer)):
            return bool(value)
        if isinstance(value, str):
            v = value.strip().lower()
            if v in {"1", "true", "t", "yes", "y"}:
                return True
            if v in {"0", "false", "f", "no", "n"}:
                return False
        return False

    # ---- low-level loaders for individual files ----------------------

    @staticmethod
    def load_sequences(
        fasta_path: Union[str, Path],
    ) -> Dict[str, str]:
        """
        Load sequences from `.fasta`.

        Returns:
            Dict[uid, sequence]
        """
        fasta_path = Path(fasta_path)
        if not fasta_path.exists():
            logger.warning(f"FASTA file not found': {fasta_path}")
            return {}

        sequences: Dict[str, str] = {}
        for rec in SeqIO.parse(str(fasta_path), "fasta"):
            # keep only first token as ID (handles "A0A8M3B8C3 some desc")
            uid = rec.id.split()[0]
            sequences[uid] = str(rec.seq)
        logger.info(f"Loaded {len(sequences)} sequences from {fasta_path}")
        return sequences

    def save_annotations(
        self,
        output_path: Union[str, Path],
        layout: AnnotationLayout = "long",
    ) -> None:
        """
        Save GO annotations to a TSV file.

        EntryID is record.uid. Each (EntryID, term, aspect) row is written once, so a
        protein with one record per split in a merged dataset gets the union of their
        annotations.

        Args:
            output_path (Union[str, Path]): Path to the output TSV file.
            layout (AnnotationLayout): Layout of the annotation file ("long" or "flat").
        """
        output_path = Path(output_path)
        if layout == "long":
            rows = []
            written: Set[Tuple[str, str, str]] = set()
            for record in self.records.values():
                for ann in record.go_annotations:
                    row_key = (record.uid, ann.term_id, ann.aspect or "")
                    if row_key in written:
                        continue
                    written.add(row_key)
                    rows.append({
                        "EntryID": record.uid,
                        "term": ann.term_id,
                        "aspect": ann.aspect or "",
                    })
            df = pd.DataFrame(rows)
            df.to_csv(output_path, sep="\t", index=False)
            n_proteins = len({uid for uid, _, _ in written})
            logger.info(f"Saved annotations for {n_proteins} proteins to {output_path}")
        elif layout == "flat":
            raise NotImplementedError("Flat annotation layout is not implemented yet.")
        else:
            raise ValueError(f"Unknown annotation layout: {layout}")

    @staticmethod
    def load_annotations(
        ann_path: Union[str, Path],
        layout: AnnotationLayout = "long",
    ) -> Dict[str, List[GOAnnotation]]:
        """
        Load GO annotations from `tsv`.

        Expected columns (TSV):
            EntryID   term   aspect

        Returns:
            Dict[uid, List[GOAnnotation]]
        """
        ann_path = Path(ann_path)
        if not ann_path.exists():
            logger.warning(f"Annotation file not found: {ann_path}")
            return {}
        if layout == "long":
            try:
                df = pd.read_csv(ann_path, sep="\t", dtype=str)
            except pd.errors.EmptyDataError:
                logger.info("Annotation file is empty, treating as no annotations: %s", ann_path)
                return {}
            # be a bit forgiving with column names
            col_map = {c.lower(): c for c in df.columns}
            entry_col = col_map.get("entryid", None)
            term_col = col_map.get("term", None)
            aspect_col = col_map.get("aspect", None)

            if entry_col is None or term_col is None:
                raise ValueError(
                    f"Expected columns 'EntryID' and 'term' in {ann_path},"
                    f" got {list(df.columns)}"
                )

            annotations: Dict[str, List[GOAnnotation]] = defaultdict(list)
            for _, row in df.iterrows():
                uid = row[entry_col]
                term = row[term_col]
                aspect = None
                if aspect_col is not None:
                    asp = str(row[aspect_col]) if not pd.isna(row[aspect_col]) else None
                    if asp:
                        # make sure the aspect is in canonical form if possible
                        asp = asp.upper()
                        if asp in {"MFO", "BPO", "CCO"}:
                            aspect = asp  # type: ignore[assignment]
                annotations[uid].append(
                    GOAnnotation(term_id=term, aspect=aspect, evidence_code=None)
                )

            logger.info(
                f"Loaded annotations for {len(annotations)} proteins from {ann_path}"
            )
            return annotations
        elif layout == "flat":
            raise NotImplementedError("Flat annotation layout is not implemented yet.")
        else:
            raise ValueError(f"Unknown annotation layout: {layout}")

    @staticmethod
    def _load_split_metadata(
        meta_path: Union[str, Path],
        split_type: Optional[str] = "temporal",
    ) -> Tuple[Dict[str, Dict[str, Any]], Optional[str]]:
        """
        Load split metadata from `<split>.txt`.

        Supported formats:
            1. CSV with a header like

               uid,temporal,temporal_interval,temporal_is_lk,...
               temporal_nk_aspects_MFO, ...

            2. Plain text with one UID per line and no header.

                Returns:
                        Tuple of:
                        - Dict[uid, split_info_dict] where split_info_dict is suitable to
                            stash into record.metadata["splits"][effective_split_type]
                        - The effective split type that was used (may be auto-detected)
        """
        meta_path = Path(meta_path)
        if not meta_path.exists():
            logger.warning(f"Split metadata file not found': {meta_path}")
            return {}, split_type

        try:
            df = pd.read_csv(meta_path, dtype=object)
        except pd.errors.EmptyDataError:
            logger.info("Split metadata file is empty, treating as no split metadata: %s", meta_path)
            return {}, split_type
        if "uid" not in df.columns:
            plain_df = pd.read_csv(meta_path, dtype=object, header=None)
            if plain_df.shape[1] == 1:
                metadata_by_uid: Dict[str, Dict[str, Any]] = {}
                for raw_uid in plain_df.iloc[:, 0]:
                    if pd.isna(raw_uid):
                        continue
                    uid = str(raw_uid).strip()
                    if not uid:
                        continue
                    metadata_by_uid[uid] = {}
                logger.info(
                    "Loaded split membership for %d proteins from headerless split file %s",
                    len(metadata_by_uid),
                    meta_path,
                )
                return metadata_by_uid, split_type
            raise ValueError(f"No 'uid' column in split file: {meta_path}")

        # Resolve split type from columns when needed.
        # This is required for split-style datasets written by non-temporal split types
        # (e.g. three_way_temporal), where metadata columns are prefixed with that type.
        def _match_score_for_type(candidate: str) -> Optional[Tuple[int, int]]:
            has_exact = candidate in df.columns
            has_prefixed = any(c.startswith(f"{candidate}_") for c in df.columns)
            if not (has_exact or has_prefixed):
                return None
            # Prefer exact matches and then longer/more-specific prefixes.
            return (1 if has_exact else 0, len(candidate))

        effective_split_type: Optional[str] = split_type
        if effective_split_type and _match_score_for_type(effective_split_type) is None:
            logger.warning(
                "Requested split_type='%s' not found in %s; trying auto-detection.",
                effective_split_type,
                meta_path,
            )
            effective_split_type = None

        if effective_split_type is None:
            # Prefer explicit temporal-family split names first.
            candidates = (
                "three_way_temporal",
                "temporal_similarity_stratified",
                "temporal",
                "similarity_stratified",
                "sequence_similarity",
                "structural_similarity",
                "random",
                "species",
            )
            best_candidate: Optional[str] = None
            best_score: Optional[Tuple[int, int]] = None
            for candidate in candidates:
                score = _match_score_for_type(candidate)
                if score is None:
                    continue
                if best_score is None or score > best_score:
                    best_candidate = candidate
                    best_score = score

            effective_split_type = best_candidate

            if effective_split_type is None:
                logger.warning(
                    "Could not infer split_type from %s columns; split metadata will be empty.",
                    meta_path,
                )
                return {}, None

        # columns belonging to this split_type
        prefix = f"{effective_split_type}_"
        cols_for_type = [c for c in df.columns if c.startswith(prefix)]
        # one-hot fields for nk_aspects / lk_aspects
        nk_prefix = f"{effective_split_type}_nk_aspects_"
        lk_prefix = f"{effective_split_type}_lk_aspects_"

        metadata_by_uid: Dict[str, Dict[str, Any]] = {}

        for _, row in df.iterrows():
            uid = str(row["uid"])
            info: Dict[str, Any] = {}

            # basic scalar / boolean fields
            for col in cols_for_type:
                if col.startswith(nk_prefix) or col.startswith(lk_prefix):
                    continue  # handled below
                short = col[len(prefix) :]  # e.g. "interval", "is_lk", "split"
                val = row[col]
                if short == effective_split_type:  # e.g. "temporal" main bool column
                    info["active"] = ProteinDataset._parse_bool(val)
                elif short.startswith("is_"):
                    info[short] = ProteinDataset._parse_bool(val)
                else:
                    info[short] = None if pd.isna(val) else val

            # nk_aspects / lk_aspects lists (MFO/BPO/CCO)
            nk_aspects: List[str] = []
            lk_aspects: List[str] = []
            for col in df.columns:
                if col.startswith(nk_prefix):
                    asp = col[len(nk_prefix) :]
                    if ProteinDataset._parse_bool(row[col]):
                        nk_aspects.append(asp)
                elif col.startswith(lk_prefix):
                    asp = col[len(lk_prefix) :]
                    if ProteinDataset._parse_bool(row[col]):
                        lk_aspects.append(asp)
            if nk_aspects:
                info["nk_aspects"] = nk_aspects
            if lk_aspects:
                info["lk_aspects"] = lk_aspects

            metadata_by_uid[uid] = info

        logger.info(
            f"Loaded split metadata for {len(metadata_by_uid)} proteins from {meta_path}"
        )
        return metadata_by_uid, effective_split_type


    @classmethod
    def load_proteins(
        cls,
        root: Union[str, Path],
        split: Literal["train", "val", "test"],
        *,
        split_type: Optional[str] = "temporal",
        log_stats: bool = True,
    ) -> "ProteinDataset":
        """
        Build a ProteinDataset for a given split (train/val/test) from three files:
            <split>_sequences.fasta
            <split>_annotations.tsv
            <split>.txt

        The split metadata is stored under record.metadata["splits"][split_type],
        and record.metadata["split"] is set to the split name for convenience.

        Returns:
            ProteinDataset
        """
        root = Path(root)
        seqs = cls.load_sequences(root / f"{split}_sequences.fasta")
        anns = cls.load_annotations(root / f"{split}_annotations.tsv")
        split_meta, effective_split_type = cls._load_split_metadata(
            root / f"{split}.txt",
            split_type=split_type,
        )
        split_namespace = effective_split_type or split_type or "temporal"

        all_ids: Set[str] = set(seqs.keys()) | set(anns.keys()) | set(split_meta.keys())
        dataset = cls()

        for uid in sorted(all_ids):
            record = ProteinRecord(uid=uid)
            if uid in seqs:
                record.sequence = seqs[uid]
            if uid in anns:
                record.go_annotations = anns[uid]

            # metadata
            meta: Dict[str, Any] = {}
            meta["split"] = split
            if uid in split_meta:
                meta["splits"] = {split_namespace: split_meta[uid]}
            record.metadata = meta

            dataset.records[uid] = record

        logger.info(
            f"Constructed ProteinDataset for split '{split}' with {len(dataset.records)} proteins"
        )
        if log_stats:
            dataset._log_statistics()
        return dataset

    def to_dataframe(self) -> pd.DataFrame:
        """
        Convert dataset to a flat pandas DataFrame (same schema as CSV export).

        Columns:
            uid, sequence, taxon_id, go_terms, go_codes, structures
        """
        return pd.DataFrame(list(self._as_rows()))

    def save_parquet(self, output_path: Path) -> None:
        """
        Save the flat table representation to a Parquet file.

        NOTE: This stores only the flattened representation used in `_as_rows`,
        i.e. GO aspects are not preserved (same limitation as CSV export).
        Of record.metadata only the split name is stored. The per-record split
        metadata read from `<split>.txt` (record.metadata["splits"], e.g. temporal NK/LK
        flags and aspects) is NOT stored: the table has flat columns only, so keeping it
        would need an extra JSON column. Use HDF5, LMDB or JSON to keep it.
        """
        output_path = Path(output_path)
        if not output_path.suffix:
            output_path = output_path.with_suffix(".parquet")

        df = self.to_dataframe()
        df.to_parquet(output_path, index=False)
        logger.info(f"Saved dataset table to Parquet: {output_path}")

    @classmethod
    def load_parquet(cls, input_path: Path) -> "ProteinDataset":
        """
        Reconstruct a ProteinDataset from a Parquet file produced by `save_parquet`.

        Expected columns:
            uid, sequence, taxon_id, go_terms, go_aspects, go_codes, structures?, split?

        Behaviour:
            - Rebuilds GOAnnotation(term_id, aspect, evidence_code) lists.
            - If 'go_aspects' is missing (older files), aspects are set to None.
            - Structures are not reconstructed beyond 'source:structure_id' strings
              (same limitation as CSV/flat export).
            - Restores record.metadata["split"] from the 'split' column. The rest of
              record.metadata, in particular the per-record split metadata from
              `<split>.txt` (record.metadata["splits"], e.g. temporal NK/LK flags), is not
              in the file (see save_parquet), so it is empty after loading.
            - A uid on several rows (a protein listed in several splits of a merged
              dataset) keeps one record per row: as in __add__, later rows are stored
              under the dict keys <uid>_1, <uid>_2, ... while record.uid stays <uid>.
        """
        input_path = Path(input_path)
        df = pd.read_parquet(input_path)
        dataset = cls()
        repeated_rows = 0

        for _, row in df.iterrows():
            uid = str(row["uid"])

            split = row.get("split", None)
            metadata: Dict[str, Any] = {}
            if split is not None and not pd.isna(split):
                metadata["split"] = str(split)

            # sequence
            sequence = row.get("sequence", None)
            if isinstance(sequence, float) and pd.isna(sequence):
                sequence = None

            # taxon_id
            taxon_id = row.get("taxon_id", None)
            if isinstance(taxon_id, float) and pd.isna(taxon_id):
                taxon_id = None

            # GO terms, aspects, evidence codes (semicolon-separated)
            go_terms_raw   = row.get("go_terms", "")
            go_aspects_raw = row.get("go_aspects", None)  # may not exist in older files
            go_codes_raw   = row.get("go_codes", "")

            terms = (
                [t for t in str(go_terms_raw).split(";") if t]
                if pd.notna(go_terms_raw)
                else []
            )

            aspects = []
            if "go_aspects" in df.columns and pd.notna(go_aspects_raw):
                aspects = [a for a in str(go_aspects_raw).split(";")]
            else:
                # Backward compatibility: no aspect info stored
                aspects = ["" for _ in terms]

            codes = (
                [c for c in str(go_codes_raw).split(";")]
                if pd.notna(go_codes_raw)
                else []
            )

            # Rebuild GOAnnotation list with aligned term / aspect / code
            go_annotations: List[GOAnnotation] = []
            n = len(terms)
            for i in range(n):
                term = terms[i]
                aspect_str = aspects[i] if i < len(aspects) else ""
                code_str   = codes[i] if i < len(codes) else ""

                aspect = aspect_str or None
                evidence = code_str or None

                go_annotations.append(
                    GOAnnotation(term_id=term, aspect=aspect, evidence_code=evidence)
                )

            rec = ProteinRecord(
                uid=uid,
                sequence=sequence,
                labels=None,
                go_annotations=go_annotations,
                structures=_deserialize_structures(row.get("structures", "")),
                preferred_structure_id=None,
                taxon_id=taxon_id,
                taxon_name=None,
                metadata=metadata,
            )
            key = uid
            suffix = 0
            while key in dataset.records:
                suffix += 1
                key = f"{uid}_{suffix}"
            if suffix:
                repeated_rows += 1
            dataset.records[key] = rec

        if repeated_rows:
            logger.info(
                "Parquet %s: %d rows repeat an earlier uid; stored them under suffixed "
                "dict keys",
                input_path,
                repeated_rows,
            )
        logger.info(
            f"Loaded ProteinDataset from Parquet {input_path} with {len(dataset.records)} records"
        )
        return dataset


    def has_labels(self) -> bool:
        """
        Check if the dataset has labels.

        Returns:
            bool: True if the dataset has labels, False otherwise.
        """
        for record in self.records.values():
            if record.labels is not None:
                return True
        return False
    
    def transform_labels(self, go_terms_to_ids: Dict[str, int], multi_hot: bool = False) -> None:
        """
        Transform GO term annotations to either a list of label IDs or a one-hot encoded vector.

        Args:
            go_terms_to_ids (Dict[str, int]): Dictionary mapping GO term IDs to integer indices.
            multi_hot (bool): If True, produce multi-hot encoded vectors; otherwise, store label ID lists.
        """
        num_classes = len(go_terms_to_ids)

        for record in self.records.values():
            label_ids = [go_terms_to_ids[a.term_id] for a in record.go_annotations if a.term_id in go_terms_to_ids]

            if multi_hot:
                multi_hot_vec = [0] * num_classes
                for idx in label_ids:
                    multi_hot_vec[idx] = 1
                record.labels = multi_hot_vec
            else:
                record.labels = label_ids
    
    
    def download_structures(
        self,
        output_path: Optional[Path] = None,
        format: Literal["pdb", "mmcif", "cif", "bcif"] = "pdb",
        overwrite: bool = False,
        max_workers: int = 8,
        chunksize: int = 16,
        structure_source: Optional[Literal["pdb", "afdb"]] = None,
        afdb_version: int = 4,
    ) -> Path:
        """
        Download structures for the dataset.

        Args:
            output_path: Output directory for structure files.
            format: File format for downloads ('pdb', 'mmcif', 'cif', 'bcif').
            overwrite: Re-download files that already exist on disk.
            max_workers: Parallel workers for both PDB and AFDB downloads.
            chunksize: Chunk size for PDB batch downloads.
            structure_source: When 'afdb', treat every record key as a UniProt
                accession and download the corresponding AlphaFold model, even
                when records carry no pre-populated structure entries (e.g.
                sequence-only benchmarks such as profuse-cafa5).  When 'pdb',
                only PDB entries already recorded in each record's structures
                field are downloaded.  When None (default), download whatever
                sources are present in the records.
            afdb_version: AlphaFold DB model version (default: 4).
        """
        import concurrent.futures

        if not output_path:
            output_path = Path("data/structures")
        else:
            output_path = Path(output_path) / "structures"

        output_path.mkdir(parents=True, exist_ok=True)

        pdb_codes: List[str] = []
        afdb_codes: List[str] = []

        for uid, record in self.records.items():
            for s_id, structure in record.structures.items():
                if structure.source == "pdb" and structure_source in (None, "pdb"):
                    pdb_codes.append(structure.structure_id.split("_")[0])
                elif structure.source == "afdb" and structure_source in (None, "afdb"):
                    afdb_codes.append(structure.structure_id)

        # For sequence-only datasets (e.g. profuse-cafa5) the records carry no
        # pre-populated structure entries.  When the caller explicitly requests
        # AFDB, fall back to using each record's UniProt accession directly.
        if structure_source == "afdb" and not afdb_codes:
            afdb_codes = list(self.records.keys())
            logger.info(
                "No pre-populated AFDB structure entries found; treating all "
                "%d record keys as UniProt accessions for AFDB download.",
                len(afdb_codes),
            )

        if pdb_codes and structure_source != "afdb":
            if download_pdb_multiprocessing is None:
                raise ModuleNotFoundError(
                    "Downloading PDB structures requires the optional 'graphein' dependency."
                )
            download_pdb_multiprocessing(
                pdb_codes=pdb_codes,
                out_dir=output_path,
                format=format,
                overwrite=overwrite,
                max_workers=max_workers,
                chunksize=chunksize,
            )

        if afdb_codes:
            if download_alphafold_structure is None:
                raise ModuleNotFoundError(
                    "Downloading AlphaFold structures requires the optional 'graphein' dependency."
                )
            is_mmcif = format in ("mmcif", "cif", "bcif")
            ext = ".cif" if is_mmcif else ".pdb"
            pending = (
                afdb_codes
                if overwrite
                else [uid for uid in afdb_codes if not (output_path / f"{uid}{ext}").exists()]
            )
            logger.info(
                "Downloading %d AFDB structures (v%d) to %s with %d workers",
                len(pending),
                afdb_version,
                output_path,
                max_workers,
            )

            def _fetch_afdb(uniprot_id: str) -> Optional[str]:
                try:
                    result = download_alphafold_structure(
                        uniprot_id=uniprot_id,
                        out_dir=str(output_path),
                        version=afdb_version,
                        rename=True,
                        pdb=not is_mmcif,
                        mmcif=is_mmcif,
                        aligned_score=False,
                    )
                                
                    # The downloader returns None when the file is not found on AFDB.
                    if result is None:
                        return f"no AFDB structure returned for {uniprot_id}"

                    # With aligned_score=False, result should be a single path string.
                    # Still handle tuples defensively in case the helper changes later.
                    if isinstance(result, tuple):
                        structure_path = Path(result[0])
                    else:
                        structure_path = Path(result)

                    if not structure_path.exists():
                        return (
                            f"download returned path but file not found: {structure_path}"
                        )

                    # Optional sanity check: ensure the file is non-empty.
                    if structure_path.stat().st_size == 0:
                        return f"downloaded file is empty: {structure_path}"

                    return None
                                
                except Exception as exc:
                    return str(exc)

            failed: List[str] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
                future_to_uid = {pool.submit(_fetch_afdb, uid): uid for uid in pending}
                for i, future in enumerate(concurrent.futures.as_completed(future_to_uid), 1):
                    uid = future_to_uid[future]
                    err = future.result()
                    if err:
                        # logger.warning("AFDB download failed for %s: %s", uid, err)
                        failed.append(uid)
                    if i % 500 == 0 or i == len(pending):
                        logger.info(
                            "  AFDB progress: %d/%d done, %d failed", i, len(pending), len(failed)
                        )

            if failed:
                fail_path = output_path / "afdb_failed.txt"
                fail_path.write_text("\n".join(failed))
                logger.warning(
                    "%d AFDB downloads failed; accessions written to %s", len(failed), fail_path
                )

        return output_path

    def _log_statistics(self):
        """Log statistical information about the loaded dataset."""
        logger.info("=== Dataset Statistics ===")
        logger.info(f"Total proteins: {len(self.records)}")
        
        # Count GO terms by aspect
        aspect_counts = {"MFO": 0, "BPO": 0, "CCO": 0}
        total_annotations = 0
        

        missing_aspect_collection = set()
        for record in self.records.values():
            for annotation in record.go_annotations:
                if annotation.aspect is not None:
                    aspect_counts[annotation.aspect] += 1
                    total_annotations += 1
                else:
                    missing_aspect_collection.add(annotation.term_id)
        if len(missing_aspect_collection) > 0:
            logger.warning(f"Annotations with missing aspects: {missing_aspect_collection}")

        logger.info(f"Total GO annotations: {total_annotations}")
        logger.info(f"Annotations by aspect:")
        for aspect, count in aspect_counts.items():
            logger.info(f"  {aspect}: {count}")
        
        # Proteins with sequences
        proteins_with_sequences = sum(1 for record in self.records.values() if record.sequence)
        logger.info(f"Proteins with sequences: {proteins_with_sequences}")
        
        # Proteins with structures
        proteins_with_structures = sum(1 for record in self.records.values() if record.structures)
        logger.info(f"Proteins with structures: {proteins_with_structures}")



if __name__ == '__main__':
    root = Path("data/benchmarks/profuse-cafa5")  # directory with train/val/test files

    val_ds   = ProteinDataset.load_proteins(root, "val")
    test_ds  = ProteinDataset.load_proteins(root, "test")
    train_ds = ProteinDataset.load_proteins(root, "train")

    merged_ds = train_ds + val_ds + test_ds  # merge datasets
    # Save a fast Parquet table:
    merged_ds.save_parquet(root / "dataset.parquet")

    test_ds.save_parquet(root / "test_table.parquet")
    val_ds.save_parquet(root / "val_table.parquet")
    train_ds.save_parquet(root / "train_table.parquet")

    # Load it back later:
    train_ds_fast = ProteinDataset.load_parquet(root / "train_table.parquet")
    test_ds_fast = ProteinDataset.load_parquet(root / "test_table.parquet")
    val_ds_fast = ProteinDataset.load_parquet(root / "val_table.parquet")

    assert len(train_ds.records) == len(train_ds_fast.records)
    assert len(test_ds.records) == len(test_ds_fast.records)

    assert len(merged_ds.records) == len(ProteinDataset.load_parquet(root / "dataset.parquet").records)
    merged_ds._log_statistics()