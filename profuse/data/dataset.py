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
from graphein.protein.utils import download_pdb_multiprocessing, download_alphafold_structure
from profuse.data.sequence_utils import cdhit_wrapper
from profuse.data.structural_utils import _passes_hard_requirements, _score_structure, _effective_coverage
from profuse.data.goontology import GOOntology

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)
OntologyAspect = Literal["MFO", "BPO", "CCO"]
StructureSource = Literal["pdb", "afdb"]
AnnotationLayout = Literal["long", "flat", "auto"]

@dataclass
class StructureInfo:
    """
    Structure information for a protein.
    """
    source: StructureSource
    structure_id: str                 # e.g., "1AKE_A" or "AF-P00533-F1"
    chain: Optional[str] = None
    resolution: Optional[float] = None     # Å
    method: Optional[str] = None          # e.g., "X-ray", "EM", "NMR"
    coverage: Optional[float] = None       # [0,1] fraction of UniProt sequence
    length: Optional[int] = None           # length of UniProt sequence that coverage refers to
    path: Optional[str] = None
    metadata: Dict[str, Union[str, float, int]] = field(default_factory=dict)

@dataclass
class GOAnnotation:
    """
    GO annotation for a protein.
    """
    term_id: str
    aspect: Optional[OntologyAspect] = None
    # store evidence codes as a list (may be empty)
    evidence_code: List[str] = field(default_factory=list)

from dataclasses import dataclass
from typing import Any

@dataclass
class FlatProteinRow:
    """
    Canonical flat representation of a ProteinRecord for CSV/Parquet export.

    All fields are stored as strings to be directly DataFrame-friendly and
    round-trippable. Higher-level types (lists, dicts, etc.) are encoded as
    delimited strings or JSON, and decoded in `ProteinDataset.load_parquet`.
    """
    uid: str
    sequence: str = ""
    structures: str = ""                # "source:structure_id[:chain];..."
    go_terms: str = ""                  # "GO:0001;GO:0002;..."
    go_aspects: str = ""                # "MFO;BPO;..."
    go_codes: str = ""                  # "EXP,IDA;IEA;..."
    labels: str = ""                    # "0;5;12" (multi-hot or ID list)
    preferred_structure_id: str = ""
    taxon_id: str = ""
    taxon_name: str = ""
    metadata: str = ""                  # JSON-encoded dict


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

    
    # ------------------------------------------------------------------
    # Flat schema conversion
    # ------------------------------------------------------------------
    @classmethod
    def from_flat_row(cls, row: "FlatProteinRow") -> "ProteinRecord":
        """
        Reconstruct a ProteinRecord from a FlatProteinRow instance.
        Handles all decoding (delimiters, JSON, evidence lists, etc.).
        """
        import json

        # --- sequence & taxon ---
        sequence = row.sequence or None
        taxon_id = row.taxon_id or None
        taxon_name = row.taxon_name or None

        # --- decode GO terms ---
        terms = [t for t in row.go_terms.split(";") if t] if row.go_terms else []
        aspects = row.go_aspects.split(";") if row.go_aspects else [""] * len(terms)
        codes = row.go_codes.split(";") if row.go_codes else [""] * len(terms)

        go_annotations = []
        for i, term in enumerate(terms):
            aspect = aspects[i] or None if i < len(aspects) else None
            code_str = codes[i] if i < len(codes) else ""
            evidence = [c for c in code_str.split(",") if c] if code_str else []
            go_annotations.append(GOAnnotation(term_id=term, aspect=aspect, evidence_code=evidence))

        # --- decode structures ---
        structures = {}
        if row.structures:
            for tok in row.structures.split(";"):
                if not tok:
                    continue
                parts = tok.split(":")
                source = parts[0]
                sid = parts[1]
                chain = parts[2] if len(parts) > 2 else None
                key = f"{source}:{sid}" + (f":{chain}" if chain else "")
                structures[key] = StructureInfo(
                    source=source,
                    structure_id=sid,
                    chain=chain,
                    resolution=None,
                    method=None,
                    coverage=None,
                    length=None,
                    path=None,
                    metadata={},
                )

        # --- decode labels ---
        labels = None
        if row.labels:
            try:
                labels = [int(x) for x in row.labels.split(";") if x]
            except ValueError:
                labels = [x for x in row.labels.split(";") if x]

        # --- decode metadata ---
        metadata = {}
        if row.metadata:
            try:
                metadata = json.loads(row.metadata)
            except Exception:
                metadata = {}

        # assemble
        return cls(
            uid=row.uid,
            sequence=sequence,
            labels=labels,
            go_annotations=go_annotations,
            structures=structures,
            preferred_structure_id=row.preferred_structure_id or None,
            taxon_id=taxon_id,
            taxon_name=taxon_name,
            metadata=metadata,
        )

    def to_flat_row(self) -> "FlatProteinRow":
        """
        Convert this ProteinRecord into a canonical FlatProteinRow.
        All encoding rules (delimiters, JSON) are centralized here.
        """
        import json

        # structures: "source:structure_id[:chain]" ; separated
        structs = []
        for s in self.structures.values():
            if s.source and s.structure_id:
                base = f"{s.source}:{s.structure_id}"
                if s.chain:
                    base += f":{s.chain}"
                structs.append(base)

        # GO annotations → three columns
        go_terms, go_aspects, go_codes = [], [], []
        for g in self.go_annotations:
            go_terms.append(g.term_id or "")
            go_aspects.append(g.aspect or "")
            if g.evidence_code is None:
                go_codes.append("")
            elif isinstance(g.evidence_code, list):
                go_codes.append(",".join(g.evidence_code))
            else:
                go_codes.append(str(g.evidence_code))

        metadata_str = ""
        if self.metadata:
            try:
                metadata_str = json.dumps(self.metadata)
            except Exception:
                metadata_str = str(self.metadata)

        labels_str = ""
        if self.labels is not None:
            labels_str = ";".join(str(x) for x in self.labels)

        return FlatProteinRow(
            uid=self.uid,
            sequence=self.sequence or "",
            structures=";".join(structs),
            go_terms=";".join(go_terms),
            go_aspects=";".join(go_aspects),
            go_codes=";".join(go_codes),
            labels=labels_str,
            preferred_structure_id=self.preferred_structure_id or "",
            taxon_id=self.taxon_id or "",
            taxon_name=self.taxon_name or "",
            metadata=metadata_str,
        )

    def get_go_terms(self, aspect: Optional[OntologyAspect] = None) -> List[str]:
        """
        Get GO terms for a protein.
        """
        if aspect:
            return [a.term_id for a in self.go_annotations if a.aspect == aspect]
        return [a.term_id for a in self.go_annotations]

    def get_best_structure(self) -> Optional[StructureInfo]:
        """
        Choose the best structure among self.structures (dict[str, StructureInfo]).

        Criteria:
        - Coverage: higher is better (must be ≥ 0.70 to be eligible)
        - Resolution (Å): lower is better
        - Method preference: X-ray > EM (cryo-EM) > NMR > other
        - Prefer experimental (PDB) over predicted (AFDB) if comparable
        - Identity: must be ≥ 0.90 if available (0–1 or 0–100). If unknown, not enforced.
        - If multiple tie, choose deterministically by stable key.

        Side effect:
        - Sets self.preferred_structure_id to the chosen key if a winner exists.
        """
        if not self.structures:
            self.preferred_structure_id = None
            return None

        # filter by hard requirements (coverage ≥ 0.70; identity ≥ 0.90 when present)
        eligible = []
        for k, s in self.structures.items():
            try:
                if _passes_hard_requirements(s, min_cov=0.70, require_identity=True):
                    eligible.append((k, s))
            except Exception:
                # be conservative: skip broken entries
                continue

        # If nothing passes strict filters, try relaxing identity (keep coverage≥0.70)
        if not eligible:
            for k, s in self.structures.items():
                try:
                    if _passes_hard_requirements(s, min_cov=0.70, require_identity=False):
                        eligible.append((k, s))
                except Exception:
                    continue

        if not eligible:
            self.preferred_structure_id = None
            return None

        # score and pick the best
        best_key, best_struct = max(eligible, key=lambda ks: _score_structure(ks[0], ks[1]))

        # persist selection
        self.preferred_structure_id = best_key
        # also mirror a compact summary in metadata for downstream use
        # bs = {
        #     "source": best_struct.source,
        #     "structure_id": best_struct.structure_id,
        #     "chain": best_struct.chain,
        #     "coverage": float(_effective_coverage(best_struct)),
        #     "resolution": None if best_struct.resolution is None else float(best_struct.resolution),
        #     "length": best_struct.length,
        #     "method": (getattr(best_struct, "method", None)
        #             or (best_struct.metadata.get("method") if best_struct.metadata else None)),
        # }
        return best_struct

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
    # Normalize evidence_code to list if input uses string
    go_annotations = []
    for a in d.get("go_annotations", []):
        ev = a.get("evidence_code", [])
        if ev is None:
            ev_list = []
        elif isinstance(ev, list):
            ev_list = [str(x) for x in ev if x is not None and x != ""]
        else:
            ev_list = [str(ev)] if str(ev) != "" else []
        go_annotations.append(GOAnnotation(term_id=a.get("term_id"), aspect=a.get("aspect"), evidence_code=ev_list))

    # Parse structures as DICT (not list)
    structures_dict = {}
    structures_data = d.get("structures", {})
    
    if isinstance(structures_data, dict):
        # New format: dict of {key: StructureInfo}
        for key, struct_data in structures_data.items():
            if isinstance(struct_data, dict):
                structures_dict[key] = StructureInfo(**struct_data)
            elif isinstance(struct_data, StructureInfo):
                structures_dict[key] = struct_data
    elif isinstance(structures_data, list):
        # Old format: list of StructureInfo (convert to dict)
        for struct_data in structures_data:
            if isinstance(struct_data, dict):
                s = StructureInfo(**struct_data)
            elif isinstance(struct_data, StructureInfo):
                s = struct_data
            else:
                continue
            
            # Generate key for old format
            if s.source == "pdb":
                key = f"pdb:{s.structure_id}:{s.chain or ''}"
            elif s.source == "afdb":
                key = f"afdb:{s.structure_id}"
            else:
                key = f"{s.source}:{s.structure_id}"
            
            structures_dict[key] = s

    return ProteinRecord(
        uid=d["uid"],
        sequence=d.get("sequence"),
        go_annotations=go_annotations,
        structures=structures_dict, 
        preferred_structure_id=d.get("preferred_structure_id"),
        taxon_id=d.get("taxon_id"),
        taxon_name=d.get("taxon_name"),
        metadata=d.get("metadata", {}),
    )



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
        - When duplicates are found, new IDs are suffixed with _1, _2, etc.
          The renaming is deterministic and preserves the original record content.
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
                # Clone record with updated uid
                new_rec = copy.deepcopy(rec)
                merged.records[new_uid] = new_rec
            else:
                merged.records[uid] = rec
            existing_ids.add(new_uid)
        if rename_count > 0:
            logger.info("Total renamed protein IDs due to duplicates: %d", rename_count)
        return merged

    def get_protein_ids(self) -> List[str]:
        """
        Get all protein IDs in the dataset.
        
        Returns:
            List of protein IDs
        """
        return list(self.records.keys())
    
    def get_sequences(self) -> Dict[str, str | None]:
        """
        Get protein sequences mapped by UniProt ID.

        Returns:
            Dict[str, str | None]: Dictionary mapping UniProt IDs to their protein sequences.
        """
        return {uid: rec.sequence for uid, rec in self.records.items()}
    
    def get_go_terms(self, aspect: Optional[OntologyAspect] = None) -> List[str]:
        """
        Get GO terms for a dataset.
        Args:
            aspect (Optional[OntologyAspect]): Optional ontology aspect to filter GO terms.
        Returns:
            List[str]: List of GO terms.
        """
        if aspect:
            return list(set([a.term_id for a in self.records.values() for a in a.go_annotations if a.aspect == aspect]))
        else:
            return list(set([a.term_id for a in self.records.values() for a in a.go_annotations]))
    
    def get_annotations(self, aspect: Optional[OntologyAspect] = None) -> Dict[str, List[str]]:
        """
        Get GO terms for a dataset.
        Args:
            aspect (Optional[OntologyAspect]): Optional ontology aspect to filter GO terms.
        Returns:
            Dict[str, List[str]]: Dictionary mapping UniProt IDs to their GO terms.
        """
        return {uid: rec.get_go_terms(aspect) for uid, rec in self.records.items()}
        
        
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
        return {
            uid: rec.get_best_structure()
            for uid, rec in self.records.items()
            if rec.get_best_structure() is not None
        }

    def add_record(self, record: ProteinRecord, overwrite: bool = False) -> None:
        """
        Add a protein record to the dataset.

        Args:
            record (ProteinRecord): Protein record to add to the dataset.
            overwrite (bool): If True, overwrite existing record with same UID. Default: False.

        Behavior:
            - If a record with the same UID exists and overwrite=False -> skip and log.
            - If overwrite=True -> replace the existing record.
        """
        if record.uid in self.records:
            if overwrite:
                logger.warning(f"Overwriting existing protein record with UID {record.uid}")
                pass
            else:
                logger.warning(f"Protein record with UID {record.uid} already exists — skipping add_record")
                return
        self.records[record.uid] = record
    

    
    def _filter_by_func(self, filter_func: Callable[[ProteinRecord], bool], inplace: bool = True) -> "ProteinDataset":
        """
        Filter the dataset by a function.
        """
        if inplace:
            self.records = {id: record for id, record in self.records.items() if filter_func(record)}
            return self
        else:
            return ProteinDataset({id: record for id, record in self.records.items() if filter_func(record)})
        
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
        allowed_codes = {code.upper() for code in evidence_codes}
        def process(records: Dict[str, ProteinRecord]) -> Dict[str, ProteinRecord]:
            out = {}
            for uid, record in records.items():
                kept = []
                for a in record.go_annotations:
                    # normalize to list
                    evs = a.evidence_code if isinstance(a.evidence_code, list) else ([a.evidence_code] if a.evidence_code else [])
                    if any((str(ev).upper() in allowed_codes) for ev in evs):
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
        
    
    def filter_by_protein_ids(self, protein_ids: List[str], inplace: bool = True) -> "ProteinDataset":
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
            return any(s.source == structure_source for s in record.structures)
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
        Get a split of the dataset.
        """
        return self._filter_by_func(lambda r: r.metadata.get("split") == split, inplace=False)

    def filter_best_structures(self) -> "ProteinDataset":
        """
        Filter the dataset by best structures.
        """
        pass # TODO: implement this # see issue #31
    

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
    
    def fix_go_aspects(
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
        ds, fix_stats, seeds_by_aspect = self.fix_go_aspects(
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

    def from_dict(cls, data: dict) -> "ProteinRecord":
        """Create record from dictionary (for JSON loading)."""
        # Parse structures from dict format
        structures_dict = {}
        if "structures" in data and isinstance(data["structures"], dict):
            for key, struct_data in data["structures"].items():
                if isinstance(struct_data, dict):
                    structures_dict[key] = StructureInfo(**struct_data)
                elif isinstance(struct_data, StructureInfo):
                    structures_dict[key] = struct_data
    
        # Parse GO annotations
        go_annotations = []
        if "go_annotations" in data:
            for go_data in data["go_annotations"]:
                if isinstance(go_data, dict):
                    go_annotations.append(GOAnnotation(**go_data))
                elif isinstance(go_data, GOAnnotation):
                    go_annotations.append(go_data)
    
        return cls(
            uid=data["uid"],
            sequence=data.get("sequence"),
            labels=data.get("labels"),
            go_annotations=go_annotations,
            structures=structures_dict, 
            preferred_structure_id=data.get("preferred_structure_id"),
            taxon_id=data.get("taxon_id"),
            taxon_name=data.get("taxon_name"),
            metadata=data.get("metadata", {})
        )

    # ------------------------------------------------------------------
    # Flat table I/O (CSV / Parquet) + JSON I/O
    # ------------------------------------------------------------------

    def _as_rows(self) -> Iterator[Dict[str, Any]]:
        """
        Generate flat rows for CSV/Parquet export (schema = FlatProteinRow).
        """
        for rec in self.records.values():
            yield asdict(rec.to_flat_row())

    def to_dataframe(self) -> pd.DataFrame:
        """
        Convert dataset to a flat pandas DataFrame.

        Columns match FlatProteinRow:
            uid, sequence, structures,
            go_terms, go_aspects, go_codes,
            labels, preferred_structure_id,
            taxon_id, taxon_name, metadata
        """
        return pd.DataFrame(list(self._as_rows()))

    def save(
        self,
        output_path: Path,
        *,
        fmt: Literal["json", "csv", "parquet"] = "json",
    ) -> None:
        """
        Save the dataset as JSON (nested dataclasses) or flat CSV/Parquet.
        """
        output_path = Path(output_path)
        logger.info("Saving dataset to %s", output_path)

        if fmt == "csv":
            df = self.to_dataframe()
            df.to_csv(output_path, index=False)
            return

        if fmt == "parquet":
            df = self.to_dataframe()
            df.to_parquet(output_path, index=False)
            return

        # JSON (nested dataclass form)
        try:
            with open(output_path, "w") as f:
                json.dump(
                    {uid: dataclass_to_dict(record) for uid, record in self.records.items()},
                    f,
                    indent=2,
                )
            logger.info("Successfully saved dataset to %s", output_path)
        except Exception as e:
            logger.error("Error saving dataset: %s", e)
            raise

    def save_parquet(self, output_path: Path) -> None:
        """
        Save the flat table representation to a Parquet file.

        Schema is identical to `to_dataframe()` / `FlatProteinRow` and
        is fully reconstructable via `ProteinDataset.load_parquet`.
        """
        output_path = Path(output_path)
        if not output_path.suffix:
            output_path = output_path.with_suffix(".parquet")
        df = self.to_dataframe()
        df.to_parquet(output_path, index=False)
        logger.info("Saved dataset table to Parquet: %s", output_path)

    @classmethod
    def load_parquet(cls, path: Union[str, Path]) -> "ProteinDataset":
        """
        Reconstruct a ProteinDataset from a Parquet file produced by `save_parquet`.
        """
        path = Path(path)
        df = pd.read_parquet(path)
        ds = cls()
        for _, row in df.iterrows():
            kwargs: Dict[str, str] = {}
            for field_name in FlatProteinRow.__dataclass_fields__.keys():  # type: ignore[attr-defined]
                if field_name in df.columns:
                    val = row[field_name]
                    if pd.isna(val):
                        kwargs[field_name] = ""
                    else:
                        kwargs[field_name] = str(val)
                else:
                    kwargs[field_name] = ""
            flat = FlatProteinRow(**kwargs)
            rec = ProteinRecord.from_flat_row(flat)
            ds.records[rec.uid] = rec
        logger.info(
            "Loaded ProteinDataset from Parquet %s with %d proteins",
            path,
            len(ds.records),
        )
        return ds

    def load(self, input_path: Union[str, Path], format: Literal["json", "parquet"]) -> None:
        """
        Load the dataset from a JSON file or Parquet file into this instance.
        """
        input_path = Path(input_path)
        if input_path.is_dir():
            input_path = input_path / f"dataset.{format}"
            logger.info("Loading dataset from directory, using file: %s", input_path)

        if format == "parquet":
            ds = ProteinDataset.load_parquet(input_path)
            self.records = ds.records
            self.metadata = ds.metadata
            return

        with open(input_path, "r") as f:
            data = json.load(f)
        for uid, record_dict in data.items():
            self.records[uid] = dict_to_protein_record(record_dict)


    def save_protein_ids(self, output_path: Path) -> None:
        """
        Save all protein IDs in the dataset.

        Behaviour
        ---------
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
                for uid in self.records.keys():
                    f.write(uid + "\n")
            return

        # collect all split types and potential fields / categorical values
        all_split_types: set[str] = set()
        field_values: dict[tuple[str, str], set[str]] = {}  # (split_type, field) -> set of possible categorical values
        scalar_fields: dict[str, set[str]] = {}  # split_type -> set of scalar field names

        for rec in self.records.values():
            splits = getattr(rec, "metadata", {}).get("splits", {}) or {}
            for split_type, split_info in splits.items():
                all_split_types.add(split_type)
                for field, value in split_info.items():
                    if isinstance(value, (list, set, tuple)):
                        field_values.setdefault((split_type, field), set()).update(str(v) for v in value)
                    else:
                        scalar_fields.setdefault(split_type, set()).add(field)

        # construct rows
        rows = []
        for uid, rec in self.records.items():
            row: dict[str, object] = {"uid": uid}
            splits = getattr(rec, "metadata", {}).get("splits", {}) or {}

            for split_type in sorted(all_split_types):
                info = splits.get(split_type, {}) or {}
                row[split_type] = bool(info)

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

        Args:
            output_path (Path): Path to the output FASTA file.
        """
        records = []
        for uid, record in self.records.items():
            if record.sequence:
                seq_record = SeqRecord(Seq(record.sequence), id=uid, description="")
                records.append(seq_record)
            else:
                logger.warning(f"Protein {uid} has no sequence; skipping in FASTA export.")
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
        return_type: Literal["dict"] = "dict", 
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
        if return_type == "dict":
            return sequences
        else:
            # return dataset
            dataset = ProteinDataset()
            for uid, seq in sequences.items():
                record = ProteinRecord(uid=uid, sequence=seq)
                dataset.add_record(record)
            return dataset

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
            df = pd.read_csv(ann_path, sep="\t", dtype=str)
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
    
    def save_annotations(
        self,
        output_path: Union[str, Path],
        layout: AnnotationLayout = "long",
    ) -> None:
        """
        Save GO annotations to a TSV file.

        Args:
            output_path (Union[str, Path]): Path to the output TSV file.
            layout (AnnotationLayout): Layout of the annotation file ("long" or "flat").
        """
        output_path = Path(output_path)
        if layout == "long":
            rows = []
            for uid, record in self.records.items():
                for ann in record.go_annotations:
                    rows.append({
                        "EntryID": uid,
                        "term": ann.term_id,
                        "aspect": ann.aspect or "",
                    })
            df = pd.DataFrame(rows)
            df.to_csv(output_path, sep="\t", index=False)
            logger.info(f"Saved annotations for {len(self.records)} proteins to {output_path}")
        elif layout == "flat":
            raise NotImplementedError("Flat annotation layout is not implemented yet.")
        else:
            raise ValueError(f"Unknown annotation layout: {layout}")

    @staticmethod
    def _load_split_metadata(
        meta_path: Union[str, Path],
        split_type: str = "temporal",
    ) -> Dict[str, Dict[str, Any]]:
        """
        Load split metadata from `<split>.txt` (CSV with header like

            uid,temporal,temporal_interval,temporal_is_lk,...
            temporal_nk_aspects_MFO, ...

        Returns:
            Dict[uid, split_info_dict] where split_info_dict is suitable to
            stash into record.metadata["splits"][split_type].
        """
        meta_path = Path(meta_path)
        if not meta_path.exists():
            logger.warning(f"Split metadata file not found': {meta_path}")
            return {}

        df = pd.read_csv(meta_path, dtype=object)
        if "uid" not in df.columns:
            raise ValueError(f"No 'uid' column in split file: {meta_path}")

        # columns belonging to this split_type
        prefix = f"{split_type}_"
        cols_for_type = [c for c in df.columns if c.startswith(prefix)]
        # one-hot fields for nk_aspects / lk_aspects
        nk_prefix = f"{split_type}_nk_aspects_"
        lk_prefix = f"{split_type}_lk_aspects_"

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
                if short == split_type:  # e.g. "temporal" main bool column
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
        return metadata_by_uid


    @classmethod
    def load_proteins(
        cls,
        root: Union[str, Path],
        split: Literal["train", "val", "test"],
        *,
        split_type: str = "temporal",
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
        split_meta = cls._load_split_metadata(root / f"{split}.txt", split_type=split_type)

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
                meta["splits"] = {split_type: split_meta[uid]}
            record.metadata = meta

            dataset.records[uid] = record

        logger.info(
            f"Constructed ProteinDataset for split '{split}' with {len(dataset.records)} proteins"
        )
        if log_stats:
            dataset._log_statistics()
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
    
    
    def download_structures(self, output_path: Optional[Path] = None, format: Literal["pdb", "mmcif", "cif", "bcif"] = "pdb", overwrite: bool = False,
                            max_workers: int = 8, chunksize: int = 16) -> Path:
        """
        Download structures for the dataset.
        Args:
            output_path (Path): Path to the output directory.
            format (Literal["pdb", "mmcif", "cif", "bcif"]): Format to download.
            overwrite (bool): Overwrite existing files.
            max_workers (int): Number of workers to use.
            chunksize (int): Chunk size.
        """
        if not output_path:
            output_path = Path("data/structures")
        else:
            output_path = Path(output_path)

        pdb_codes = []
        afdb_codes = []

        for record in self.records.values():
            for s_id, structure in record.structures.items():
                if structure.source == "pdb":
                    pdb_codes.append(structure.structure_id.split("_")[0])
                elif structure.source == "afdb":
                    # TODO: decide if we want to store the uniprot id this way or not.
                    afdb_codes.append(structure.structure_id)

        if not output_path.exists():
            output_path.mkdir(parents=True, exist_ok=True)

        if pdb_codes:
            download_pdb_multiprocessing(
                pdb_codes=pdb_codes,
                out_dir=output_path,
                format=format,
                overwrite=overwrite,
                max_workers=max_workers,
                chunksize=chunksize,
            )
        if afdb_codes:
            # TODO: implement multiprocessing for this.
            # TODO: take version as an argument.
            for uniprot_id in afdb_codes:
                download_alphafold_structure(
                    uniprot_id=uniprot_id,
                    out_dir=str(output_path),
                    version=2,
                    rename=True,
                    pdb=format == "pdb",
                    mmcif=format == "mmcif",
                    aligned_score=True,
                )
        return output_path

    def _log_statistics(self):
        """Log statistical information about the loaded dataset."""
        logger.info("=== Dataset Statistics ===")
        logger.info(f"Total proteins: {len(self.records)}")
        
        # Count GO terms by aspect
        aspect_counts = {"MFO": 0, "BPO": 0, "CCO": 0}
        total_annotations = 0
        
        for record in self.records.values():
            for annotation in record.go_annotations:
                if annotation.aspect is not None:
                    aspect_counts[annotation.aspect] += 1
                total_annotations += 1
        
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

    def handle_obsolete_terms(
        self,
        go_ontology: 'GOOntology',
        strategy: Literal["remove", "replace", "keep"] = "remove",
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

