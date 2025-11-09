import json
import logging
import numpy as np
import pandas as pd
from collections import defaultdict
from typing import Optional, Dict, List, Literal, Union, Callable, Iterator, Any, Iterable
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

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)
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

    def add_record(self, record: ProteinRecord, overwrite: bool = True) -> None:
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
                pass
                # logger.warning(f"Overwriting existing protein record with UID {record.uid}")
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

    def _as_rows(self) -> Iterator[Dict[str, Any]]:
        """Generate rows for CSV export."""
        for rec in self.records.values():
            # rec.structures is now Dict[str, StructureInfo], iterate over VALUES
            structs = (
                f"{s.source}:{s.structure_id}" + (f":{s.chain}" if s.chain else "")
                for s in rec.structures.values()
                if s.source and s.structure_id
            )
            
            gos = ";".join(
                f"{g.term_id}|{g.aspect or ''}|{','.join(g.evidence_code) if isinstance(g.evidence_code, list) else g.evidence_code}"
                for g in rec.go_annotations
            )
            
            labels_str = ";".join(map(str, rec.labels)) if rec.labels else "" 
            
            yield {
                "uid": rec.uid,
                "sequence": rec.sequence or "",
                "structures": ";".join(structs),
                "go_annotations": gos,
                "labels": labels_str,
                "preferred_structure_id": rec.preferred_structure_id or "",
                "taxon_id": rec.taxon_id or "",
                "taxon_name": rec.taxon_name or "",
                "metadata": str(rec.metadata) if rec.metadata else ""
            }
    

    def save(self, output_path: Path, *, fmt: Literal["json", "csv"] = "json") -> None:
        """
        Save the dataset to a JSON file or CSV file.
        Args:
            output_path (Path): Path to the output file.
        Raises:
            ValueError: If the format is not supported
        """
    
        output_path = Path(output_path)     
        logger.info(f"Saving dataset to {output_path}")
        if fmt == "csv":
            df = pd.DataFrame(list(self._as_rows()))
            df.to_csv(output_path, index=False)
        else:
            try:
                with open(output_path, "w") as f:
                    json.dump(
                        {uid: dataclass_to_dict(record) for uid, record in self.records.items()},
                        f, indent=2
                    )
                logger.info(f"Successfully saved dataset to {output_path}")
                
            except Exception as e:
                logger.error(f"Error saving dataset: {e}")
                raise Exception(f"Error saving dataset: {e}")

    def load(self, input_path: Path) -> None:
        """
        Load the dataset from a JSON file.
        """
        with open(input_path, "r") as f:
            data = json.load(f)
            for uid, record_dict in data.items():
                self.records[uid] = dict_to_protein_record(record_dict)
    

    def save_protein_ids(self, output_path: Path) -> None:
        """
        Save all protein IDs in the dataset as a text file.
        """
        with open(output_path, "w") as f:
            for uid in self.records.keys():
                f.write(uid + "\n")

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
        SeqIO.write(records, output_path, "fasta")
    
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

