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
    aspect: Optional[OntologyAspect] = None
    evidence_code: Optional[str] = None

@dataclass
class ProteinRecord:
    """
    Protein record containing protein sequence, GO annotations, and structure information.
    """
    uid: str                          # UniProt ID
    sequence: Optional[str] = None
    labels: Optional[List[int]] = None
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
    return ProteinRecord(
        uid=d["uid"],
        sequence=d.get("sequence"),
        go_annotations=[GOAnnotation(**a) for a in d.get("go_annotations", [])],
        structures=[StructureInfo(**s) for s in d.get("structures", [])],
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

    def get_protein_ids(self) -> List[str]:
        """
        Get protein IDs for a dataset.
        """
        return list(self.records.keys())
    
    def get_sequences(self) -> Dict[str, str | None]:
        """
        Get protein sequences for a dataset.    
        Args:
            None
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
                raise ValueError("Expected labels to be one-hot encoded. Call transform_labels(..., one_hot=True) first.")

        if not label_matrix:
            raise ValueError("No label data found. Make sure you called transform_labels with one_hot=True.")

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
        allowed_codes = [code.upper() for code in evidence_codes]
        def process(records: Dict[str, ProteinRecord]) -> Dict[str, ProteinRecord]:
            out = {}
            for uid, record in records.items():
                kept = [a for a in record.go_annotations
                        if (a.evidence_code or "").upper() in allowed_codes]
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

    def _as_rows(self) -> Iterator[Dict[str, Any]]:
        """Yield one flat dict per protein record (for CSV export)."""
        for rec in self.records.values():
            # helper generators that return only real str values
            go_ids   = (a.term_id            for a in rec.go_annotations if a.term_id)
            go_codes = (a.evidence_code      for a in rec.go_annotations if a.evidence_code)
            structs  = (f"{s.source}:{s.structure_id}"
                        for s in rec.structures if s.source and s.structure_id)

            yield {
                "uid":        rec.uid,
                "sequence":   rec.sequence,
                "taxon_id":   rec.taxon_id,
                "go_terms":   ";".join(go_ids),       
                "go_codes":   ";".join(go_codes),     
                "structures": ";".join(structs),      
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
    
    def transform_labels(self, go_terms_to_ids: Dict[str, int], one_hot: bool = False) -> None:
        """
        Transform GO term annotations to either a list of label IDs or a one-hot encoded vector.

        Args:
            go_terms_to_ids (Dict[str, int]): Dictionary mapping GO term IDs to integer indices.
            one_hot (bool): If True, produce one-hot encoded vectors; otherwise, store label ID lists.
        """
        num_classes = len(go_terms_to_ids)

        for record in self.records.values():
            label_ids = [go_terms_to_ids[a.term_id] for a in record.go_annotations if a.term_id in go_terms_to_ids]

            if one_hot:
                one_hot_vec = [0] * num_classes
                for idx in label_ids:
                    one_hot_vec[idx] = 1
                record.labels = one_hot_vec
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
            for structure in record.structures:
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
                out_dir=output_path / "pdb",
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
                    out_dir=str(output_path / "afdb"),
                    version=2,
                    rename=True,
                    pdb=format == "pdb",
                    mmcif=format == "mmcif",
                    aligned_score=True,
                )
        return output_path