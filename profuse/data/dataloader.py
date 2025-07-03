import pandas as pd
import logging
from pathlib import Path
from typing import Optional, Dict, List, Union, Literal
from profuse.schema.core import ProteinDataset, ProteinRecord, GOAnnotation, OntologyAspect
from profuse.io import cafa5, pdbch

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)

DatasetFormat = Literal["cafa5", "pdbch"]


class ProteinDataLoader:
    """
    Unified data loader for protein datasets using the ProFuSE schema.
    
    This class provides a consistent interface for loading different protein dataset formats
    and converting them to the standardized ProteinDataset format defined in schema/core.py.
    
    Supported formats:
        - "cafa5": CAFA5-style tab-separated file
        - "pdbch": PDB-chain format file
    
    Attributes:
        format (DatasetFormat): Format of the input file
        path (Path): Path to the input file
        dataset (ProteinDataset): Loaded protein dataset
        report_stats (bool): Whether to log statistical summaries
    """

    def __init__(self, format: DatasetFormat, path: Union[str, Path], report_stats: bool = False):
        """
        Initialize the ProteinDataLoader.
        
        Args:
            format: Format of the input file ("cafa5" or "pdbch")
            path: File path to the dataset
            report_stats: If True, logs statistics of the loaded dataset
            
        Raises:
            ValueError: If the format is not supported
            FileNotFoundError: If the file is not found
        """
        self.format = format.lower()
        self.path = Path(path)
        self.report_stats = report_stats
        self.dataset = ProteinDataset()
        
        supported_formats = ["cafa5", "pdbch"]
        if self.format not in supported_formats:
            logger.error(f"Unsupported format: '{self.format}'. Supported formats: {supported_formats}")
            raise ValueError(f"Unsupported format: '{self.format}'. Supported formats: {supported_formats}")
        
        if not self.path.exists():
            logger.error(f"File not found: {self.path}")
            raise FileNotFoundError(f"File not found: {self.path}")
        
        self._load_dataset()
        
        if self.report_stats:
            self._log_statistics()

    def _load_dataset(self):
        """Load the dataset using the appropriate IO module."""
        logger.info(f"Loading {self.format} dataset from: {self.path}")
        
        try:
            if self.format == "cafa5":
                self.dataset = cafa5.load_cafa5(str(self.path))
            elif self.format == "pdbch":
                self.dataset = pdbch.load_pdbch(str(self.path))
            
            logger.info(f"Successfully loaded {len(self.dataset.records)} protein records")
            
        except Exception as e:
            logger.error(f"Error loading dataset: {e}")
            raise

    def _log_statistics(self):
        """Log statistical information about the loaded dataset."""
        logger.info("=== Dataset Statistics ===")
        logger.info(f"Total proteins: {len(self.dataset.records)}")
        
        # Count GO terms by aspect
        aspect_counts = {"MFO": 0, "BPO": 0, "CCO": 0}
        total_annotations = 0
        
        for record in self.dataset.records.values():
            for annotation in record.go_annotations:
                aspect_counts[annotation.aspect] += 1
                total_annotations += 1
        
        logger.info(f"Total GO annotations: {total_annotations}")
        logger.info(f"Annotations by aspect:")
        for aspect, count in aspect_counts.items():
            logger.info(f"  {aspect}: {count}")
        
        # Proteins with sequences
        proteins_with_sequences = sum(1 for record in self.dataset.records.values() if record.sequence)
        logger.info(f"Proteins with sequences: {proteins_with_sequences}")
        
        # Proteins with structures
        proteins_with_structures = sum(1 for record in self.dataset.records.values() if record.structures)
        logger.info(f"Proteins with structures: {proteins_with_structures}")

    def get_protein_record(self, protein_id: str) -> Optional[ProteinRecord]:
        """
        Get a specific protein record by ID.
        
        Args:
            protein_id: Protein identifier
            
        Returns:
            ProteinRecord if found, None otherwise
        """
        return self.dataset.records.get(protein_id)

    def get_go_terms(self, protein_id: str, aspect: Optional[OntologyAspect] = None) -> List[str]:
        """
        Get GO terms for a specific protein and optionally filter by aspect.
        
        Args:
            protein_id: Protein identifier
            aspect: Optional GO aspect to filter by ("MFO", "BPO", "CCO")
            
        Returns:
            List of GO term IDs
            
        Raises:
            ValueError: If aspect is not one of the supported values
        """
        if aspect and aspect not in ["MFO", "BPO", "CCO"]:
            raise ValueError(f"Unsupported aspect: '{aspect}'. Supported: MFO, BPO, CCO")
        
        record = self.get_protein_record(protein_id)
        if record is None:
            logger.warning(f"Protein ID not found: {protein_id}")
            return []
        
        return record.get_go_terms(aspect)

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

    def get_sequences(self) -> Dict[str, str]:
        """
        Get all protein sequences in the dataset.
        
        Returns:
            Dictionary mapping protein IDs to sequences
        """
        return self.dataset.get_sequences()

    def get_annotations(self, aspect: Optional[OntologyAspect] = None) -> Dict[str, List[str]]:
        """
        Get GO annotations for all proteins in the dataset.
        
        Args:
            aspect: Optional GO aspect to filter by
            
        Returns:
            Dictionary mapping protein IDs to lists of GO terms
        """
        return self.dataset.get_annotations(aspect)

    def get_preferred_structures(self) -> Dict[str, 'StructureInfo']:
        """
        Get preferred structures for all proteins in the dataset.
        
        Returns:
            Dictionary mapping protein IDs to structure information
        """
        return self.dataset.get_preferred_structures()

    def get_protein_ids(self) -> List[str]:
        """
        Get all protein IDs in the dataset.
        
        Returns:
            List of protein IDs
        """
        return list(self.dataset.records.keys())

    def get_total_proteins(self) -> int:
        """
        Get the total number of proteins in the dataset.
        
        Returns:
            Number of proteins
        """
        return len(self.dataset.records)

    def get_go_term_count(self, protein_id: str, aspect: Optional[OntologyAspect] = None) -> int:
        """
        Get the count of GO terms for a specific protein.
        
        Args:
            protein_id: Protein identifier
            aspect: Optional GO aspect to filter by
            
        Returns:
            Number of GO terms
        """
        record = self.get_protein_record(protein_id)
        if record is None:
            return 0
        
        if aspect:
            return len([ann for ann in record.go_annotations if ann.aspect == aspect])
        else:
            return len(record.go_annotations)

    def get_number_of_go_terms(self, protein_id: str, aspect: str) -> Optional[int]:
        """
        Get the number of GO terms for a specific protein and aspect.
        
        Args:
            protein_id: Protein identifier
            aspect: GO aspect ("MFO", "BPO", "CCO")
            
        Returns:
            Number of GO terms, or None if protein not found
            
        Raises:
            ValueError: If aspect is not supported
        """
        if aspect not in ["MFO", "BPO", "CCO"]:
            raise ValueError(f"Unsupported aspect: '{aspect}'. Supported: MFO, BPO, CCO")
        
        record = self.get_protein_record(protein_id)
        if record is None:
            return None
        
        return len([ann for ann in record.go_annotations if ann.aspect == aspect])

    def filter_by_aspect(self, aspect: OntologyAspect) -> 'ProteinDataLoader':
        """
        Create a new ProteinDataLoader with only proteins that have annotations for the specified aspect.
        
        Args:
            aspect: GO aspect to filter by
            
        Returns:
            New ProteinDataLoader with filtered dataset
        """
        if aspect not in ["MFO", "BPO", "CCO"]:
            raise ValueError(f"Unsupported aspect: '{aspect}'. Supported: MFO, BPO, CCO")
        
        # Create a new dataset with filtered records
        filtered_dataset = ProteinDataset()
        
        for protein_id, record in self.dataset.records.items():
            # Check if this protein has annotations for the specified aspect
            has_aspect_annotations = any(ann.aspect == aspect for ann in record.go_annotations)
            
            if has_aspect_annotations:
                # Create a new record with only annotations for the specified aspect
                filtered_annotations = [ann for ann in record.go_annotations if ann.aspect == aspect]
                filtered_record = ProteinRecord(
                    uid=record.uid,
                    sequence=record.sequence,
                    go_annotations=filtered_annotations,
                    structures=record.structures
                )
                filtered_dataset.add_record(filtered_record)
        
        # Create a new loader with the filtered dataset
        new_loader = ProteinDataLoader.__new__(ProteinDataLoader)
        new_loader.format = self.format
        new_loader.path = self.path
        new_loader.report_stats = False
        new_loader.dataset = filtered_dataset
        
        return new_loader

    def save(self, output_path: Union[str, Path], format: Optional[DatasetFormat] = None):
        """
        Save the dataset to a file in the specified format.
        
        Args:
            output_path: Path where to save the file
            format: Format to save in (defaults to the original format)
            
        Raises:
            ValueError: If the format is not supported
        """
        save_format = format or self.format
        output_path = Path(output_path)
        
        supported_formats = ["cafa5", "pdbch"]
        if save_format not in supported_formats:
            raise ValueError(f"Unsupported save format: '{save_format}'. Supported formats: {supported_formats}")
        
        logger.info(f"Saving dataset to {output_path} in {save_format} format")
        
        try:
            if save_format == "cafa5":
                cafa5.write_cafa5(self.dataset, str(output_path))
            elif save_format == "pdbch":
                pdbch.write_pdbch(self.dataset, str(output_path))
            
            logger.info(f"Successfully saved dataset to {output_path}")
            
        except Exception as e:
            logger.error(f"Error saving dataset: {e}")
            raise

