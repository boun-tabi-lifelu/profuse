import pandas as pd
import logging
import torch
import json
from pathlib import Path
from typing import Optional, Dict, List, Union, Literal
from profuse.data.dataset import ProteinDataset, ProteinRecord, StructureInfo, OntologyAspect
from profuse.io.cafa5 import load_cafa5
from profuse.io.pdbch import load_pdbch
from pytorch_lightning import LightningDataModule
from torch_geometric.data import Dataset
from torch.utils.data import Dataset, DataLoader
from sklearn.utils.class_weight import compute_class_weight
from abc import ABC, abstractmethod
from enum import Enum
from profuse.models.schema.inputs import BatchProteinInput

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)

DatasetFormat = Literal["cafa5", "pdbch", "json"]

DatasetType = Literal["sequence", "structure"]

    

class TorchProteinDataset(Dataset, ABC):
    def __init__(self, protein_dataset: ProteinDataset, split: str, device: str = "cpu"):
        """"
        Dataset for protein datasets.

        Args:
            protein_dataset: The protein dataset.
            split: The split of the dataset.
        """
        self.records = [
            record for record in protein_dataset.records.values()
            if record.metadata.get("split") == split
        ]

    def __len__(self):
        return len(self.records)
    

    @abstractmethod
    def __getitem__(self, idx):
        ''''
        '''
        pass
     
    def process(self):
        """
        Process the dataset to get the sequences and labels.
        """
        # TODO: Implement
        pass

class SequenceDataset(TorchProteinDataset):
    def __init__(self, protein_dataset: ProteinDataset, split: str, device: str = "cpu"):
        super().__init__(protein_dataset, split)
        self.device = device

    def __getitem__(self, idx):
        record = self.records[idx]
        return {
            'sequence': record.sequence,
            'labels': record.labels
        }
    
    def collate_fn(self, batch: List[Dict]) -> BatchProteinInput:
        labels = torch.tensor([item["labels"] for item in batch], dtype=torch.float32, device=self.device)
        return BatchProteinInput(
            sequences=[item['sequence'] for item in batch],  # raw strings
            labels=labels
        )
class StructureDataset(TorchProteinDataset):
    def __init__(self, protein_dataset: ProteinDataset, split: str, device: str = "cpu"):
        super().__init__(protein_dataset, split)
        self.device = device

    def __getitem__(self, idx):
        record = self.records[idx]
        return {
            'structure': record.structures,
            'labels': record.labels
        }
    
    def collate_fn(self, batch: List[Dict]) -> BatchProteinInput:
        labels = torch.tensor([item["labels"] for item in batch], dtype=torch.float32, device=self.device)
        return BatchProteinInput(
            structures=[item['structure'] for item in batch],
            labels=labels
        )



class ProteinDataLoader(LightningDataModule):
    def __init__(self, 
                 path: Union[str, Path], 
                 format: DatasetFormat, 
                 aspect: OntologyAspect, 
                 dataset_type: DatasetType = "sequence",
                 batch_size: int = 16, 
                 num_workers: int = 4, 
                 report_stats: bool = False,
                 device: Optional[str] = None,
                 num_classes: int = None
        ):
        """
        DataLoader for protein datasets.

        Args:
            path: The path to the dataset.
            format: The format of the dataset.
            aspect: The aspect of the dataset.
            dataset_type: The type of the dataset.
            batch_size: The batch size.
            num_workers: The number of workers.
            report_stats: Whether to report statistics.
            device: The device to use.
            num_classes: The number of classes when using one-hot encoding.
        """
        super().__init__()

        if format not in ["cafa5", "pdbch", "json"]:
            raise ValueError(f"Unsupported format: {format}. Supported: cafa5, pdbch, json")
        
        if aspect not in ["MFO", "BPO", "CCO"]:
            raise ValueError(f"Unsupported aspect: {aspect}. Supported: MFO, BPO, CCO")
        
        if dataset_type not in ["sequence", "structure"]:
            raise ValueError(f"Unsupported dataset type: {dataset_type}. Supported: sequence, structure")
        
        self.path = Path(path)
        self.format = format.lower()
        self.aspect = aspect
        self.dataset_type = dataset_type
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.report_stats = report_stats
        self.dataset = ProteinDataset()
        self.device = device
        self.num_classes = num_classes
        self.dataset_type_mapping = {
            "sequence": SequenceDataset,
            "structure": StructureDataset
        }
        self.dataset_type_class = self.dataset_type_mapping[self.dataset_type]

        if self.format not in ["cafa5", "pdbch", "json"]:
            raise ValueError(f"Unsupported format: {self.format}")
        
        self._is_loaded = False
       

    def _load_dataset(self) -> None:
        logger.info(f"Loading dataset from {self.path}")
        logger.info(f"Format: {self.format}")
        logger.info(f"Aspect: {self.aspect}")

        if self.format == "cafa5":
            self.dataset = load_cafa5(str(self.path))
        elif self.format == "pdbch":
            self.dataset = load_pdbch(str(self.path))
        elif self.format == "json":
            self.dataset = ProteinDataset()
            self.dataset.load(str(self.path))
        
        logger.info(f"Filtering dataset by aspect: {self.aspect}")
        self.dataset.filter_by_aspect(self.aspect, inplace=True)
        logger.info(f"Transforming labels")
        self.transform_labels()
        if self.report_stats:
            self._log_statistics()

    def download_dataset(self) -> None:
        """
        Download the dataset if it is not already downloaded.
        """
        # TODO: Discuss how to store the datasets. GitHub repository or Zenodo?
        # Supported datasets: 
        # - CAFA5
        # - PDBch + AFch
        # - blastKNN
        logger.info("Downloading dataset from %s", self.path)
        raise NotImplementedError("Downloading datasets is not implemented yet")


    def setup(self, stage: Optional[str] = None) -> None:
        """
        Setup the dataset.
        If the dataset is not already loaded, download it and load it.
        If the dataset is already loaded, return it.
        """
        if self._is_loaded:
            return
        logger.info(f"Setting up dataset from {self.path}")
        logger.info(self.path.absolute())

        if self.path.exists():
            self._load_dataset()
        else:
            self.download_dataset()
            self._load_dataset()
        logger.info(f"Dataset loaded")
        self._is_loaded = True

    
    def transform_labels(self):
        """
        Transform the labels to ids.
        """
        # implement go terms to ids mapping
        self.go_terms_to_ids = {
            go_term: i for i, go_term in enumerate(self.dataset.get_go_terms(self.aspect))
        }
        if self.num_classes is None:
            self.num_classes = len(self.go_terms_to_ids)
        else:
            if self.num_classes != len(self.go_terms_to_ids):
                raise ValueError(f"Number of classes {self.num_classes} does not match number of GO terms {len(self.go_terms_to_ids)}")

        # transform labels 
        self.dataset.transform_labels(self.go_terms_to_ids, one_hot=True)
     
    def save_go_terms_to_ids(self, path: str):
        """
        Save the GO terms to IDs mapping to a file.
        """
        with open(path, "w") as f:
            json.dump(self.go_terms_to_ids, f)

    def train_dataloader(self):
        dataset = self.dataset_type_class(self.dataset, split="train", device=self.device)
        logger.info(f"Processing train dataset")
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=True, 
            collate_fn=dataset.collate_fn, 
            pin_memory=True,
            persistent_workers=True if self.num_workers > 0 else False,
            prefetch_factor=2 if self.num_workers > 0 else None,
        )

    def val_dataloader(self):
        dataset = self.dataset_type_class(self.dataset, split="val", device=self.device)
        logger.info(f"Processing val dataset")
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            collate_fn=dataset.collate_fn,
            pin_memory=True,
            persistent_workers=True if self.num_workers > 0 else False,
            prefetch_factor=2 if self.num_workers > 0 else None,
        )

    def test_dataloader(self):
        dataset = self.dataset_type_class(self.dataset, split="test", device=self.device)
        logger.info(f"Processing test dataset")
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            collate_fn=dataset.collate_fn,
            pin_memory=True,
            persistent_workers=True if self.num_workers > 0 else False,
            prefetch_factor=2 if self.num_workers > 0 else None,
        )

    def get_class_weights(self) -> Dict[str, float]:
        """
        Get the class weights for the dataset.
        """
        return self.dataset.get_class_weights()
    
    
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
            return None
        
        if aspect:
            return len([ann for ann in record.go_annotations if ann.aspect == aspect])
        else:
            return len(record.go_annotations)
        

if __name__ == "__main__":
    dataloader = ProteinDataLoader(format="cafa5", path="data/cafa5", aspect="MFO")

    dataloader.setup()
    sequences = dataloader.get_sequences()
    lengths = [len(seq) for seq in sequences.values()]
    sorted_lengths = sorted(lengths)
    print(sorted_lengths[::-1][:100])

    # print(dataloader.get_total_proteins())
    # print(dataloader.get_number_of_go_terms("P00533"))
    # print(dataloader.get_all_go_terms("P00533"))
    # print(dataloader.get_sequence("P00533"))
    # print(next(iter(dataloader.train_dataloader())))
    # run python -m profuse.data.dataloader