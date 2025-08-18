import torch 
from pathlib import Path
from typing import Dict, List, Optional, Literal, Union
from torch.utils.data import Dataset, DataLoader
from profuse.data.dataset import ProteinRecord
from profuse.data.dataset_manager import ProteinDatasetManager, DatasetFormat, OntologyAspect
from profuse.models.schema.inputs import BatchProteinInput
from pytorch_lightning import LightningDataModule
# ======================================
# Lightning-friendly DataModule (thin)
# ======================================

class TorchProteinDataset(Dataset):
    def __init__(self, records: List[ProteinRecord], **kwargs):
        """"
        Dataset for protein datasets.

        Args:
            protein_dataset: The protein dataset.
            split: The split of the dataset.
        """
        self.records = [
            record for record in records
        ]

    def __len__(self):
        return len(self.records)
    
    def __getitem__(self, idx):
        return self.records[idx]


class SequenceDataset(TorchProteinDataset):
    
    def __init__(self, records: List[ProteinRecord], device: str = "cpu", **kwargs):
        super().__init__(records, **kwargs)
        self.device = device

    def __getitem__(self, idx):
        record = self.records[idx]
        return {
            'protein_id': record.uid,
            'sequence': record.sequence,
            'labels': record.labels
        }

    def collate_fn(self, batch: List[Dict]) -> BatchProteinInput:
        labels = torch.tensor([item["labels"] for item in batch], dtype=torch.float32) #, device=self.device)
        return BatchProteinInput(
            protein_ids=[item['protein_id'] for item in batch],
            sequences=[item['sequence'] for item in batch],  # raw strings
            labels=labels
        )

class StructureDataset(TorchProteinDataset):
    def __init__(self, records: List[ProteinRecord], device: str = "cpu", **kwargs):
        super().__init__(records, **kwargs)
        self.device = device
        # TODO: implement structure datasets
        raise NotImplementedError("Structure datasets are not implemented yet")

    def __getitem__(self, idx):
        record = self.records[idx]
        return {
            'protein_id': record.uid,
            'structure': record.structures,
            'labels': record.labels
        }
    
    def collate_fn(self, batch: List[Dict]) -> BatchProteinInput:
        labels = torch.tensor([item["labels"] for item in batch], dtype=torch.float32) #, device=self.device)
        return BatchProteinInput(
            protein_ids=[item['protein_id'] for item in batch],
            structures=[item['structure'] for item in batch],
            labels=labels
        )

DatasetType = Literal["sequence", "structure"]
DATASET_BY_TYPE: Dict[DatasetType, type] = {
    "sequence": SequenceDataset,
    "structure": StructureDataset,
}

class ProteinDataModule(LightningDataModule):
    """A thin wrapper around the manager to provide DataLoaders for training.
    """
    def __init__(
        self,
        # TODO: support datasets as input directly without manager
        # Either pass a ready manager
        manager: Optional[ProteinDatasetManager] = None,
        # or pass params to construct a manager internally
        source: Optional[Path | str] = None,
        format: Optional[DatasetFormat] = None,
        aspect: Optional[OntologyAspect] = None,
        dataset_name: Optional[str] = None,
        download_if_missing: Optional[bool] = None,
        transform_labels: Optional[bool] = None,
        num_classes: Optional[int] = None,
        report_stats: Optional[bool] = None,
         
        # DataLoader params
        dataset_type: Union[DatasetType, str, Dataset] = "sequence",
        batch_size: int = 16,
        num_workers: int = 4,
        pin_memory: bool = True,
        shuffle_train: bool = True,
        device: Optional[str] = None,
    ) -> None:
        """
        Args:
            source: Path to the dataset directory.
            format: Dataset format.
            aspect: GO aspect.
            dataset_name: Name of the dataset.
            download_if_missing: If True, download the dataset if it is not found.
            transform_labels: If True, transform the labels to vectors in aspect label space.
            num_classes: Number of classes.
            report_stats: If True, report statistics about the dataset.
            manager: ProteinDatasetManager instance.
            dataset_type: Type of the dataset.
            batch_size: Batch size.
            num_workers: Number of workers.
            pin_memory: If True, pin memory.
            shuffle_train: If True, shuffle the training data.
        """
        super().__init__()
        # TODO: support datasets as input directly without manager
        if manager is None:
            self.mgr = ProteinDatasetManager(
                source=source,
                format=format,
                aspect=aspect,
                dataset_name=dataset_name,
                download_if_missing=download_if_missing,
                transform_labels=transform_labels,
                num_classes=num_classes,
                report_stats=report_stats,
            )
        else:
            self.mgr = manager
        self.dataset_type = dataset_type
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.shuffle_train = shuffle_train
        self.device = device
        self._train = self._val = self._test = None


        if isinstance(self.dataset_type, str):
            self.dataset_type = self.dataset_type.lower()
        
        if self.dataset_type not in ["sequence", "structure"]:
            raise ValueError(f"Unsupported dataset type: {self.dataset_type}. Supported: sequence, structure")

    def setup(self, stage: Optional[str] = None) -> None:
        self.mgr.ensure_ready()
        # TODO: add taking torch datasets as input directly
        if isinstance(self.dataset_type, str):
            self.dataset_type = self.dataset_type.lower()
        
        ds_cls = DATASET_BY_TYPE[self.dataset_type]
        self._train = ds_cls(self.mgr.get_split_records("train"), device=self.device)
        self._val   = ds_cls(self.mgr.get_split_records("val"), device=self.device)
        self._test  = ds_cls(self.mgr.get_split_records("test"), device=self.device)

        self.class_weights = self.mgr.dataset.get_class_weights()

    
    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self._train, batch_size=self.batch_size, num_workers=self.num_workers,
            pin_memory=self.pin_memory, shuffle=self.shuffle_train, collate_fn=self._train.collate_fn,
            persistent_workers=self.num_workers > 0, prefetch_factor=2 if self.num_workers > 0 else None, 
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self._val, batch_size=self.batch_size, num_workers=self.num_workers,
            pin_memory=self.pin_memory, shuffle=False, collate_fn=self._val.collate_fn,
            persistent_workers=self.num_workers > 0, prefetch_factor=2 if self.num_workers > 0 else None,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self._test, batch_size=self.batch_size, num_workers=self.num_workers,
            pin_memory=self.pin_memory, shuffle=False, collate_fn=self._test.collate_fn,
            persistent_workers=self.num_workers > 0, prefetch_factor=2 if self.num_workers > 0 else None,
        )

if __name__ == "__main__":
    # Test direct Hydra config interpolation syntax
    import hydra
    from omegaconf import DictConfig, OmegaConf
    
    # Initialize Hydra to test interpolation
    with hydra.initialize(version_base=None, config_path="../../conf"):
        cfg = hydra.compose(config_name="config", overrides=["dataset=cafa5"])
        
        # check if it is correct
        print(f"Dataset config source: {cfg.dataset.source}")
        print(f"This demonstrates that '${{env.paths.benchmarks_dir}}/cafa5' resolves correctly!")
        
        manager = ProteinDataModule(
            manager=ProteinDatasetManager(
                source=cfg.dataset.source,
                format="cafa5",
                aspect="MFO",
            )
        )
    manager.setup()
    train_loader = manager.train_dataloader()
    for batch in train_loader:
        print(batch)
        break
    val_loader = manager.val_dataloader()
    for batch in val_loader:
        print(batch)
        break
    test_loader = manager.test_dataloader()
    for batch in test_loader:
        print(batch)
        break

# =============================
# Example wiring in evaluator
# =============================
# from cafaeval.graph import GroundTruth, propagate
# from profuse.evaluation.ontology import GOOntology
#
# def build_ground_truth_from_manager(mgr: ProteinDatasetManager, ont: GOOntology, split: str = "test"):
#     gts: Dict[str, GroundTruth] = {}
#     ids, labels = mgr.get_ids_and_labels(split)
#     id_map = {pid: i for i, pid in enumerate(ids)}
#     for aspect, graph in ont.graphs.items():
#         # labels already in this aspect's label space if manager filtered by `aspect`
#         mat = labels.numpy().astype(bool)
#         # Optionally propagate
#         # propagate(mat, graph, graph.order, mode="max")
#         gts[aspect] = GroundTruth(id_map, mat, aspect)
#     return gts
