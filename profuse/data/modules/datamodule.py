import torch 
import logging
from pathlib import Path
from typing import Dict, List, Optional, Literal, Union, Sequence
from torch.utils.data import Dataset, DataLoader
from profuse.data.dataset_manager import ProteinDatasetManager, DatasetFormat, OntologyAspect
from profuse.data.modules.base_dataset import SequenceDataset
from profuse.data.modules.loader_defaults import resolve_loader_settings
from sklearn.model_selection import train_test_split

try:
    from pytorch_lightning import LightningDataModule
except ModuleNotFoundError:
    class LightningDataModule:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs) -> None:
            pass

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)

DatasetType = Literal["sequence", "structure"]
DATASET_BY_TYPE: Dict[DatasetType, type] = {
    "sequence": SequenceDataset,
}


def compute_pos_weight_from_records(records: Sequence) -> Optional[torch.Tensor]:
    label_rows = []
    for record in records:
        if record.labels is None:
            continue
        label_rows.append(torch.as_tensor(record.labels, dtype=torch.float32))

    if not label_rows:
        return None

    labels = torch.stack(label_rows)
    if labels.ndim != 2:
        raise ValueError(
            "Expected train labels to be a 2D multi-hot matrix for pos_weight computation."
        )

    num_pos = labels.sum(dim=0)
    num_neg = labels.shape[0] - num_pos
    # ratio = num_neg / num_pos.clamp_min(1.0)
    # weight = torch.log1p(ratio).clamp(min=0.5, max=5.0)

    pos = num_pos.clamp_min(1.0)
    neg = num_neg.clamp_min(1.0)

    ratio = neg / pos

    weight = torch.log1p(ratio)
    weight = weight / weight.median().clamp_min(1e-8)
    weight = weight.pow(2.0) 
    weight = weight.clamp(min=0.5, max=3.0)
    return weight.detach()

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
        support_threshold: Optional[int] = None,
        go_obo_path: Optional[Path] = None,
        label_map_path: Optional[Path] = None,
        exclude_terms: Optional[List[str]] = None,
        exclude_generic: bool = True,
         
        # DataLoader params
        dataset_type: Union[DatasetType, str, Dataset] = "sequence",
        batch_size: int = 16,
        loader_profile: str = "standard",
        num_workers: Optional[int] = None,
        pin_memory: Optional[bool] = None,
        persistent_workers: Optional[bool] = None,
        prefetch_factor: Optional[int] = None,
        shuffle_train: bool = True,
        device: Optional[str] = None,

        # Structure-specific params (forwarded to StructureDataset)
        structure_raw_dir: Optional[str] = None,
        structure_processed_dir: Optional[str] = None,
        structure_build_if_missing: bool = False,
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
            support_threshold: Minimum protein-level support for GO terms to be retained.
            go_obo_path: Path to the GO OBO file for annotation propagation.
            label_map_path: Path to the label map JSON file.

            manager: ProteinDatasetManager instance.
            dataset_type: Type of the dataset.
            batch_size: Batch size.
            loader_profile: Loader preset. Use `low_ram` for heavy residue-level
                precomputed features and `standard` otherwise.
            num_workers: Number of workers. If None, resolved from loader_profile.
            pin_memory: If True, pin memory. If None, resolved from loader_profile.
            persistent_workers: Whether DataLoader workers stay alive across
                epochs. If None, resolved from loader_profile.
            prefetch_factor: Number of prefetched batches per worker. If None,
                resolved from loader_profile.
            shuffle_train: If True, shuffle the training data.
            device: Device to load data onto.
        """
        super().__init__()
        # TODO: support datasets as input directly without manager
        if manager is None:
            logger.info("No ProteinDatasetManager provided, constructing internally...")
            self.mgr = ProteinDatasetManager(
                source=source,
                format=format,
                aspect=aspect,
                dataset_name=dataset_name,
                download_if_missing=download_if_missing,
                transform_labels=transform_labels,
                num_classes=num_classes,
                report_stats=report_stats,
                support_threshold=support_threshold,
                go_obo_path=go_obo_path,
                exclude_terms=exclude_terms,
                exclude_generic=exclude_generic,
            )
        else:
            logger.info("Using provided ProteinDatasetManager.")
            self.mgr = manager

        self.label_map_path = label_map_path
       
        self.dataset_type = dataset_type
        self.batch_size = batch_size
        resolved_loader_cfg = resolve_loader_settings(
            loader_profile=loader_profile,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            prefetch_factor=prefetch_factor,
            accelerator=device,
        )
        self.loader_profile = resolved_loader_cfg["loader_profile"]
        self.num_workers = resolved_loader_cfg["num_workers"]
        self.pin_memory = resolved_loader_cfg["pin_memory"]
        self.persistent_workers = resolved_loader_cfg["persistent_workers"]
        self.prefetch_factor = resolved_loader_cfg["prefetch_factor"]
        self.shuffle_train = shuffle_train
        self.device = device
        self.structure_raw_dir = structure_raw_dir
        self.structure_processed_dir = structure_processed_dir
        self.structure_build_if_missing = structure_build_if_missing
        self._train = self._val = self._test = None
        self.class_weights = None
        self.pos_weight = None


        if isinstance(self.dataset_type, str):
            self.dataset_type = self.dataset_type.lower()
        
        if self.dataset_type not in ["sequence", "structure"]:
            raise ValueError(f"Unsupported dataset type: {self.dataset_type}. Supported: sequence, structure")

    def setup(self, stage: Optional[str] = None) -> None:
        logger.info("Setting up ProteinDataModule...")
        self.mgr.ensure_ready()
        # TODO: save label map if path provided
        if self.label_map_path is not None:
            logger.info(f"Saving label map to {self.label_map_path}...")
            self.mgr.save_go_terms_to_ids(self.label_map_path)
        # TODO: add taking torch datasets as input directly
        if isinstance(self.dataset_type, str):
            logger.info("Dataset type is a string, converting to lowercase...")
            self.dataset_type = self.dataset_type.lower()
        
        if self.dataset_type == "structure":
            from profuse.data.modules.structure_dataset import StructureDataset

            ds_cls = StructureDataset
        else:
            ds_cls = DATASET_BY_TYPE[self.dataset_type]
        logger.info(f"Using dataset class: {ds_cls.__name__} for type: {self.dataset_type}")
        logger.info("Preparing train, val, test datasets...")

        # Build kwargs dict; structure-specific args are only meaningful for StructureDataset
        extra_kwargs = {}
        if self.dataset_type == "structure":
            if self.structure_raw_dir is not None:
                extra_kwargs["raw_dir"] = self.structure_raw_dir
            if self.structure_processed_dir is not None:
                extra_kwargs["processed_dir"] = self.structure_processed_dir
            extra_kwargs["build_if_missing"] = self.structure_build_if_missing

        self._train = ds_cls(self.mgr.get_split_records("train"), device=self.device, **extra_kwargs)
        self._val   = ds_cls(self.mgr.get_split_records("val"), device=self.device, **extra_kwargs)
        self._test  = ds_cls(self.mgr.get_split_records("test"), device=self.device, **extra_kwargs)

        logger.info(f"Datasets - Train: {len(self._train)}, Val: {len(self._val)}, Test: {len(self._test)}")
        if len(self._train) == 0:
            logger.warning("Training dataset is empty!")
        if len(self._val) == 0:
            logger.warning("Validation dataset is empty! Splitting train dataset...")
            train_records , val_records = train_test_split(
                self._train.records,
                test_size=0.1,
                random_state=42,
            )      
            self._train = ds_cls(train_records, device=self.device)
            self._val = ds_cls(val_records, device=self.device)
            logger.info(f"After split - Train: {len(self._train)}, Val: {len(self._val)}")
        if len(self._test) == 0:
            logger.warning("Test dataset is empty!")

        self.class_weights = self.mgr.dataset.get_class_weights() if self.mgr.dataset.has_labels() else None
        self.pos_weight = compute_pos_weight_from_records(self._train.records)
        

    
    def train_dataloader(self) -> DataLoader:
        logger.info("Creating train DataLoader...")
        drop_last = len(self._train) > self.batch_size
        loader_kwargs = dict(
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            shuffle=self.shuffle_train,
            collate_fn=self._train.collate_fn,
            persistent_workers=self.persistent_workers if self.num_workers > 0 else False,
            drop_last=drop_last,
        )
        if self.num_workers > 0 and self.prefetch_factor is not None:
            loader_kwargs["prefetch_factor"] = self.prefetch_factor
        return DataLoader(self._train, **loader_kwargs)

    def val_dataloader(self) -> DataLoader:
        logger.info("Creating val DataLoader...")
        if self._val is None:
            logger.warning("Validation dataset is not set up.")
            return None
        elif len(self._val) == 0:
            logger.warning("Validation dataset is empty.")
            return None
        return DataLoader(
            self._val,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            shuffle=False,
            collate_fn=self._val.collate_fn,
            persistent_workers=self.persistent_workers if self.num_workers > 0 else False,
            **({"prefetch_factor": self.prefetch_factor} if self.num_workers > 0 and self.prefetch_factor is not None else {}),
        )

    def test_dataloader(self) -> DataLoader:
        logger.info("Creating test DataLoader...")
        if self._test is None:
            logger.warning("Test dataset is not set up.")
            return None
        
        elif len(self._test) == 0:
            logger.warning("Test dataset is empty.")
            return None
        
        return DataLoader(
            self._test,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            shuffle=False,
            collate_fn=self._test.collate_fn,
            persistent_workers=self.persistent_workers if self.num_workers > 0 else False,
            **({"prefetch_factor": self.prefetch_factor} if self.num_workers > 0 and self.prefetch_factor is not None else {}),
        )

if __name__ == "__main__":
    # Test direct Hydra config interpolation syntax
    import hydra
    from omegaconf import DictConfig, OmegaConf
    
    # Initialize Hydra to test interpolation
    with hydra.initialize(version_base=None, config_path="../../conf"):
        cfg = hydra.compose(config_name="config", overrides=["dataset=pdb"])
        
        # check if it is correct
        print(f"Dataset config source: {cfg.dataset.source}")
        print(f"This demonstrates that '${{env.paths.benchmarks_dir}}/pdb' resolves correctly!")
        
        manager = ProteinDataModule(
            **cfg.dataset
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
