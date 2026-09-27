import json
import torch 
import logging
from pathlib import Path
from typing import Dict, List, Optional, Literal, Union
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from profuse.data.dataset_manager import ProteinDatasetManager, DatasetFormat, OntologyAspect
from profuse.data.modules.base_dataset import SequenceDataset
from profuse.data.modules.loader_defaults import resolve_loader_settings
from profuse.data.modules.offset_sampler import OffsetAwareBatchSampler
from profuse.data.modules.prebatched_dataset import PrebatchedProteinDataset
from profuse.data.modules.shard_sampler import ShardAwareBatchSampler
from profuse.data.modules.structure_dataset import StructureDataset
from profuse.models.losses.weighting import compute_pos_weight_from_records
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


class _CollateWithFeaturiser:
    def __init__(
        self,
        dataset,
        input_featuriser: Optional[nn.Module],
        enabled: bool,
    ) -> None:
        self.dataset = dataset
        self.input_featuriser = input_featuriser
        self.enabled = bool(enabled)

    def __call__(self, batch):
        protein_batch = self.dataset.collate_fn(batch)
        if self.enabled and self.input_featuriser is not None:
            protein_batch = self.input_featuriser(protein_batch)
        return protein_batch


class _CollateWithFeaturiser:
    def __init__(
        self,
        dataset,
        input_featuriser: Optional[nn.Module],
        enabled: bool,
    ) -> None:
        self.dataset = dataset
        self.input_featuriser = input_featuriser
        self.enabled = bool(enabled)

    def __call__(self, batch):
        protein_batch = self.dataset.collate_fn(batch)
        if self.enabled and self.input_featuriser is not None:
            protein_batch = self.input_featuriser(protein_batch)
        return protein_batch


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
        input_featuriser: Optional[nn.Module] = None,
        featurize_in_dataloader: bool = False,
        shuffle_train: bool = True,
        device: Optional[str] = None,
        prebatched_cache_dir: Optional[str] = None,
        offset_sampler_index_path: Optional[str] = None,
        offset_sampler_chunk_size: int = 4096,
        offset_sampler_shuffle_chunks: bool = True,
        offset_sampler_shuffle_within_chunks: bool = False,
        offset_sampler_drop_missing: bool = False,
        offset_sampler_seed: int = 42,
        shard_sampler_index_path: Optional[str] = None,
        shard_sampler_shuffle_shards: bool = True,
        shard_sampler_shuffle_within_shard: bool = True,
        shard_sampler_seed: int = 42,

        # Structure-specific params (forwarded to StructureDataset)
        structure_raw_dir: Optional[str] = None,
        structure_processed_dir: Optional[str] = None,
        structure_build_if_missing: bool = False,
        structure_max_sequence_length: Optional[int] = 1022,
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
            prebatched_cache_dir: Directory containing serialized ready-to-use
                BatchProteinInput objects. If set, normal dataset collation is
                bypassed and each DataLoader item is one cached batch.
            offset_sampler_index_path: Optional residue memmap index JSON used
                to batch training ids by physical embedding offset.
            offset_sampler_chunk_size: Number of offset-sorted examples per
                locality chunk before chunk-level shuffling.
            offset_sampler_shuffle_chunks: If True, shuffle locality chunks each
                epoch.
            offset_sampler_shuffle_within_chunks: If True, shuffle examples
                inside each locality chunk. This improves stochasticity but
                weakens read locality.
            offset_sampler_drop_missing: If True, drop records absent from the
                residue memmap index before constructing train, val, and test
                datasets.
            shard_sampler_index_path: Optional ResidueShardStore index JSON used
                to batch training ids by shard.
            shard_sampler_shuffle_shards: If True, shuffle shard order each epoch.
            shard_sampler_shuffle_within_shard: If True, shuffle examples inside
                each shard before batching.
            structure_max_sequence_length: Maximum number of residues retained
                when building structure graphs. Defaults to the ESM-1b limit of
                1022; set to None to disable truncation.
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
        self.input_featuriser = input_featuriser
        self.featurize_in_dataloader = bool(featurize_in_dataloader)
        self.shuffle_train = shuffle_train
        self.device = device
        self.prebatched_cache_dir = prebatched_cache_dir
        self.offset_sampler_index_path = offset_sampler_index_path
        self.offset_sampler_chunk_size = offset_sampler_chunk_size
        self.offset_sampler_shuffle_chunks = offset_sampler_shuffle_chunks
        self.offset_sampler_shuffle_within_chunks = offset_sampler_shuffle_within_chunks
        self.offset_sampler_drop_missing = bool(offset_sampler_drop_missing)
        self.offset_sampler_seed = offset_sampler_seed
        self.shard_sampler_index_path = shard_sampler_index_path
        self.shard_sampler_shuffle_shards = shard_sampler_shuffle_shards
        self.shard_sampler_shuffle_within_shard = shard_sampler_shuffle_within_shard
        self.shard_sampler_seed = shard_sampler_seed
        self.structure_raw_dir = structure_raw_dir
        self.structure_processed_dir = structure_processed_dir
        self.structure_build_if_missing = structure_build_if_missing
        self.structure_max_sequence_length = structure_max_sequence_length
        self._train = self._val = self._test = None
        self.class_weights = None
        self.pos_weight = None


        if isinstance(self.dataset_type, str):
            self.dataset_type = self.dataset_type.lower()
        
        if self.dataset_type not in ["sequence", "structure"]:
            raise ValueError(f"Unsupported dataset type: {self.dataset_type}. Supported: sequence, structure")

    def _collate_fn(self, dataset):
        return _CollateWithFeaturiser(
            dataset=dataset,
            input_featuriser=self.input_featuriser,
            enabled=self.featurize_in_dataloader,
        )

    def setup(self, stage: Optional[str] = None) -> None:
        logger.info("Setting up ProteinDataModule...")
        if self.prebatched_cache_dir is not None:
            logger.info("Using prebatched cache: %s", self.prebatched_cache_dir)
            self._train = PrebatchedProteinDataset(self.prebatched_cache_dir, "train")
            self._val = PrebatchedProteinDataset(self.prebatched_cache_dir, "val")
            self._test = PrebatchedProteinDataset(self.prebatched_cache_dir, "test")
            return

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
            extra_kwargs["max_sequence_length"] = self.structure_max_sequence_length

        self._train = ds_cls(self.mgr.get_split_records("train"), device=self.device, **extra_kwargs)
        self._val   = ds_cls(self.mgr.get_split_records("val"), device=self.device, **extra_kwargs)
        self._test  = ds_cls(self.mgr.get_split_records("test"), device=self.device, **extra_kwargs)

        if self.offset_sampler_index_path is not None and self.offset_sampler_drop_missing:
            index_path = Path(self.offset_sampler_index_path)
            with index_path.open("r", encoding="utf-8") as handle:
                meta = json.load(handle)
            raw_index = meta.get("index", meta)
            indexed_ids = {str(pid) for pid in raw_index}
            for split_name, dataset in (("train", self._train), ("val", self._val), ("test", self._test)):
                before = len(dataset.records)
                dataset.records = [
                    record
                    for record in dataset.records
                    if str(getattr(record, "uid", "")) in indexed_ids
                ]
                removed = before - len(dataset.records)
                if removed:
                    logger.warning(
                        "Dropped %d %s records missing from residue memmap index %s.",
                        removed,
                        split_name,
                        index_path,
                    )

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
        if self.prebatched_cache_dir is not None:
            return DataLoader(
                self._train,
                batch_size=None,
                num_workers=self.num_workers,
                pin_memory=self.pin_memory,
                shuffle=self.shuffle_train,
                persistent_workers=self.persistent_workers if self.num_workers > 0 else False,
                **({"prefetch_factor": self.prefetch_factor} if self.num_workers > 0 and self.prefetch_factor is not None else {}),
            )

        drop_last = len(self._train) > self.batch_size
        if self.shard_sampler_index_path is not None:
            protein_ids = [
                getattr(record, "uid", None)
                for record in getattr(self._train, "records", [])
            ]
            if any(pid is None for pid in protein_ids):
                raise ValueError(
                    "shard_sampler_index_path requires training records with a 'uid' field."
                )
            batch_sampler = ShardAwareBatchSampler(
                protein_ids=protein_ids,
                index_path=self.shard_sampler_index_path,
                batch_size=self.batch_size,
                drop_last=drop_last,
                shuffle_shards=self.shard_sampler_shuffle_shards and self.shuffle_train,
                shuffle_within_shard=self.shard_sampler_shuffle_within_shard,
                seed=self.shard_sampler_seed,
            )
            loader_kwargs = dict(
                batch_sampler=batch_sampler,
                num_workers=self.num_workers,
                pin_memory=self.pin_memory,
                collate_fn=self._collate_fn(self._train),
                persistent_workers=self.persistent_workers if self.num_workers > 0 else False,
            )
            if self.num_workers > 0 and self.prefetch_factor is not None:
                loader_kwargs["prefetch_factor"] = self.prefetch_factor
            return DataLoader(self._train, **loader_kwargs)

        if self.offset_sampler_index_path is not None:
            protein_ids = [
                getattr(record, "uid", None)
                for record in getattr(self._train, "records", [])
            ]
            if any(pid is None for pid in protein_ids):
                raise ValueError(
                    "offset_sampler_index_path requires training records with a 'uid' field."
                )
            batch_sampler = OffsetAwareBatchSampler(
                protein_ids=protein_ids,
                index_path=self.offset_sampler_index_path,
                batch_size=self.batch_size,
                chunk_size=self.offset_sampler_chunk_size,
                drop_last=drop_last,
                shuffle_chunks=self.offset_sampler_shuffle_chunks and self.shuffle_train,
                shuffle_within_chunks=self.offset_sampler_shuffle_within_chunks,
                seed=self.offset_sampler_seed,
            )
            loader_kwargs = dict(
                batch_sampler=batch_sampler,
                num_workers=self.num_workers,
                pin_memory=self.pin_memory,
                collate_fn=self._collate_fn(self._train),
                persistent_workers=self.persistent_workers if self.num_workers > 0 else False,
            )
            if self.num_workers > 0 and self.prefetch_factor is not None:
                loader_kwargs["prefetch_factor"] = self.prefetch_factor
            return DataLoader(self._train, **loader_kwargs)

        loader_kwargs = dict(
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            shuffle=self.shuffle_train,
            collate_fn=self._collate_fn(self._train),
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
        if self.prebatched_cache_dir is not None:
            return DataLoader(
                self._val,
                batch_size=None,
                num_workers=self.num_workers,
                pin_memory=self.pin_memory,
                shuffle=False,
                persistent_workers=self.persistent_workers if self.num_workers > 0 else False,
                **({"prefetch_factor": self.prefetch_factor} if self.num_workers > 0 and self.prefetch_factor is not None else {}),
            )
        return DataLoader(
            self._val,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            shuffle=False,
            collate_fn=self._collate_fn(self._val),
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
        if self.prebatched_cache_dir is not None:
            return DataLoader(
                self._test,
                batch_size=None,
                num_workers=self.num_workers,
                pin_memory=self.pin_memory,
                shuffle=False,
                persistent_workers=self.persistent_workers if self.num_workers > 0 else False,
                **({"prefetch_factor": self.prefetch_factor} if self.num_workers > 0 and self.prefetch_factor is not None else {}),
            )
        
        return DataLoader(
            self._test,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            shuffle=False,
            collate_fn=self._collate_fn(self._test),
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
