"""
Hydra-based split creation module for ProFuSE.

This module creates train/val/test splits from datasets using the new
strategy interface (in-memory ProteinDataset + SplitContext).

Usage:
    # Create 3-way temporal split
    python -m profuse.create_split split_creation=temporal_3way

    # Create 2-way temporal split
    python -m profuse.create_split split_creation=temporal_2way

    # Override parameters
    python -m profuse.create_split split_creation=temporal_3way \
        datasets.paths=[path1,path2,path3] \
        output.dir=my_splits
"""

import logging
from pathlib import Path

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from profuse.data.runtime_split import _build_split_strategy
from profuse.data.split import (
    RandomSplit,
    SequenceSimilaritySplit,
    StructuralSimilaritySplit,
    RunnerConfig,
    run_split_from_paths,
    BaseSplitStrategy,
)

logger = logging.getLogger(__name__)


def _resolve_split_cfg(cfg: DictConfig) -> DictConfig:
    """Accept flat, legacy nested, and nested-group split configs."""
    if "datasets" in cfg and "split" in cfg:
        return cfg
    if "split_creation" in cfg:
        return cfg.split_creation
    if "split" in cfg and isinstance(cfg.split, DictConfig) and "datasets" in cfg.split:
        return cfg.split
    return cfg


class SplitCreator:
    """Create train/val/test splits from datasets (Hydra)."""

    def __init__(self, cfg: DictConfig):
        self.cfg = cfg

        # Keep your previous convention but make it robust:
        # output_dir = <cfg.output.data_dir>/benchmarks/<cfg.split.output_name>
        # (If you prefer cfg.output.dir directly, you can switch easily)
        base = Path(self.cfg.output.data_dir) if "data_dir" in self.cfg.output else Path(self.cfg.output.dir)
        self.output_dir = base / "benchmarks" / self.cfg.split.output_name
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def create_split(self):
        logger.info("=" * 80)
        logger.info(f"Split type: {self.cfg.split.type}")
        logger.info("=" * 80)

        # Instantiate strategy from Hydra config (Hydra-friendly)
        # Example in YAML:
        # strategy:
        #   _target_: profuse.data.splitting.splits.TemporalSplit
        #   val_ratio: 0.1
        #   seed: 42
        if isinstance(self.cfg.split.strategy, DictConfig) and "_target_" in self.cfg.split.strategy:
            strategy: BaseSplitStrategy = instantiate(self.cfg.split.strategy)
        else:
            strategy = _build_split_strategy(self.cfg.split, self.output_dir)

        dataset_paths = [str(Path(p).expanduser()) for p in self.cfg.datasets.paths]
        if not dataset_paths:
            raise ValueError("split_creation.datasets.paths must contain at least one dataset path.")

        split_type = str(self.cfg.split.type)
        similarity_split_types = {"sequence_similarity", "structural_similarity"}
        temporal_split_types = {"temporal", "three_way_temporal", "temporal_similarity_stratified"}
        preserve_test = bool(self.cfg.split.get("preserve_test", False))

        dataset = dataset_paths[0]
        dataset_t1 = dataset_paths[1] if len(dataset_paths) > 1 and split_type in temporal_split_types else None
        dataset_t2 = dataset_paths[2] if len(dataset_paths) > 2 and split_type in {"temporal", "three_way_temporal"} else None

        dataset_similarity = None
        if split_type in similarity_split_types:
            similarity_path = self.cfg.datasets.get("similarity_path")
            if similarity_path:
                dataset_similarity = str(Path(str(similarity_path)).expanduser())
            elif len(dataset_paths) > 1:
                dataset_similarity = dataset_paths[1]

        # Optional structures dir for structural splits / temporal stratified
        structures_dir = None
        if "structures_dir" in self.cfg.datasets and self.cfg.datasets.structures_dir:
            structures_dir = str(self.cfg.datasets.structures_dir)
        elif "structures_dir" in self.cfg.split and self.cfg.split.structures_dir:
            structures_dir = str(self.cfg.split.structures_dir)

        dataset_partition = (
            str(self.cfg.datasets.partition)
            if self.cfg.datasets.get("partition") is not None
            else None
        )
        dataset_similarity_partition = (
            str(self.cfg.datasets.similarity_partition)
            if self.cfg.datasets.get("similarity_partition") is not None
            else None
        )
        if preserve_test:
            if split_type not in {"random", *similarity_split_types}:
                raise ValueError(
                    "preserve_test is currently only supported for random, "
                    "sequence_similarity, and structural_similarity splits."
                )
            if dataset_partition not in (None, "train"):
                raise ValueError("preserve_test requires datasets.partition=train or an omitted partition.")
            if dataset_similarity is not None or dataset_similarity_partition is not None:
                raise ValueError(
                    "preserve_test cannot be combined with datasets.similarity_path, "
                    "an extra similarity dataset path, or datasets.similarity_partition "
                    "because the preserved test split is automatically subsetted against "
                    "the generated train split."
                )
            dataset_partition = "train"
            dataset_similarity = None
            dataset_similarity_partition = None
            if not isinstance(strategy, (RandomSplit, SequenceSimilaritySplit, StructuralSimilaritySplit)):
                raise ValueError(
                    "preserve_test requires a RandomSplit, SequenceSimilaritySplit, "
                    "or StructuralSimilaritySplit strategy."
                )
            strategy.test_ratio = 0.0

        runner_cfg = RunnerConfig(
            dataset=dataset,
            dataset_t1=dataset_t1,
            dataset_t2=dataset_t2,
            dataset_similarity=dataset_similarity,
            dataset_partition=dataset_partition,
            dataset_similarity_partition=dataset_similarity_partition,
            preserve_test=preserve_test,
            output_path=str(self.output_dir),
            structures_dir=structures_dir,
            protein_ids=bool(self.cfg.split.get("protein_ids", True)),
            annotations=bool(self.cfg.split.get("annotations", True)),
            annotation_format=str(self.cfg.split.get("annotation_format", "cafa5")),
            sequences=bool(self.cfg.split.get("sequences", True)),
            go_obo_path=(
                str(self.cfg.datasets.get("go_obo_path"))
                if self.cfg.datasets.get("go_obo_path") is not None
                else None
            ),
            support_threshold=(
                int(self.cfg.datasets.get("support_threshold"))
                if self.cfg.datasets.get("support_threshold") is not None
                else None
            ),
            test_subset_manifest_name=str(self.cfg.split.get("test_subset_manifest_name", "test.csv")),
        )
        # Execute
        result = run_split_from_paths(strategy, runner_cfg)

        logger.info("=" * 80)
        logger.info(f"Split created successfully: {self.output_dir}")
        logger.info(
            f"Sizes: train={len(result.train.records)} "
            f"val={len(result.val.records)} "
            f"test={len(result.test.records)} "
            f"subsets={list(result.test_subsets.keys())}"
        )
        logger.info("=" * 80)


@hydra.main(version_base="1.1", config_path="conf", config_name="create_split")
def main(cfg: DictConfig):
    logger.info("\n" + "=" * 80)
    logger.info("SPLIT CREATION CONFIGURATION")
    logger.info("=" * 80)
    logger.info(OmegaConf.to_yaml(cfg))
    logger.info("=" * 80 + "\n")

    creator = SplitCreator(_resolve_split_cfg(cfg))
    creator.create_split()


if __name__ == "__main__":
    main()
