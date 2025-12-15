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

from profuse.data.split import (
    RunnerConfig,
    run_split_from_paths,
    BaseSplitStrategy,
)

logger = logging.getLogger(__name__)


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
        logger.info(f"Creating split: {self.cfg.split_name}")
        logger.info(f"Split type: {self.cfg.split.type}")
        logger.info("=" * 80)

        # Instantiate strategy from Hydra config (Hydra-friendly)
        # Example in YAML:
        # strategy:
        #   _target_: profuse.data.splitting.splits.TemporalSplit
        #   val_ratio: 0.1
        #   seed: 42
        strategy: BaseSplitStrategy = instantiate(self.cfg.split.strategy)

        # Datasets: accept cfg.datasets.paths as list[str]
        dataset_paths = [Path(p) for p in self.cfg.datasets.paths]
        for p in dataset_paths:
            if not p.exists():
                raise FileNotFoundError(f"Dataset not found: {p}")

        # Map dataset_paths -> RunnerConfig fields
        # - Random / similarity: typically 1 dataset
        # - Temporal 2-way: 2 datasets
        # - Temporal 3-way: 3 datasets
        dataset_path = str(dataset_paths[0])
        dataset_path_t1 = str(dataset_paths[1]) if len(dataset_paths) >= 2 else None
        dataset_path_t2 = str(dataset_paths[2]) if len(dataset_paths) >= 3 else None

        # Optional structures dir for structural splits / temporal stratified
        structures_dir = None
        if "structures_dir" in self.cfg.datasets and self.cfg.datasets.structures_dir:
            structures_dir = str(self.cfg.datasets.structures_dir)
        elif "structures_dir" in self.cfg.split and self.cfg.split.structures_dir:
            structures_dir = str(self.cfg.split.structures_dir)

        runner_cfg = RunnerConfig(
            dataset_path=dataset_path,
            dataset_path_t1=dataset_path_t1,
            dataset_path_t2=dataset_path_t2,
            structures_dir=structures_dir,
            output_path=str(self.output_dir),
            protein_ids=bool(self.cfg.split.protein_ids),
            annotations=bool(self.cfg.split.annotations),
            sequences=bool(self.cfg.split.sequences),
            annotation_format=str(self.cfg.split.annotation_format),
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


@hydra.main(version_base="1.1", config_path="conf", config_name="split")
def main(cfg: DictConfig):
    logger.info("\n" + "=" * 80)
    logger.info("SPLIT CREATION CONFIGURATION")
    logger.info("=" * 80)
    logger.info(OmegaConf.to_yaml(cfg))
    logger.info("=" * 80 + "\n")

    creator = SplitCreator(cfg)
    creator.create_split()


if __name__ == "__main__":
    main()
