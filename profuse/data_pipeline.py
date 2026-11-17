"""
Hydra-based data pipeline for profuse dataset creation and splitting.

This module runs a complete pipeline: dataset creation → split creation.

Usage:
    # Run CAFA5 pipeline (create datasets + 3-way split)
    python -m profuse.data_pipeline data_pipeline=cafa5
    
    # Run BLAST-KNN pipeline (create datasets + 2-way split)
    python -m profuse.data_pipeline data_pipeline=blastknn
    
    # Override parameters
    python -m profuse.data_pipeline data_pipeline=cafa5 \
        dataset_creation.filtering.evidence_codes="[EXP,IDA]"
"""

import hydra
from omegaconf import DictConfig, OmegaConf
from pathlib import Path
import logging

from profuse.create_dataset import DatasetCreator
from profuse.create_split import SplitCreator



logger = logging.getLogger(__name__)


def _resolve_pipeline_cfg(cfg: DictConfig) -> DictConfig:
    """
    Normalize composed config for runtime.

    `data_pipeline.yaml` composes the selected pipeline under `cfg.pipeline`,
    while older callers may still pass a flat config. Support both.
    """
    if "pipeline" not in cfg:
        return cfg
    # The pipeline node is a struct without an `output` key; resolve it against the root config
    # (for `${env...}`) into a plain config before adding the top-level output settings.
    resolved = OmegaConf.create(OmegaConf.to_container(cfg.pipeline, resolve=True))
    resolved.output = OmegaConf.to_container(cfg.output, resolve=True) if "output" in cfg else None
    return resolved


def _resolve_split_cfg(cfg: DictConfig) -> DictConfig:
    """Accept flat, legacy nested, and nested-group split configs."""
    if "datasets" in cfg and "split" in cfg:
        return cfg
    if "split_creation" in cfg:
        return cfg.split_creation
    if "split" in cfg and isinstance(cfg.split, DictConfig) and "datasets" in cfg.split:
        return cfg.split
    return cfg


class DataPipeline:
    """End-to-end pipeline for dataset creation and splitting."""
    
    def __init__(self, cfg: DictConfig):
        """
        Initialize pipeline.
        
        Args:
            cfg: Hydra configuration object
        """
        self.cfg = cfg
    
    def run(self):
        """Run the complete pipeline."""
        
        logger.info("\n" + "="*80)
        logger.info(f"RUNNING DATA PIPELINE: {self.cfg.name}")
        logger.info("="*80)
                 
        # Step 1: Create datasets
        if self.cfg.get('run_dataset_creation', True):
            logger.info("\n" + "STEP 1: DATASET CREATION")
            logger.info("="*80)
            
            dataset_creator = DatasetCreator(self.cfg.dataset_creation)
            datasets = dataset_creator.create_datasets()
            
            logger.info(f"Created {len(datasets)} datasets")
        else:
            logger.info("\nSkipping dataset creation")
                
        # Step 2: Create splits
        if self.cfg.get('run_split_creation', True):
            logger.info("\n" + "STEP 2: SPLIT CREATION")
            logger.info("="*80)
            
            # Update split paths based on created datasets
            if self.cfg.get('run_dataset_creation', True):
                self._update_split_paths()
            
            split_creator = SplitCreator(_resolve_split_cfg(self.cfg))
            split_creator.create_split()
            
            logger.info("Split created")
        else:
            logger.info("\nSkipping split creation")
        
        logger.info("\n" + "="*80)
        logger.info(f"DATA PIPELINE COMPLETED: {self.cfg.name}")
        logger.info("="*80)
    
    def _update_split_paths(self):
        """Update split dataset paths based on created datasets."""
        split_cfg = _resolve_split_cfg(self.cfg)
        data_root = Path(self.cfg.output.data_dir)
        
        # Build paths from dataset creation config using dataset_names from split config
        dataset_names = split_cfg.split.dataset_names
        dataset_paths = [str(data_root / "benchmarks" / name / "dataset.json") for name in dataset_names]
        
        # Update split config
        split_cfg.datasets.paths = dataset_paths
        
        logger.info("Updated split paths:")
        for path in dataset_paths:
            logger.info(f"  • {path}")


@hydra.main(version_base="1.1", config_path="conf", config_name="data_pipeline")
def main(cfg: DictConfig):
    """
    Main entry point for data pipeline.
    
    Args:
        cfg: Hydra configuration object
    """
    
    # Print config
    logger.info("\n" + "="*80)
    logger.info("DATA PIPELINE CONFIGURATION")
    logger.info("="*80)
    logger.info(OmegaConf.to_yaml(cfg))
    logger.info("="*80 + "\n")
    
    # Run pipeline
    pipeline_cfg = _resolve_pipeline_cfg(cfg)
    pipeline = DataPipeline(pipeline_cfg)
    pipeline.run()


if __name__ == "__main__":
    from profuse.utils.hydra_plugins import register_experiments_searchpath
    register_experiments_searchpath()
    main()
