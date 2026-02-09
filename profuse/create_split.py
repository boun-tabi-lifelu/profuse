"""
Hydra-based split creation module for ProFuSE.

This module creates train/val/test splits from existing datasets.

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

import hydra
from omegaconf import DictConfig, OmegaConf
from pathlib import Path
import logging

from profuse.data.split import TemporalSplit, ThreeWayTemporalSplit, RandomSplit

# Register experiments/configs searchpath for Hydra
from profuse.utils.hydra_plugins import register_experiments_searchpath
register_experiments_searchpath()

logger = logging.getLogger(__name__)


class SplitCreator:
    """Create train/val/test splits from datasets."""
    
    def __init__(self, cfg: DictConfig):
        """
        Initialize split creator.
        
        Args:
            cfg: Hydra configuration object
        """
        self.cfg = cfg
        self.output_dir = Path(self.cfg.output.data_dir) / "benchmarks" / self.cfg.split.output_name
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def create_split(self):
        """Create split based on configuration."""
        
        logger.info("="*80)
        logger.info(f"Creating split: {self.cfg.split_name}")
        logger.info(f"Type: {self.cfg.split.type}")
        logger.info(f"Strategy: {self.cfg.split.strategy}")
        logger.info("="*80)
        
        if self.cfg.split.type == "temporal":
            self._create_temporal_split()
        elif self.cfg.split.type == "random":
            self._create_random_split()
        elif self.cfg.split.type == "sequence_similarity":
            self._create_sequence_similarity_split()
        elif self.cfg.split.type == "structural_similarity":
            self._create_structural_similarity_split()
        elif self.cfg.split.type == "species":
            self._create_species_split()
        else:
            raise ValueError(f"Unknown split type: {self.cfg.split.type}")
        
        logger.info("="*80)
        logger.info(f"Split created successfully: {self.output_dir}")
        logger.info("="*80)
    
    def _create_temporal_split(self):
        """Create temporal split."""
        
        dataset_paths = [Path(p) for p in self.cfg.datasets.paths]
        
        # Validate paths exist
        for path in dataset_paths:
            if not path.exists():
                raise FileNotFoundError(f"Dataset not found: {path}")
        
        logger.info(f"Dataset paths:")
        for i, path in enumerate(dataset_paths):
            logger.info(f"  {i+1}. {path}")
        
        if self.cfg.split.strategy == "two_way":
            if len(dataset_paths) != 2:
                raise ValueError(f"Two-way split requires 2 datasets, got {len(dataset_paths)}")
            
            logger.info("Creating 2-way temporal split (train/test)...")
            
            split = TemporalSplit(
                dataset_path=str(dataset_paths[0]),
                dataset_path_2=str(dataset_paths[1]),
                output_path=str(self.output_dir)
            )
            
        elif self.cfg.split.strategy == "three_way":
            if len(dataset_paths) != 3:
                raise ValueError(f"Three-way split requires 3 datasets, got {len(dataset_paths)}")
            
            logger.info("Creating 3-way temporal split (train/val/test)...")
            
            split = ThreeWayTemporalSplit(
                dataset_path_1=str(dataset_paths[0]),
                dataset_path_2=str(dataset_paths[1]),
                dataset_path_3=str(dataset_paths[2]),
                output_path=str(self.output_dir)
            )
        else:
            raise ValueError(f"Unknown strategy: {self.cfg.split.strategy}")
        
        # Perform split and save
        logger.info("Performing split and saving outputs...")
        split.split_and_save(
            protein_ids=self.cfg.split.protein_ids,
            annotations=self.cfg.split.annotations,
            annotation_format=self.cfg.split.annotation_format,
            sequences=self.cfg.split.sequences
        )
    
    def _create_random_split(self):
        """Create random split."""
        
        dataset_paths = [Path(p) for p in self.cfg.datasets.paths]
        
        # Random split only needs one dataset
        if len(dataset_paths) != 1:
            raise ValueError(f"Random split requires exactly 1 dataset, got {len(dataset_paths)}")
        
        dataset_path = dataset_paths[0]
        
        # Validate path exists
        if not dataset_path.exists():
            raise FileNotFoundError(f"Dataset not found: {dataset_path}")
        
        logger.info(f"Dataset path: {dataset_path}")
        
        # Get split parameters from config
        test_ratio = self.cfg.split.get('test_ratio', 0.1)
        val_ratio = self.cfg.split.get('val_ratio', 0.1)
        seed = self.cfg.split.get('seed', 42)
        
        logger.info(f"Creating random split (test_ratio={test_ratio}, val_ratio={val_ratio}, seed={seed})...")
        
        split = RandomSplit(
            dataset_path=str(dataset_path),
            output_path=str(self.output_dir),
            test_ratio=test_ratio,
            val_ratio=val_ratio,
            seed=seed
        )
        
        # Perform split and save
        logger.info("Performing split and saving outputs...")
        split.split_and_save(
            protein_ids=self.cfg.split.protein_ids,
            annotations=self.cfg.split.annotations,
            annotation_format=self.cfg.split.annotation_format,
            sequences=self.cfg.split.sequences
        )
    
    def _create_sequence_similarity_split(self):
        """Create sequence similarity split - TODO: Implement."""
        logger.warning("Sequence similarity split not yet implemented")
    
    def _create_structural_similarity_split(self):
        """Create structural similarity split - TODO: Implement."""
        logger.warning("Structural similarity split not yet implemented")
    
    def _create_species_split(self):
        """Create species-based split - TODO: Implement."""
        logger.warning("Species-based split not yet implemented")
    


@hydra.main(version_base="1.1", config_path="conf", config_name="create_split")
def main(cfg: DictConfig):
    """
    Main entry point for split creation.
    
    Args:
        cfg: Hydra configuration object
    """
    
    # Print config
    logger.info("\n" + "="*80)
    logger.info("SPLIT CREATION CONFIGURATION")
    logger.info("="*80)
    logger.info(OmegaConf.to_yaml(cfg))
    logger.info("="*80 + "\n")
    
    # Create split
    creator = SplitCreator(cfg)
    creator.create_split()


if __name__ == "__main__":
    main()
