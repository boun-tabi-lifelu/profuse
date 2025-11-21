"""
Hydra-based dataset creation module for ProFuSE.

This module provides a unified interface for creating datasets using Hydra configuration.
It supports various dataset types including CAFA5, BLAST-KNN, and custom datasets.

Usage:
    # Create CAFA5 dataset
    python -m profuse.create_dataset dataset_creation=cafa5
    
    # Create BLAST-KNN dataset
    python -m profuse.create_dataset dataset_creation=blast_knn
    
    # Override specific parameters
    python -m profuse.create_dataset dataset_creation=cafa5 \
        processing.max_workers=16 \
        datasets[0].goa_version=2023-01-01
    
    # Multi-run for parameter sweeps
    python -m profuse.create_dataset dataset_creation=cafa5 \
        --multirun \
        filtering.evidence_codes="[EXP,IDA],[EXP,IDA,IPI]"
"""

import hydra
from omegaconf import DictConfig, OmegaConf
from pathlib import Path
import logging
from typing import List, Optional, Dict
import click

from profuse.data.dataset import ProteinDataset
from profuse.data.downloaders import (
    GOADownloader,
    UniProtDownloader,
    GODownloader,
    UniProtCurrentFastaDownloader,
    UniProtRestAPIDownloader
)
from profuse.data.benchmarks.downloader import BenchmarkDownloader
from profuse.data.split import TemporalSplit, ThreeWayTemporalSplit
from profuse.data.io.cafa5 import load_cafa_fasta

logger = logging.getLogger(__name__)


class DatasetCreator:
    """Unified dataset creation from Hydra config."""
    
    def __init__(self, cfg: DictConfig):
        """
        Initialize dataset creator.
        
        Args:
            cfg: Hydra configuration object
        """
        self.cfg = cfg
        self.output_dir = Path(cfg.output.data_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize downloaders
        self.goa_downloader = GOADownloader(self.output_dir / "raw" / "goa")
        self.uniprot_downloader = UniProtDownloader(self.output_dir / "raw" / "uniprot")
        self.go_downloader = GODownloader(self.output_dir / "raw" / "go")
        self.uniprot_fasta_downloader = UniProtCurrentFastaDownloader(self.output_dir / "raw" / "uniprot")
        self.uniprot_rest_downloader = UniProtRestAPIDownloader()
        self.benchmark_downloader = BenchmarkDownloader(self.output_dir / "benchmarks")
        
    def create_datasets(self) -> List[ProteinDataset]:
        """
        Create all datasets specified in config.
        
        Returns:
            List of created ProteinDataset objects
        """
        
        logger.info("="*80)
        logger.info(f"Creating dataset: {self.cfg.name}")
        logger.info(f"Description: {self.cfg.description}")
        logger.info(f"Type: {self.cfg.dataset_type}")
        logger.info("="*80)
        
        # Step 1: Download required data
        self._download_sources()
        
        # Step 2: Create individual datasets
        datasets = []
        for i, dataset_cfg in enumerate(self.cfg.datasets):
            logger.info(f"\n{'='*60}")
            logger.info(f"Creating dataset {i+1}/{len(self.cfg.datasets)}: {dataset_cfg.name}")
            logger.info(f"{'='*60}")
            
            dataset = self._create_single_dataset(dataset_cfg)
            datasets.append(dataset)
            
        # Step 3: Create splits if enabled
        if self.cfg.split.enabled:
            self._create_splits(datasets)
        
        # Step 4: Save statistics
        if self.cfg.output.save_statistics:
            self._save_statistics(datasets)
        
        logger.info("\n" + "="*80)
        logger.info(f"✅ Successfully created {len(datasets)} dataset(s)")
        logger.info("="*80)
        
        return datasets
    
    def _download_sources(self):
        """Download all required data sources."""
        
        logger.info("\nDownloading data sources...")
        
        # Download UniProt
        if self.cfg.sources.get('uniprot', {}).get('enabled', False):
            logger.info("  • UniProt sequences and annotations")
            try:
                self.uniprot_downloader.download()
            except Exception as e:
                logger.warning(f" Could not download UniProt: {e}")
        # Download GOA
        if self.cfg.sources.get('goa', {}).get('enabled', False):
            for version in self.cfg.sources.goa.versions:
                logger.info(f"  • GOA version: {version}")
                try:
                    # GOA download is handled by the downloader
                    # This will be called during dataset creation
                    pass
                except Exception as e:
                    logger.warning(f" Could not verify GOA {version}: {e}")
        
        # Download CAFA5 benchmark if enabled
        if self.cfg.sources.get('cafa5', {}).get('enabled', False):
            logger.info("  • CAFA5 benchmark dataset")
            try:
                cafa5_dir = self.benchmark_downloader.download('cafa5')
                logger.info(f"    ✅ CAFA5 benchmark available at: {cafa5_dir}")
            except Exception as e:
                logger.warning(f"    ⚠️  Could not download CAFA5 benchmark: {e}")
        
        # Handle sequence sources
        if 'seq_sources' in self.cfg.sources:
            seq_sources = self.cfg.sources.seq_sources
            
            # Normalize source names (handle both hyphen and underscore)
            normalized_sources = [s.replace('-', '_').lower() for s in seq_sources]
            
            # Download current UniProt/SwissProt
            if 'current_swissprot' in normalized_sources or 'current_uniprot' in normalized_sources:
                logger.info("  • Current UniProt/SwissProt sequences")
                try:
                    self.uniprot_fasta_downloader.download()
                except Exception as e:
                    logger.warning(f"    ⚠️  Could not download UniProt: {e}")
            
            # CAFA5 sequences (part of benchmark)
            if 'cafa5' in normalized_sources:
                logger.info("  • CAFA5 sequences (from benchmark)")
    
    def _create_single_dataset(self, dataset_cfg: DictConfig) -> ProteinDataset:
        """
        Create a single dataset from config.
        
        Args:
            dataset_cfg: Configuration for this specific dataset
            
        Returns:
            Created ProteinDataset
        """
        
        logger.info(f"Loading GOA version: {dataset_cfg.goa_version}")
        
        # Prepare parameters
        evidence_codes = list(self.cfg.filtering.evidence_codes)
        logger.info(f"Evidence codes: {', '.join(evidence_codes)}")
        
        # Use the CLI-style dataset creation
        # This integrates with existing ProFuSE functionality
        from profuse.data.utils import get_data_root
        data_root = get_data_root()
        
        # Parse GOA for this version
        goa_dataset = self.goa_downloader.parse_goa(
            goa_version=dataset_cfg.goa_version,
            evidence_codes=evidence_codes
        )
        
        logger.info(f"Initial GOA dataset: {len(goa_dataset.records)} proteins")
        
        # If CAFA5 is enabled, filter using CAFA5 benchmark (like CLI does)
        if self.cfg.sources.get('cafa5', {}).get('enabled', False):
            logger.info("Filtering by CAFA5 benchmark...")
            
            # Map GOA version to CAFA5 split
            cafa5_split_map = {
                "2022-11-17": "train",
                "2023-07-12": "valid",
                "2023-12-04": "test"
            }
            
            split = cafa5_split_map.get(dataset_cfg.goa_version)
            if split:
                cafa5_fasta = data_root / "benchmarks" / "cafa5" / f"{split}_sequences.fasta"
                goa_dataset = self.goa_downloader.filter_cafa5(
                    goa_dataset=goa_dataset,
                    cafa5_fasta_path=cafa5_fasta,
                    goa_version=dataset_cfg.goa_version,
                    evidence_codes=evidence_codes
                )
                logger.info(f"  After CAFA5 filtering: {len(goa_dataset.records)} proteins")
            else:
                logger.warning(f"  ⚠️  No CAFA5 split mapping for GOA {dataset_cfg.goa_version}")
        
        # Handle additional sequence sources (if not using CAFA5)
        elif 'seq_sources' in self.cfg.sources:
            seq_sources = self.cfg.sources.seq_sources
            # Normalize source names (handle both hyphen and underscore)
            normalized_sources = [s.replace('-', '_').lower() for s in seq_sources] if seq_sources else []
            
            # Add current UniProt/SwissProt sequences
            if 'current_swissprot' in normalized_sources or 'current_uniprot' in normalized_sources:
                logger.info("Adding current UniProt/SwissProt sequences...")
                goa_dataset = self._add_uniprot_sequences(goa_dataset)
            
            # Add CAFA5 sequences
            if 'cafa5' in normalized_sources:
                logger.info("Adding CAFA5 sequences...")
                goa_dataset = self._add_cafa5_sequences(goa_dataset, dataset_cfg.goa_version)
        
        # Filter sequences
        if 'sequence' in self.cfg.filtering:
            goa_dataset = self._filter_sequences(goa_dataset)
        
        # Quality control
        if self.cfg.quality_control.check_sequence_completeness:
            goa_dataset = self._ensure_sequence_completeness(goa_dataset)
        
        if self.cfg.quality_control.remove_duplicates:
            goa_dataset = self._remove_duplicates(goa_dataset)
        
        # Save dataset
        output_path = self.output_dir / dataset_cfg.name
        output_path.mkdir(parents=True, exist_ok=True)
        
        dataset_file = output_path / "dataset.json"
        goa_dataset.save(dataset_file)
        
        logger.info(f"✅ Saved to: {dataset_file}")
        logger.info(f"   Final dataset: {len(goa_dataset.records)} proteins")
        
        # Save metadata if enabled
        if self.cfg.output.save_metadata:
            self._save_metadata(output_path, dataset_cfg)
        
        return goa_dataset
    
    def _add_cafa5_sequences(self, dataset: ProteinDataset, goa_version: str) -> ProteinDataset:
        """Add CAFA5 sequences to dataset."""
        
        from profuse.data.utils import get_data_root
        data_root = get_data_root()
        
        # Map GOA version to CAFA5 file
        cafa5_files = {
            "2022-11-17": "cafa5_train_sequences.fasta",
            "2023-07-12": "cafa5_valid_sequences.fasta", 
            "2023-12-04": "cafa5_test_sequences.fasta"
        }
        
        if goa_version in cafa5_files:
            cafa5_path = data_root / "downloads" / "cafa5" / cafa5_files[goa_version]
            
            if cafa5_path.exists():
                logger.info(f"  Loading CAFA5 sequences from: {cafa5_path}")
                cafa5_sequences = load_cafa_fasta(cafa5_path)
                
                # Add sequences to dataset
                added = 0
                for uid, record in dataset.records.items():
                    if uid in cafa5_sequences and not record.sequence:
                        record.sequence = cafa5_sequences[uid].sequence
                        added += 1
                
                logger.info(f"  ✅ Added {added} sequences from CAFA5")
        
        return dataset
    
    def _add_uniprot_sequences(self, dataset: ProteinDataset) -> ProteinDataset:
        """Add current UniProt/SwissProt sequences to dataset."""
        
        from profuse.data.utils import get_data_root
        data_root = get_data_root()
        
        # Path to current UniProt FASTA
        uniprot_fasta = data_root / "downloads" / "uniprot" / "uniprot_sprot.fasta"
        
        if uniprot_fasta.exists():
            logger.info(f"  Loading UniProt sequences from: {uniprot_fasta}")
            
            # Parse FASTA file
            from Bio import SeqIO
            uniprot_sequences = {}
            for record in SeqIO.parse(str(uniprot_fasta), "fasta"):
                # Extract UniProt ID from header (e.g., sp|P12345|PROTEIN_NAME)
                uniprot_id = record.id.split('|')[1] if '|' in record.id else record.id
                uniprot_sequences[uniprot_id] = str(record.seq)
            
            # Add sequences to dataset
            added = 0
            for uid, record in dataset.records.items():
                if uid in uniprot_sequences and not record.sequence:
                    record.sequence = uniprot_sequences[uid]
                    added += 1
            
            logger.info(f"  ✅ Added {added} sequences from UniProt")
        else:
            logger.warning(f"  ⚠️  UniProt FASTA not found: {uniprot_fasta}")
        
        return dataset
    
    def _filter_sequences(self, dataset: ProteinDataset) -> ProteinDataset:
        """Filter by sequence properties."""
        
        cfg = self.cfg.filtering.sequence
        min_len = cfg.get('min_length', 0)
        max_len = cfg.get('max_length', float('inf'))
        
        logger.info(f"Filtering sequences: {min_len} ≤ length ≤ {max_len}")
        
        before = len(dataset.records)
        filtered_records = {}
        
        for uid, record in dataset.records.items():
            if record.sequence:
                seq_len = len(record.sequence)
                if min_len <= seq_len <= max_len:
                    filtered_records[uid] = record
        
        dataset.records = filtered_records
        after = len(dataset.records)
        
        logger.info(f"  Filtered: {before} → {after} proteins ({before - after} removed)")
        
        return dataset
    
    def _ensure_sequence_completeness(self, dataset: ProteinDataset) -> ProteinDataset:
        """Ensure all proteins have sequences."""
        
        logger.info("Checking sequence completeness...")
        
        missing = [uid for uid, rec in dataset.records.items() if not rec.sequence]
        
        if missing:
            logger.warning(f"  ⚠️  {len(missing)} proteins without sequences")
            logger.info("  Removing proteins without sequences...")
            
            dataset.records = {
                uid: rec for uid, rec in dataset.records.items()
                if rec.sequence
            }
            
            logger.info(f"  ✅ Removed {len(missing)} proteins")
        else:
            logger.info("  ✅ All proteins have sequences")
        
        return dataset
    
    def _remove_duplicates(self, dataset: ProteinDataset) -> ProteinDataset:
        """Remove duplicate annotations."""
        
        logger.info("Removing duplicate annotations...")
        
        total_removed = 0
        for record in dataset.records.values():
            before = len(record.go_annotations)
            
            # Deduplicate based on (term_id, aspect, evidence_codes)
            unique_annotations = []
            seen = set()
            
            for ann in record.go_annotations:
                # Convert evidence_code list to tuple for hashing
                ev_tuple = tuple(sorted(ann.evidence_code)) if ann.evidence_code else ()
                key = (ann.term_id, ann.aspect, ev_tuple)
                
                if key not in seen:
                    unique_annotations.append(ann)
                    seen.add(key)
            
            record.go_annotations = unique_annotations
            removed = before - len(unique_annotations)
            total_removed += removed
        
        if total_removed > 0:
            logger.info(f"  ✅ Removed {total_removed} duplicate annotations")
        else:
            logger.info("  ✅ No duplicates found")
        
        return dataset
    
    def _create_splits(self, datasets: List[ProteinDataset]):
        """Create train/val/test splits based on config."""
        
        split_type = self.cfg.split.type
        logger.info(f"\n{'='*60}")
        logger.info(f"Creating {split_type} split...")
        logger.info(f"{'='*60}")
        
        if split_type == "temporal":
            self._create_temporal_split(datasets)
        else:
            logger.warning(f"⚠️  Split type '{split_type}' not yet implemented")
    
    def _create_temporal_split(self, datasets: List[ProteinDataset]):
        """Create temporal split (2-way or 3-way)."""
        
        strategy = self.cfg.split.strategy
        output_name = self.cfg.split.output_name
        
        logger.info(f"Strategy: {strategy}")
        logger.info(f"Output: {output_name}")
        
        # Get dataset paths
        dataset_paths = [
            self.output_dir / name / "dataset.json"
            for name in self.cfg.split.dataset_names
        ]
        
        # Create split directory
        split_dir = self.output_dir / self.cfg.split.dataset_names[0] / "temporal_split"
        split_dir.mkdir(parents=True, exist_ok=True)
        
        if strategy == "two_way":
            if len(dataset_paths) != 2:
                raise ValueError(f"Two-way split requires 2 datasets, got {len(dataset_paths)}")
            
            logger.info(f"  Dataset 1: {dataset_paths[0]}")
            logger.info(f"  Dataset 2: {dataset_paths[1]}")
            
            split = TemporalSplit(
                dataset_path=str(dataset_paths[0]),
                dataset_path_2=str(dataset_paths[1]),
                output_path=str(split_dir)
            )
            
        elif strategy == "three_way":
            if len(dataset_paths) != 3:
                raise ValueError(f"Three-way split requires 3 datasets, got {len(dataset_paths)}")
            
            logger.info(f"  Dataset 1 (t0): {dataset_paths[0]}")
            logger.info(f"  Dataset 2 (t1): {dataset_paths[1]}")
            logger.info(f"  Dataset 3 (t2): {dataset_paths[2]}")
            
            split = ThreeWayTemporalSplit(
                dataset_path_1=str(dataset_paths[0]),
                dataset_path_2=str(dataset_paths[1]),
                dataset_path_3=str(dataset_paths[2]),
                output_path=str(split_dir)
            )
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
        
        # Perform split and save
        logger.info(f"Performing split...")
        split.split_and_save(
            protein_ids=True,
            annotations=True,
            annotation_format="cafa5",
            sequences=True
        )
        
        logger.info(f"✅ Temporal split saved to: {split_dir}")
    
    def _save_metadata(self, output_path: Path, dataset_cfg: DictConfig):
        """Save dataset metadata."""
        
        metadata_file = output_path / "metadata.json"
        
        import json
        metadata = {
            "name": dataset_cfg.name,
            "description": dataset_cfg.description,
            "goa_version": dataset_cfg.goa_version,
            "filtering": OmegaConf.to_container(self.cfg.filtering),
            "created_with": "profuse.create_dataset (Hydra)",
        }
        
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)
    
    def _save_statistics(self, datasets: List[ProteinDataset]):
        """Save dataset statistics."""
        
        stats_file = self.output_dir / self.cfg.name / "statistics.txt"
        stats_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(stats_file, 'w') as f:
            f.write(f"Dataset: {self.cfg.name}\n")
            f.write(f"Description: {self.cfg.description}\n")
            f.write(f"Type: {self.cfg.dataset_type}\n\n")
            
            for i, dataset in enumerate(datasets):
                if i >= len(self.cfg.datasets):
                    break
                    
                dataset_cfg = self.cfg.datasets[i]
                f.write(f"\n{'='*60}\n")
                f.write(f"Dataset {i+1}: {dataset_cfg.name}\n")
                f.write(f"{'='*60}\n")
                f.write(f"Total proteins: {len(dataset.records)}\n")
                
                # Count annotations by aspect
                aspect_counts = {'MFO': 0, 'BPO': 0, 'CCO': 0}
                for record in dataset.records.values():
                    for ann in record.go_annotations:
                        if ann.aspect in aspect_counts:
                            aspect_counts[ann.aspect] += 1
                
                f.write(f"MFO annotations: {aspect_counts['MFO']}\n")
                f.write(f"BPO annotations: {aspect_counts['BPO']}\n")
                f.write(f"CCO annotations: {aspect_counts['CCO']}\n")
        
        logger.info(f"\n📊 Statistics saved to: {stats_file}")


@hydra.main(version_base="1.1", config_path="conf", config_name="create_dataset")
def main(cfg: DictConfig):
    """
    Main entry point for dataset creation.
    
    Args:
        cfg: Hydra configuration object
    """
    
    # Print config
    logger.info("\n" + "="*80)
    logger.info("DATASET CREATION CONFIGURATION")
    logger.info("="*80)
    logger.info(OmegaConf.to_yaml(cfg))
    logger.info("="*80 + "\n")
    
    # Create datasets
    creator = DatasetCreator(cfg)
    datasets = creator.create_datasets()


if __name__ == "__main__":
    main()
