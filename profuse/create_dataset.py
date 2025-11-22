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

        # Create individual datasets (downloads happen on-demand)
        datasets = []
        for i, dataset_cfg in enumerate(self.cfg.datasets):
            logger.info(f"\n{'='*60}")
            logger.info(f"Creating dataset {i+1}/{len(self.cfg.datasets)}: {dataset_cfg.name}")
            logger.info(f"{'='*60}")
            
            dataset = self._create_single_dataset(dataset_cfg)
            datasets.append(dataset)
            
        # Create splits if enabled
        if self.cfg.get('split', {}).get('enabled', False):
            self._create_splits(datasets)
        
        # Save statistics
        if self.cfg.get('output', {}).get('save_statistics', False):
            self._save_statistics(datasets)
        
        logger.info("\n" + "="*80)
        logger.info(f"✅ Successfully created {len(datasets)} dataset(s)")
        logger.info("="*80)
        
        return datasets
        
    def _create_single_dataset(self, dataset_cfg: DictConfig) -> ProteinDataset:
        """
        Create a single dataset from config - replicates CLI create_dataset workflow.
        
        Args:
            dataset_cfg: Configuration for this specific dataset
            
        Returns:
            Created ProteinDataset
        """
        from profuse.data.utils import get_data_root
        data_root = get_data_root()
        
        evidence_codes = list(self.cfg.filtering.evidence_codes)
        logger.info(f"Evidence codes: {', '.join(evidence_codes)}")
        
        dataset = ProteinDataset()
        
        # Path 1: UniProt-based dataset creation
        if hasattr(dataset_cfg, 'uniprot_version') and dataset_cfg.uniprot_version:
            logger.info(f"Creating dataset from UniProt {dataset_cfg.uniprot_version}")
            
            # Download and parse UniProt
            dataset = self.uniprot_downloader.download(
                version=dataset_cfg.uniprot_version,
                evidence_codes=evidence_codes,
                output_filename=f"uniprot_{dataset_cfg.uniprot_version}"
            )[1]  # Returns (path, dataset)
            
            logger.info(f"Loaded {len(dataset.records)} proteins from UniProt")
        
        # Path 2: GOA-based dataset creation
        elif hasattr(dataset_cfg, 'goa_version') and dataset_cfg.goa_version:
            logger.info(f"Creating dataset from GOA {dataset_cfg.goa_version}")
            
            # Parse GOA
            goa_dataset = self.goa_downloader.parse_goa(
                goa_version=dataset_cfg.goa_version,
                evidence_codes=evidence_codes
            )
            
            logger.info(f"Parsed {len(goa_dataset.records)} proteins from GOA")
            
            # Process sequence sources
            seq_sources = self.cfg.sources.get('seq_sources', [])
            seq_sources_list = [src.strip().lower() for src in seq_sources]
            
            # Filter by current-swissprot
            if 'current-swissprot' in seq_sources_list:
                logger.info("Filtering by current-swissprot...")
                
                fasta_path = data_root / "raw" / "uniprot" / "current_fasta" / "uniprot_sprot.fasta"
                if not fasta_path.exists():
                    logger.info("  Downloading current SwissProt FASTA...")
                    fasta_path = self.uniprot_fasta_downloader.download_and_extract(keep_compressed=True)
                
                dataset = self.goa_downloader.filter_current_swissprot(
                    goa_dataset=goa_dataset,
                    fasta_path=fasta_path,
                    goa_version=dataset_cfg.goa_version,
                    evidence_codes=evidence_codes
                )
                logger.info(f"  After current-swissprot filtering: {len(dataset.records)} proteins")
            
            # Filter by cafa5
            if 'cafa5' in seq_sources_list:
                logger.info("Filtering by CAFA5...")
                
                # Check if CAFA5 benchmark exists, download if needed
                cafa5_dir = data_root / "benchmarks" / "cafa5"
                if not cafa5_dir.exists() or not any(cafa5_dir.iterdir()):
                    logger.info("  Downloading CAFA5 benchmark...")
                    self.benchmark_downloader.download('cafa5')
                
                # Map GOA version to CAFA5 split
                cafa5_split_map = {
                    "2022-11-17": "Train/train_sequences.fasta",
                    "2023-07-12": "Valid/valid_sequences.fasta",
                    "2023-12-04": "Test/test_sequences.fasta"
                }
                
                split_file = cafa5_split_map.get(dataset_cfg.goa_version)
                if split_file:
                    cafa5_fasta = data_root / "benchmarks" / "cafa5" / split_file
                    cafa5_dataset = self.goa_downloader.filter_cafa5(
                        goa_dataset=goa_dataset,
                        cafa5_fasta_path=cafa5_fasta,
                        goa_version=dataset_cfg.goa_version,
                        evidence_codes=evidence_codes
                    )
                    
                    # Merge with existing dataset if we have one
                    if len(dataset.records) > 0:
                        logger.info(f"  Merging CAFA5 ({len(cafa5_dataset.records)}) with current ({len(dataset.records)})...")
                        for uid, record in cafa5_dataset.records.items():
                            if uid not in dataset.records:
                                dataset.add_record(record)
                    else:
                        dataset = cafa5_dataset
                    
                    logger.info(f"  After CAFA5 filtering: {len(dataset.records)} proteins")
            
            # If no sequence sources specified, use GOA dataset directly
            if len(dataset.records) == 0:
                dataset = goa_dataset
                logger.info(f"Using GOA dataset directly: {len(dataset.records)} proteins")
            
            # Fill missing sequences from UniProt REST API
            missing_sequences = [uid for uid, rec in dataset.records.items() if not rec.sequence]
            if missing_sequences:
                logger.info(f"Fetching {len(missing_sequences)} missing sequences from UniProt REST API...")
                
                updated_records = self.uniprot_rest_downloader.get_sequences_with_records(
                    protein_ids=missing_sequences,
                    goa_dataset=goa_dataset,
                    max_workers=8
                )
                
                for record in updated_records:
                    dataset.add_record(record)
                
                logger.info(f"  Added {len(updated_records)} proteins with sequences")
        
        # Apply filtering
        if 'sequence' in self.cfg.filtering:
            dataset = self._filter_sequences(dataset)
        
        # Quality control
        if self.cfg.get('quality_control', {}).get('check_sequence_completeness', True):
            dataset = self._ensure_sequence_completeness(dataset)
        
        if self.cfg.get('quality_control', {}).get('check_annotation_consistency', False):
            dataset = self._check_annotation_consistency(dataset)
        
        if self.cfg.get('quality_control', {}).get('remove_duplicates', True):
            dataset = self._remove_duplicates(dataset)
        
        if self.cfg.get('quality_control', {}).get('validate_go_terms', False):
            dataset = self._validate_go_terms(dataset)
        
        # Save dataset
        output_path = self.output_dir / "benchmarks" / self.cfg.name / dataset_cfg.name
        output_path.mkdir(parents=True, exist_ok=True)
        
        dataset_file = output_path / "dataset.json"
        dataset.save(dataset_file)
        
        logger.info(f"✅ Saved to: {dataset_file}")
        logger.info(f"   Final dataset: {len(dataset.records)} proteins")
        
        # Save metadata if enabled
        if self.cfg.get('output', {}).get('save_metadata', False):
            self._save_metadata(output_path, dataset_cfg)
        
        return dataset
    
    
    def _filter_sequences(self, dataset: ProteinDataset) -> ProteinDataset:
        """Filter by sequence properties."""
        
        if 'sequence' not in self.cfg.filtering:
            return dataset
        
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
        
        if not self.cfg.get('quality_control', {}).get('check_sequence_completeness', True):
            return dataset
        
        logger.info("Checking sequence completeness...")
        
        missing = [uid for uid, rec in dataset.records.items() if not rec.sequence]
        
        if missing:
            logger.warning(f"{len(missing)} proteins without sequences")
            logger.info("  Removing proteins without sequences...")
            
            dataset.records = {
                uid: rec for uid, rec in dataset.records.items()
                if rec.sequence
            }
            
            logger.info(f"Removed {len(missing)} proteins")
        else:
            logger.info("All proteins have sequences")
        
        return dataset
    
    def _remove_duplicates(self, dataset: ProteinDataset) -> ProteinDataset:
        """Remove duplicate annotations."""
        
        if not self.cfg.get('quality_control', {}).get('remove_duplicates', True):
            return dataset
        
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
            logger.info(f"Removed {total_removed} duplicate annotations")
        else:
            logger.info("No duplicates found")
        
        return dataset
    
    def _check_annotation_consistency(self, dataset: ProteinDataset) -> ProteinDataset:
        """Check and fix annotation consistency issues."""
        
        if not self.cfg.get('quality_control', {}).get('check_annotation_consistency', False):
            return dataset
        
        logger.info("Checking annotation consistency...")
        
        issues_found = 0
        
        for uid, record in dataset.records.items():
            # Remove annotations with invalid aspects
            valid_aspects = {'MFO', 'BPO', 'CCO'}
            original_count = len(record.go_annotations)
            
            record.go_annotations = [
                ann for ann in record.go_annotations
                if ann.aspect in valid_aspects
            ]
            
            removed = original_count - len(record.go_annotations)
            if removed > 0:
                issues_found += removed
        
        if issues_found > 0:
            logger.info(f"Fixed {issues_found} annotation consistency issues")
        else:
            logger.info("No annotation consistency issues found")
        
        return dataset
    
    def _validate_go_terms(self, dataset: ProteinDataset) -> ProteinDataset:
        """Validate GO terms against GO ontology."""
        
        if not self.cfg.get('quality_control', {}).get('validate_go_terms', False):
            return dataset
        
        logger.info("Validating GO terms...")
        
        # Download GO ontology if needed
        from profuse.data.utils import get_data_root
        data_root = get_data_root()
        
        # Try to find GO OBO file
        go_obo_path = data_root / "raw" / "go" / "go.obo"
        
        if not go_obo_path.exists():
            logger.info("  Downloading GO ontology...")
            try:
                # Check if GO version is specified in config
                go_version = self.cfg.sources.get('go', {}).get('version')
                if go_version:
                    self.go_downloader.download_and_extract(go_version)
                else:
                    logger.warning(f"No GO version specified in config")
                    logger.warning(f"Skipping GO term validation")
                    return dataset
            except Exception as e:
                logger.warning(f"Could not download GO: {e}")
                logger.warning(f"Skipping GO term validation")
                return dataset
        
        # Load GO terms
        logger.info("  Loading GO ontology...")
        valid_go_terms = set()
        
        try:
            with open(go_obo_path, 'r') as f:
                for line in f:
                    if line.startswith('id: GO:'):
                        go_id = line.strip().split('id: ')[1]
                        valid_go_terms.add(go_id)
        except Exception as e:
            logger.warning(f"Could not parse GO ontology: {e}")
            logger.warning(f"Skipping GO term validation")
            return dataset
        
        logger.info(f"Loaded {len(valid_go_terms)} valid GO terms")
        
        # Validate annotations
        invalid_count = 0
        removed_count = 0
        
        for uid, record in dataset.records.items():
            valid_annotations = []
            
            for ann in record.go_annotations:
                if ann.term_id in valid_go_terms:
                    valid_annotations.append(ann)
                else:
                    invalid_count += 1
                    removed_count += 1
            
            record.go_annotations = valid_annotations
        
        if invalid_count > 0:
            logger.warning(f"Found {invalid_count} invalid GO terms")
            logger.info(f"Removed {removed_count} invalid annotations")
        else:
            logger.info(f"All GO terms are valid")
        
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
            logger.warning(f"Split type '{split_type}' not yet implemented")
    
    def _create_temporal_split(self, datasets: List[ProteinDataset]):
        """Create temporal split (2-way or 3-way)."""
        
        strategy = self.cfg.split.strategy
        output_name = self.cfg.split.output_name
        
        logger.info(f"Strategy: {strategy}")
        logger.info(f"Output: {output_name}")
        
        # Get dataset paths
        benchmark_dir = self.output_dir / "benchmarks" / self.cfg.name
        dataset_paths = [
            benchmark_dir / name / "dataset.json"
            for name in self.cfg.split.dataset_names
        ]
        
        # Create split directory
        split_dir = benchmark_dir / "temporal_split"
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
        
        logger.info(f"Temporal split saved to: {split_dir}")
    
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
        
        logger.info(f"\nStatistics saved to: {stats_file}")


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
