"""
BlastKNN dataset loader.

This module provides functionality to load the BlastKNN dataset, which consists of:
- Training and validation FASTA files with protein sequences
- Annotation files (.is_a) for each GO aspect (C, F, P) containing GO term associations

The BlastKNN dataset structure:
- uniprot_sprot_exp.fasta: Training sequences  
- validate.fasta: Validation sequences
- uniprot_sprot_exp.{C,F,P}.is_a: Training annotations for each aspect
- validate.{C,F,P}.is_a: Validation annotations for each aspect

Format of .is_a files:
UniProt_ID<TAB>GO:term1,GO:term2,GO:term3,...
"""

import csv
import pandas as pd
from Bio import SeqIO
from pathlib import Path
from profuse.data.dataset import ProteinDataset, ProteinRecord, GOAnnotation
from tqdm import tqdm
from collections import defaultdict
from typing import Optional, Union, Dict, List
import re
import logging

logger = logging.getLogger(__name__)

def load_blastknn_fasta(fasta_path: Union[str, Path]) -> Dict[str, str]:
    """
    Load sequences from a BlastKNN FASTA file.
    
    Args:
        fasta_path: Path to the FASTA file
        
    Returns:
        Dictionary mapping UniProt IDs to protein sequences
    """
    fasta_path = Path(fasta_path)
    if not fasta_path.exists():
        raise FileNotFoundError(f"FASTA file not found: {fasta_path}")
    
    sequences = {}
    for record in SeqIO.parse(fasta_path, "fasta"):
        # Extract UniProt ID from header (remove > prefix if present)
        uniprot_id = record.id.strip()
        if uniprot_id.startswith('>'):
            uniprot_id = uniprot_id[1:]
        sequences[uniprot_id] = str(record.seq)
    
    logger.info(f"Loaded {len(sequences)} sequences from {fasta_path}")
    return sequences

def load_blastknn_annotations(is_a_path: Union[str, Path], aspect: str) -> Dict[str, List[GOAnnotation]]:
    """
    Load GO annotations from a BlastKNN .is_a file.
    
    Args:
        is_a_path: Path to the .is_a annotation file
        aspect: GO aspect (MFO, BPO, or CCO)
        
    Returns:
        Dictionary mapping UniProt IDs to lists of GO annotations
    """
    is_a_path = Path(is_a_path)
    if not is_a_path.exists():
        raise FileNotFoundError(f"Annotation file not found: {is_a_path}")
    
    annotations = defaultdict(list)
    malformed_lines = 0
    with open(is_a_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
                
            # Split on tab - format: UniProt_ID<TAB>GO:term1,GO:term2,...
            parts = line.split('\t')
            if len(parts) != 2:
                logger.warning(f"Skipping malformed line in {is_a_path}: {line}")
                malformed_lines += 1
                continue
                
            uniprot_id, go_terms_str = parts
            
            # Parse GO terms (comma-separated)
            go_terms = [term.strip() for term in go_terms_str.split(',')]
            
            for go_term in go_terms:
                if go_term.startswith('GO:'):
                    annotations[uniprot_id].append(
                        GOAnnotation(term_id=go_term, aspect=aspect)
                    )
    
    logger.info(f"Loaded annotations for {len(annotations)} proteins from {is_a_path} (aspect: {aspect})")
    logger.info(f"Skipped {malformed_lines} malformed lines in {is_a_path}")
    return annotations

def load_blastknn_training(data_dir: Union[str, Path]) -> ProteinDataset:
    """
    Load the BlastKNN training dataset.
    
    Args:
        data_dir: Path to the BlastKNN data directory
        
    Returns:
        ProteinDataset containing training proteins with sequences and annotations
    """
    data_dir = Path(data_dir)
    
    # Load training sequences
    fasta_path = data_dir / "uniprot_sprot_exp.fasta"
    sequences = load_blastknn_fasta(fasta_path)
    
    # Load annotations for each aspect
    annotations_c = load_blastknn_annotations(data_dir / "uniprot_sprot_exp.C.is_a", "CCO")
    annotations_f = load_blastknn_annotations(data_dir / "uniprot_sprot_exp.F.is_a", "MFO") 
    annotations_p = load_blastknn_annotations(data_dir / "uniprot_sprot_exp.P.is_a", "BPO")
    
    # Combine all annotations
    all_annotations = defaultdict(set)
    for uid_to_annots in [annotations_c, annotations_f, annotations_p]:
        for uid, annots in uid_to_annots.items():
            for annot in annots:
                all_annotations[uid].add((annot.term_id, annot.aspect))
    
    # Create protein records
    dataset = ProteinDataset()
    
    for uniprot_id, sequence in tqdm(sequences.items(), desc="Building training records"):
        # Convert set of tuples back to list of GOAnnotation objects
        annotation_tuples = all_annotations.get(uniprot_id, set())
        go_annotations = [GOAnnotation(term_id=term_id, aspect=aspect) 
                         for term_id, aspect in annotation_tuples]
        
        record = ProteinRecord(
            uid=uniprot_id,
            sequence=sequence,
            go_annotations=go_annotations
        )
        
        dataset.add_record(record)
    
    logger.info(f"Created BlastKNN training dataset with {len(dataset.records)} proteins")
    return dataset

def load_blastknn_validation(data_dir: Union[str, Path]) -> ProteinDataset:
    """
    Load the BlastKNN validation dataset.
    
    Args:
        data_dir: Path to the BlastKNN data directory
        
    Returns:
        ProteinDataset containing validation proteins with sequences and annotations
    """
    data_dir = Path(data_dir)
    
    # Load validation sequences
    fasta_path = data_dir / "validate.fasta"
    sequences = load_blastknn_fasta(fasta_path)
    
    # Load annotations for each aspect
    annotations_c = load_blastknn_annotations(data_dir / "validate.C.is_a", "CCO")
    annotations_f = load_blastknn_annotations(data_dir / "validate.F.is_a", "MFO")
    annotations_p = load_blastknn_annotations(data_dir / "validate.P.is_a", "BPO")
    
    # Combine all annotations
    all_annotations = defaultdict(set)
    for uid_to_annots in [annotations_c, annotations_f, annotations_p]:
        for uid, annots in uid_to_annots.items():
            for annot in annots:
                all_annotations[uid].add((annot.term_id, annot.aspect))
    
    # Create protein records
    dataset = ProteinDataset()
    
    for uniprot_id, sequence in tqdm(sequences.items(), desc="Building validation records"):
        # Convert set of tuples back to list of GOAnnotation objects
        annotation_tuples = all_annotations.get(uniprot_id, set())
        go_annotations = [GOAnnotation(term_id=term_id, aspect=aspect) 
                         for term_id, aspect in annotation_tuples]
        
        record = ProteinRecord(
            uid=uniprot_id,
            sequence=sequence,
            go_annotations=go_annotations
        )
        
        dataset.add_record(record)
    
    logger.info(f"Created BlastKNN validation dataset with {len(dataset.records)} proteins")
    return dataset

def load_blastknn(data_dir: Union[str, Path], split: str = "training") -> ProteinDataset:
    """
    Load the BlastKNN dataset.
    
    Args:
        data_dir: Path to the BlastKNN data directory
        split: Dataset split to load ("training", "validation", or "both")
        
    Returns:
        ProteinDataset containing the requested split
    """
    data_dir = Path(data_dir)
    
    if not data_dir.exists():
        raise FileNotFoundError(f"BlastKNN data directory not found: {data_dir}")
    
    if split == "training":
        return load_blastknn_training(data_dir)
    elif split == "validation":
        return load_blastknn_validation(data_dir)
    elif split == "both":
        # Combine training and validation
        train_dataset = load_blastknn_training(data_dir)
        val_dataset = load_blastknn_validation(data_dir)
        
        # Merge datasets
        for uid, record in val_dataset.records.items():
            if uid not in train_dataset.records:
                train_dataset.add_record(record)
            else:
                logger.warning(f"Protein {uid} exists in both training and validation sets")
        
        logger.info(f"Created combined BlastKNN dataset with {len(train_dataset.records)} proteins")
        return train_dataset
    else:
        raise ValueError(f"Invalid split: {split}. Must be 'training', 'validation', or 'both'")

