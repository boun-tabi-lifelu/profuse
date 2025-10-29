import csv
import pandas as pd
from Bio import SeqIO
from pathlib import Path
from profuse.data.dataset import ProteinDataset, ProteinRecord, GOAnnotation
from tqdm import tqdm
from collections import defaultdict
from typing import Optional, Union
import re

def load_cafa5(path: str) -> ProteinDataset:
    """
    Load CAFA5 dataset from a tab-separated file.
    Handles both headered and headerless files.

    CAFA5 dataset is a tab-separated file with the following columns:
    - Entry ID UniProt ID
    - term: GO term ID
    - aspect: Ontology aspect (MFO, BPO, CCO)

    Args:
        path (str): Path to the CAFA5 dataset file.
    Returns:
        ProteinDataset: ProteinDataset object containing the CAFA5 dataset.
    """
    path = Path(path)
    fasta_file = path / "Train" / "train_sequences.fasta"
    go_term_file = path / "Train" / "train_terms.tsv"
    taxonomy_file = path / "Train" / "train_taxonomy.tsv"
  
    # Load sequences
    seq_records = {rec.id: str(rec.seq) for rec in SeqIO.parse(fasta_file, "fasta")}

    # Load annotations
    terms_df = pd.read_csv(go_term_file, sep="\t")
    taxonomy_df = pd.read_csv(taxonomy_file, sep="\t")


    uid_to_go = defaultdict(list)
    for uid, term, aspect in tqdm(zip(terms_df["EntryID"], terms_df["term"], terms_df["aspect"]), desc="Building GO annotations"):
        if isinstance(term, str) and term.startswith("GO:") and aspect in ["MFO", "BPO", "CCO"]:
            uid_to_go[uid].append(GOAnnotation(term_id=term, aspect=aspect))
        else: 
            print(f"Skipping row: {uid}, {term}, {aspect}")

    uid_to_tax = dict(zip(taxonomy_df["EntryID"], zip(taxonomy_df["taxonomyID"])))

    records = {}
    for uid, sequence in tqdm(seq_records.items(), desc="Building records"):
        go_annots = uid_to_go.get(uid, [])
        taxon_id = uid_to_tax.get(uid, (None))
        records[uid] = ProteinRecord(
            uid=uid,
            sequence=sequence,
            go_annotations=go_annots,
            taxon_id=taxon_id,
            metadata={"split": "train"}
        )

    dataset = ProteinDataset(records)
    dataset.metadata['name'] = 'cafa5'
    dataset.metadata['type'] = 'sequence'
    return dataset

def write_cafa5(dataset: ProteinDataset, path: str):
    """
    Write CAFA5 dataset to a tab-separated file.
    CAFA5 dataset is a tab-separated file with the following columns:
    - Entry ID: UniProt ID
    - term: GO term ID
    - aspect: Ontology aspect (MFO, BPO, CCO)
    Args:
        dataset (ProteinDataset): ProteinDataset object containing the CAFA5 dataset.
        path (str): Path to the output CAFA5 dataset file.
    Returns:
        None
    """
    with open(path, "w", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        # Write header row
        writer.writerow(["EntryID", "term", "aspect"])
        for uid, rec in dataset.records.items():
            unique_annotations = set((uid, ann.term_id, ann.aspect) for ann in rec.go_annotations)
            for ann in unique_annotations:
                writer.writerow(list(ann))


def load_cafa5_fasta(fasta_path: Union[str, Path]) -> ProteinDataset:
    """
    Load CAFA5 dataset from a FASTA file only (sequence-only dataset without annotations).
    
    Parses FASTA headers in CAFA5 format to extract UniProt IDs and other metadata.
    CAFA5 FASTA headers have the format:
    >P20536 sp|P20536|UNG_VACCC Uracil-DNA glycosylase OS=Vaccinia virus (strain Copenhagen) OX=10249 GN=UNG PE=1 SV=1
    
    Args:
        fasta_path (Union[str, Path]): Path to the CAFA5 FASTA file.
        
    Returns:
        ProteinDataset: ProteinDataset object containing sequences with extracted metadata.
    """
    fasta_path = Path(fasta_path)
    
    if not fasta_path.exists():
        raise FileNotFoundError(f"FASTA file not found: {fasta_path}")
    
    records = {}
    
    for seq_record in tqdm(SeqIO.parse(fasta_path, "fasta"), desc="Loading FASTA sequences"):
        # Parse the FASTA header
        # Example: >P20536 sp|P20536|UNG_VACCC Uracil-DNA glycosylase OS=Vaccinia virus (strain Copenhagen) OX=10249 GN=UNG PE=1 SV=1
        header = seq_record.description
        
        # Extract UniProt ID - it appears at the beginning and in the sp|ID|NAME format
        uniprot_id = seq_record.id  # This should be P20536
        
        # Extract additional metadata from the header using regex
        metadata = {}
        
        # Extract organism (OS=...)
        os_match = re.search(r'OS=([^=]+?)(?:\s+(?:OX|GN|PE|SV)=|$)', header)
        if os_match:
            metadata['organism'] = os_match.group(1).strip()
        
        # Extract organism taxonomy ID (OX=...)
        ox_match = re.search(r'OX=(\d+)', header)
        if ox_match:
            taxon_id = ox_match.group(1)
        else:
            taxon_id = None
        
        # Extract gene name (GN=...)
        gn_match = re.search(r'GN=([^\s]+)', header)
        if gn_match:
            metadata['gene_name'] = gn_match.group(1)
        
        # Extract protein existence (PE=...)
        pe_match = re.search(r'PE=(\d+)', header)
        if pe_match:
            metadata['protein_existence'] = int(pe_match.group(1))
        
        # Extract sequence version (SV=...)
        sv_match = re.search(r'SV=(\d+)', header)
        if sv_match:
            metadata['sequence_version'] = int(sv_match.group(1))
        
        # Extract protein name (between UniProt format and OS=)
        # Pattern: sp|ID|NAME Protein Name OS=...
        name_match = re.search(r'sp\|[^|]+\|[^\s]+\s+(.+?)\s+OS=', header)
        if name_match:
            metadata['protein_name'] = name_match.group(1).strip()
        
        # Create ProteinRecord
        records[uniprot_id] = ProteinRecord(
            uid=uniprot_id,
            sequence=str(seq_record.seq),
            go_annotations=[],  # No annotations in FASTA-only mode
            taxon_id=taxon_id,
            metadata=metadata
        )
    
    return ProteinDataset(records)


def load_cafa5_auto(path: Union[str, Path]) -> ProteinDataset:
    """
    Automatically load CAFA5 dataset from either a directory (full format) or a FASTA file.
    
    Args:
        path (Union[str, Path]): Path to either:
            - A directory containing Train/train_sequences.fasta, Train/train_terms.tsv, Train/train_taxonomy.tsv
            - A single FASTA file
            
    Returns:
        ProteinDataset: ProteinDataset object containing the CAFA5 dataset.
    """
    path = Path(path)
    
    if path.is_dir():
        # Directory format - use full CAFA5 loader
        return load_cafa5(str(path))
    elif path.is_file() and path.suffix.lower() in ['.fasta', '.fa', '.fas']:
        # Single FASTA file - use FASTA-only loader
        return load_cafa5_fasta(path)
    else:
        raise ValueError(f"Invalid path: {path}. Must be either a directory with CAFA5 format or a FASTA file.")
