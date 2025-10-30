import csv
import pandas as pd
from Bio import SeqIO
from pathlib import Path
from profuse.data.dataset import ProteinDataset, ProteinRecord, GOAnnotation
from tqdm import tqdm
from collections import defaultdict
from typing import Optional, Union, Literal
import re

def load_cafa(path: str, version: Optional[Literal["5", "6"]] = None) -> ProteinDataset:
    """
    Load CAFA dataset from a tab-separated file.
    Handles both CAFA5 and CAFA6 formats automatically or with explicit version.
    
    Key differences between versions:
    - CAFA5: aspect column uses "BPO", "MFO", "CCO"; taxonomy file has header
    - CAFA6: aspect column uses "P", "F", "C"; taxonomy file has no header
    
    Args:
        path (str): Path to the CAFA dataset directory.
        version (Optional[Literal["5", "6"]]): CAFA version. If None, auto-detects.
        
    Returns:
        ProteinDataset: ProteinDataset object containing the CAFA dataset.
    """
    path = Path(path)
    fasta_file = path / "Train" / "train_sequences.fasta"
    go_term_file = path / "Train" / "train_terms.tsv"
    taxonomy_file = path / "Train" / "train_taxonomy.tsv"
    
    # Auto-detect version if not specified
    if version is None:
        version = _detect_cafa_version(go_term_file, taxonomy_file)
        print(f"Auto-detected CAFA version: {version}")
    
    # Load sequences
    seq_records = {}
    for rec in SeqIO.parse(fasta_file, "fasta"):
        # Extract UniProt ID from FASTA header
        # Headers can be like: "sp|A0A0C5B5G6|MOTSC_HUMAN" or just "P20536"
        uniprot_id = _extract_uniprot_id(rec.id)
        seq_records[uniprot_id] = str(rec.seq)

    # Load annotations
    terms_df = pd.read_csv(go_term_file, sep="\t")
    
    # Load taxonomy with version-specific handling
    if version == "5":
        taxonomy_df = pd.read_csv(taxonomy_file, sep="\t")
        uid_to_tax = dict(zip(taxonomy_df["EntryID"], taxonomy_df["taxonomyID"]))
    else:  # version == "6"
        # CAFA6 has no header
        taxonomy_df = pd.read_csv(taxonomy_file, sep="\t", header=None, names=["EntryID", "taxonomyID"])
        uid_to_tax = dict(zip(taxonomy_df["EntryID"], taxonomy_df["taxonomyID"]))

    # Convert aspect names based on version
    aspect_mapping = _get_aspect_mapping(version)
    
    uid_to_go = defaultdict(list)
    for uid, term, aspect in tqdm(zip(terms_df["EntryID"], terms_df["term"], terms_df["aspect"]), desc="Building GO annotations"):
        if isinstance(term, str) and term.startswith("GO:"):
            # Convert aspect to standard format
            standard_aspect = aspect_mapping.get(aspect)
            if standard_aspect:
                uid_to_go[uid].append(GOAnnotation(term_id=term, aspect=standard_aspect))
            else:
                print(f"Unknown aspect '{aspect}' for term {term}, skipping")
        else: 
            print(f"Skipping row: {uid}, {term}, {aspect}")

    records = {}
    for uid, sequence in tqdm(seq_records.items(), desc="Building records"):
        go_annots = uid_to_go.get(uid, [])
        taxon_id = uid_to_tax.get(uid, None)
        records[uid] = ProteinRecord(
            uid=uid,
            sequence=sequence,
            go_annotations=go_annots,
            taxon_id=taxon_id,
            metadata={"split": "train", "cafa_version": version}
        )

    dataset = ProteinDataset(records)
    dataset.metadata['name'] = f'cafa{version}'
    dataset.metadata['type'] = 'sequence'
    dataset.metadata['cafa_version'] = version
    return dataset


def _extract_uniprot_id(fasta_id: str) -> str:
    """
    Extract UniProt accession from FASTA ID.
    
    Handles different formats:
    - "sp|A0A0C5B5G6|MOTSC_HUMAN" -> "A0A0C5B5G6"
    - "P20536" -> "P20536"
    - "tr|A0A0C5B5G6|..." -> "A0A0C5B5G6"
    
    Args:
        fasta_id: FASTA sequence ID
        
    Returns:
        str: UniProt accession
    """
    if "|" in fasta_id:
        # Swiss-Prot format: sp|ID|NAME or tr|ID|NAME
        parts = fasta_id.split("|")
        if len(parts) >= 2:
            return parts[1]  # Extract the ID part
    
    # Already in UniProt format or other format
    return fasta_id


def _detect_cafa_version(go_term_file: Path, taxonomy_file: Path) -> str:
    """
    Auto-detect CAFA version by examining file formats.
    
    Args:
        go_term_file: Path to train_terms.tsv
        taxonomy_file: Path to train_taxonomy.tsv
        
    Returns:
        str: "5" or "6"
    """
    # Check taxonomy file for header
    with open(taxonomy_file, 'r') as f:
        first_line = f.readline().strip()
        if first_line.startswith("EntryID"):
            # CAFA5 has header
            version_from_tax = "5"
        else:
            # CAFA6 has no header
            version_from_tax = "6"
    
    # Double-check by looking at aspect format in terms file
    terms_df = pd.read_csv(go_term_file, sep="\t", nrows=10)
    sample_aspects = terms_df["aspect"].unique()
    
    if any(aspect in ["BPO", "MFO", "CCO"] for aspect in sample_aspects):
        version_from_aspect = "5"
    elif any(aspect in ["P", "F", "C"] for aspect in sample_aspects):
        version_from_aspect = "6"
    else:
        version_from_aspect = version_from_tax
    
    # Both methods should agree
    if version_from_tax == version_from_aspect:
        return version_from_tax
    else:
        print(f"Warning: Version detection mismatch - taxonomy suggests {version_from_tax}, aspects suggest {version_from_aspect}")
        return version_from_aspect


def _get_aspect_mapping(version: str) -> dict:
    """
    Get aspect name mapping for the specified CAFA version.
    
    Args:
        version: "5" or "6"
        
    Returns:
        dict: Mapping from version-specific aspect names to standard names
    """
    if version == "5":
        return {
            "BPO": "BPO",
            "MFO": "MFO", 
            "CCO": "CCO"
        }
    else:  # version == "6"
        return {
            "P": "BPO",  # Process -> Biological Process
            "F": "MFO",  # Function -> Molecular Function
            "C": "CCO"   # Component -> Cellular Component
        }


def load_cafa5(path: str) -> ProteinDataset:
    """
    Load CAFA5 dataset (backward compatibility wrapper).
    
    Args:
        path (str): Path to the CAFA5 dataset directory.
        
    Returns:
        ProteinDataset: ProteinDataset object containing the CAFA5 dataset.
    """
    return load_cafa(path, version="5")


def load_cafa6(path: str) -> ProteinDataset:
    """
    Load CAFA6 dataset.
    
    Args:
        path (str): Path to the CAFA6 dataset directory.
        
    Returns:
        ProteinDataset: ProteinDataset object containing the CAFA6 dataset.
    """
    return load_cafa(path, version="6")

def write_cafa(dataset: ProteinDataset, path: str, version: Literal["5", "6"] = "5"):
    """
    Write CAFA dataset to a tab-separated file.
    
    Args:
        dataset (ProteinDataset): ProteinDataset object containing the CAFA dataset.
        path (str): Path to the output CAFA dataset file.
        version (Literal["5", "6"]): CAFA version to write (affects aspect formatting).
        
    Returns:
        None
    """
    # Get reverse aspect mapping for output format
    if version == "5":
        aspect_mapping = {"BPO": "BPO", "MFO": "MFO", "CCO": "CCO"}
    else:  # version == "6"
        aspect_mapping = {"BPO": "P", "MFO": "F", "CCO": "C"}
    
    with open(path, "w", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        # Write header row
        writer.writerow(["EntryID", "term", "aspect"])
        for uid, rec in dataset.records.items():
            unique_annotations = set((uid, ann.term_id, aspect_mapping.get(ann.aspect, ann.aspect)) for ann in rec.go_annotations)
            for ann in unique_annotations:
                writer.writerow(list(ann))


def write_cafa5(dataset: ProteinDataset, path: str):
    """
    Write CAFA5 dataset to a tab-separated file (backward compatibility wrapper).
    
    Args:
        dataset (ProteinDataset): ProteinDataset object containing the CAFA5 dataset.
        path (str): Path to the output CAFA5 dataset file.
        
    Returns:
        None
    """
    write_cafa(dataset, path, version="5")


def write_cafa6(dataset: ProteinDataset, path: str):
    """
    Write CAFA6 dataset to a tab-separated file.
    
    Args:
        dataset (ProteinDataset): ProteinDataset object containing the CAFA6 dataset.
        path (str): Path to the output CAFA6 dataset file.
        
    Returns:
        None
    """
    write_cafa(dataset, path, version="6")


def load_cafa_fasta(fasta_path: Union[str, Path], version: Optional[Literal["5", "6"]] = None) -> ProteinDataset:
    """
    Load CAFA dataset from a FASTA file only (sequence-only dataset without annotations).
    
    Parses FASTA headers in CAFA format to extract UniProt IDs and other metadata.
    Supports both CAFA5 and CAFA6 FASTA header formats:
    
    CAFA5: >P20536 sp|P20536|UNG_VACCC Uracil-DNA glycosylase OS=Vaccinia virus...
    CAFA6: >sp|A0A0C5B5G6|MOTSC_HUMAN Mitochondrial-derived peptide MOTS-c OS=Homo sapiens...
    
    Args:
        fasta_path (Union[str, Path]): Path to the CAFA FASTA file.
        version (Optional[Literal["5", "6"]]): CAFA version. If None, auto-detects from header format.
        
    Returns:
        ProteinDataset: ProteinDataset object containing sequences with extracted metadata.
    """
    fasta_path = Path(fasta_path)
    
    if not fasta_path.exists():
        raise FileNotFoundError(f"FASTA file not found: {fasta_path}")
    
    records = {}
    detected_version = None
    
    for seq_record in tqdm(SeqIO.parse(fasta_path, "fasta"), desc="Loading FASTA sequences"):
        # Parse the FASTA header
        header = seq_record.description
        seq_id = seq_record.id
        
        # Auto-detect version from first header if not specified
        if version is None and detected_version is None:
            detected_version = _detect_fasta_version(header, seq_id)
            print(f"Auto-detected CAFA FASTA version: {detected_version}")
        
        current_version = version or detected_version
        
        # Extract UniProt ID from FASTA header
        uniprot_id = _extract_uniprot_id(seq_id)
        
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
        
        # Extract protein name - different patterns for different versions
        protein_name = _extract_protein_name(header, current_version)
        if protein_name:
            metadata['protein_name'] = protein_name
        
        # Add CAFA version to metadata
        metadata['cafa_version'] = current_version
        
        # Create ProteinRecord
        records[uniprot_id] = ProteinRecord(
            uid=uniprot_id,
            sequence=str(seq_record.seq),
            go_annotations=[],  # No annotations in FASTA-only mode
            taxon_id=taxon_id,
            metadata=metadata
        )
    
    dataset = ProteinDataset(records)
    dataset.metadata['name'] = f'cafa{current_version}_fasta'
    dataset.metadata['type'] = 'sequence'
    dataset.metadata['cafa_version'] = current_version
    return dataset


def _detect_fasta_version(header: str, seq_id: str) -> str:
    """
    Auto-detect CAFA version from FASTA header format.
    
    CAFA5: >P20536 sp|P20536|UNG_VACCC Uracil-DNA...
    CAFA6: >sp|A0A0C5B5G6|MOTSC_HUMAN Mitochondrial-derived...
    
    Args:
        header: Full FASTA header line
        seq_id: FASTA sequence ID (first part after >)
        
    Returns:
        str: "5" or "6"
    """
    # CAFA5 pattern: starts with UniProt ID, then has sp|ID|NAME
    # CAFA6 pattern: starts directly with sp|ID|NAME
    
    if seq_id.startswith(('sp|', 'tr|')):
        # Starts with Swiss-Prot format -> likely CAFA6
        return "6"
    else:
        # Starts with plain UniProt ID -> likely CAFA5
        return "5"


def _extract_protein_name(header: str, version: str) -> Optional[str]:
    """
    Extract protein name from FASTA header based on CAFA version.
    
    Args:
        header: Full FASTA header line
        version: CAFA version ("5" or "6")
        
    Returns:
        Optional[str]: Extracted protein name or None
    """
    if version == "5":
        # CAFA5 pattern: >P20536 sp|P20536|UNG_VACCC Protein Name OS=...
        name_match = re.search(r'sp\|[^|]+\|[^\s]+\s+(.+?)\s+OS=', header)
    else:  # version == "6"
        # CAFA6 pattern: >sp|A0A0C5B5G6|MOTSC_HUMAN Protein Name OS=...
        name_match = re.search(r'sp\|[^|]+\|[^\s]+\s+(.+?)\s+OS=', header)
    
    if name_match:
        return name_match.group(1).strip()
    
    return None


def load_cafa5_fasta(fasta_path: Union[str, Path]) -> ProteinDataset:
    """
    Load CAFA5 dataset from a FASTA file (backward compatibility wrapper).
    
    Args:
        fasta_path (Union[str, Path]): Path to the CAFA5 FASTA file.
        
    Returns:
        ProteinDataset: ProteinDataset object containing sequences with extracted metadata.
    """
    return load_cafa_fasta(fasta_path, version="5")


def load_cafa6_fasta(fasta_path: Union[str, Path]) -> ProteinDataset:
    """
    Load CAFA6 dataset from a FASTA file.
    
    Args:
        fasta_path (Union[str, Path]): Path to the CAFA6 FASTA file.
        
    Returns:
        ProteinDataset: ProteinDataset object containing sequences with extracted metadata.
    """
    return load_cafa_fasta(fasta_path, version="6")


def load_cafa_auto(path: Union[str, Path], version: Optional[Literal["5", "6"]] = None) -> ProteinDataset:
    """
    Automatically load CAFA dataset from either a directory (full format) or a FASTA file.
    
    Args:
        path (Union[str, Path]): Path to either:
            - A directory containing Train/train_sequences.fasta, Train/train_terms.tsv, Train/train_taxonomy.tsv
            - A single FASTA file
        version (Optional[Literal["5", "6"]]): CAFA version. If None, auto-detects for both directories and FASTA files.
            
    Returns:
        ProteinDataset: ProteinDataset object containing the CAFA dataset.
    """
    path = Path(path)
    
    if path.is_dir():
        # Directory format - use full CAFA loader
        return load_cafa(str(path), version=version)
    elif path.is_file() and path.suffix.lower() in ['.fasta', '.fa', '.fas']:
        # Single FASTA file - use FASTA-only loader
        return load_cafa_fasta(path, version=version)
    else:
        raise ValueError(f"Invalid path: {path}. Must be either a directory with CAFA format or a FASTA file.")


def load_cafa5_auto(path: Union[str, Path]) -> ProteinDataset:
    """
    Automatically load CAFA5 dataset (backward compatibility wrapper).
    
    Args:
        path (Union[str, Path]): Path to either a directory or FASTA file.
            
    Returns:
        ProteinDataset: ProteinDataset object containing the CAFA5 dataset.
    """
    return load_cafa_auto(path, version="5")


def load_cafa6_auto(path: Union[str, Path]) -> ProteinDataset:
    """
    Automatically load CAFA6 dataset.
    
    Args:
        path (Union[str, Path]): Path to either a directory or FASTA file.
            
    Returns:
        ProteinDataset: ProteinDataset object containing the CAFA6 dataset.
    """
    return load_cafa_auto(path, version="6")


if __name__ == "__main__":
    # Example usage
    dataset = load_cafa("data/benchmarks/cafa6", version="6")
    print(f"Loaded CAFA6 dataset with {len(dataset.records)} records.")
    print(dataset)