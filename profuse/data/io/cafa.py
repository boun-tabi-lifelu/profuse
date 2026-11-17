import csv
import pandas as pd
from Bio import SeqIO
from pathlib import Path
from profuse.data.dataset import ProteinDataset, ProteinRecord, GOAnnotation
from tqdm import tqdm
from collections import defaultdict
from typing import Optional, Union, Literal, Dict, List
import re
import logging

logger = logging.getLogger(__name__)


CafaVersion = Literal["3", "5", "6"]
OntologyAspect = Literal["MFO", "BPO", "CCO"]
CafaTestTargets = Literal["annotated", "superset"]


def _build_dataset_from_cafa(
    sequences: Dict[str, str],
    uid_to_go: Dict[str, List[GOAnnotation]],
    uid_to_taxon: Optional[Dict[str, str]] = None,
    *,
    split: str,
    cafa_version: CafaVersion,
    name_suffix: str = "",
) -> ProteinDataset:
    """
    Common utility: build a ProteinDataset from CAFA-style dicts.
    """
    records: Dict[str, ProteinRecord] = {}

    for uid, seq in tqdm(sequences.items(), desc=f"Building {split} records", miniters=int(len(sequences)*0.05)):
        go_annots = uid_to_go.get(uid, [])
        taxon_id = uid_to_taxon.get(uid) if uid_to_taxon is not None else None

        records[uid] = ProteinRecord(
            uid=uid,
            sequence=seq,
            go_annotations=go_annots,
            taxon_id=taxon_id,
            metadata={
                "split": split,
                "cafa_version": cafa_version,
            },
        )

    dataset = ProteinDataset(records=records)
    dataset.metadata["name"] = f"cafa{cafa_version}{name_suffix}"
    dataset.metadata["type"] = "sequence"
    dataset.metadata["cafa_version"] = cafa_version
    return dataset


def _resolve_cafa_test_dir(path: Path) -> Path:
    # CAFA3/CAFA5 ship "Test (Targets)/"; the CAFA6 Kaggle release ships "Test/".
    for candidate in (path / "Test (Targets)", path / "Test(Targets)", path / "Test"):
        if candidate.exists():
            return candidate
    return path / "Test (Targets)"


def _load_cafa_test_annotations(
    test_terms_file: Path,
    *,
    version: CafaVersion,
    dataset_root: Path,
) -> Dict[str, List[GOAnnotation]]:
    uid_to_go_test: Dict[str, List[GOAnnotation]] = defaultdict(list)

    if not test_terms_file.exists():
        return uid_to_go_test

    preview_df = pd.read_csv(test_terms_file, sep="\t", dtype=str, header=None)
    if preview_df.empty:
        return uid_to_go_test

    first_cell = str(preview_df.iloc[0, 0]).strip().lower()
    if first_cell == "entryid":
        test_df = pd.read_csv(test_terms_file, sep="\t", dtype=str)
    else:
        n_cols = preview_df.shape[1]
        if n_cols >= 3:
            preview_df.columns = ["EntryID", "term", "aspect", *[f"extra_{i}" for i in range(n_cols - 3)]]
        elif n_cols == 2:
            preview_df.columns = ["EntryID", "term"]
        else:
            raise ValueError(f"Unsupported CAFA test terms format in {test_terms_file}")
        test_df = preview_df

    has_aspect = "aspect" in test_df.columns and test_df["aspect"].notna().any()
    aspect_mapping = _get_aspect_mapping(version) if has_aspect else None
    go_ontology = None
    if not has_aspect:
        for go_path in (dataset_root / "go.obo", dataset_root / "go-basic.obo"):
            if go_path.exists():
                from profuse.data.goontology import GOOntology
                go_ontology = GOOntology().load(obo_file=go_path)
                break

    for _, row in tqdm(
        test_df.iterrows(),
        total=len(test_df),
        desc="Building GO annotations (test)",
        miniters=max(1, int(len(test_df) * 0.05)),
    ):
        uid = row["EntryID"]
        term = row["term"]
        if not isinstance(term, str) or not term.startswith("GO:"):
            continue

        aspect = None
        if has_aspect and aspect_mapping is not None:
            aspect = aspect_mapping.get(str(row.get("aspect")))
        elif go_ontology is not None:
            aspect = go_ontology.aspect_of(term)

        uid_to_go_test[uid].append(GOAnnotation(term_id=term, aspect=aspect))

    return uid_to_go_test


def _maybe_attach_cafa_test_split(
    train_ds: ProteinDataset,
    *,
    dataset_root: Path,
    version: CafaVersion,
    test_targets: CafaTestTargets,
) -> ProteinDataset:
    test_dir = _resolve_cafa_test_dir(dataset_root)
    test_fasta = test_dir / "testsuperset.fasta"
    test_terms = test_dir / "test_terms.tsv"

    if not test_fasta.exists():
        if test_targets == "superset":
            logger.info("CAFA%s has no testsuperset.fasta under %s; returning train-only dataset", version, test_dir)
        return train_ds

    test_seqs = load_cafa_fasta(test_fasta, version=version if version in {"5", "6"} else None)
    uid_to_go_test = _load_cafa_test_annotations(test_terms, version=version, dataset_root=dataset_root)

    test_sequences = test_seqs.get_sequences()
    annotated_test_ids = set(uid_to_go_test.keys())

    if test_targets == "annotated":
        if not annotated_test_ids:
            logger.info(
                "CAFA%s has no released test annotations; skipping test split because test_targets=annotated",
                version,
            )
            return train_ds
        test_sequences = {
            uid: seq
            for uid, seq in test_sequences.items()
            if uid in annotated_test_ids
        }
        logger.info(
            "CAFA%s test split using annotated targets only: %d/%d proteins retained",
            version,
            len(test_sequences),
            len(test_seqs.records),
        )
    else:
        logger.info(
            "CAFA%s test split using full inference superset: %d proteins (%d annotated)",
            version,
            len(test_sequences),
            len(annotated_test_ids),
        )

    if not test_sequences:
        return train_ds

    test_ds = _build_dataset_from_cafa(
        sequences=test_sequences,
        uid_to_go=uid_to_go_test,
        uid_to_taxon=None,
        split="test",
        cafa_version=version,
        name_suffix="_test",
    )
    return train_ds + test_ds


# ---------------------------------------------------------------------------
# CAFA 5 & 6 (full directory format)
# ---------------------------------------------------------------------------

def load_cafa(
    path: Union[str, Path],
    version: Optional[Literal["5", "6"]] = None,
    test_targets: CafaTestTargets = "annotated",
) -> ProteinDataset:
    """
    Load CAFA5/6 dataset from a directory containing:

        Train/train_sequences.fasta
        Train/train_terms.tsv
        Train/train_taxonomy.tsv

    Version handling:
    - If `version` is None, auto-detect between "5" and "6".
    - Aspects are normalized to:
        * "BPO", "MFO", "CCO"
    """
    path = Path(path)
    train_dir = path / "Train"
    fasta_file = train_dir / "train_sequences.fasta"
    go_term_file = train_dir / "train_terms.tsv"
    taxonomy_file = train_dir / "train_taxonomy.tsv"

    if not fasta_file.exists():
        raise FileNotFoundError(f"train_sequences.fasta not found under {train_dir}")
    if not go_term_file.exists():
        raise FileNotFoundError(f"train_terms.tsv not found under {train_dir}")
    if not taxonomy_file.exists():
        raise FileNotFoundError(f"train_taxonomy.tsv not found under {train_dir}")

    # Detect version if needed
    if version is None:
        version = _detect_cafa_version(go_term_file, taxonomy_file)
        logger.info("Auto-detected CAFA version: %s", version)

    # Load sequences (UniProt IDs as keys)
    seq_records = load_cafa_fasta(fasta_file)


    # Taxonomy differs slightly: CAFA5 has header, CAFA6 doesn't
    if version == "5":
        taxonomy_df = pd.read_csv(taxonomy_file, sep="\t", dtype=str)
        uid_to_tax = dict(zip(taxonomy_df["EntryID"], taxonomy_df["taxonomyID"]))
    else:  # "6"
        taxonomy_df = pd.read_csv(
            taxonomy_file,
            sep="\t",
            header=None,
            names=["EntryID", "taxonomyID"],
            dtype=str,
        )
        uid_to_tax = dict(zip(taxonomy_df["EntryID"], taxonomy_df["taxonomyID"]))

    # Load GO annotations with version-specific aspect mapping
    terms_df = pd.read_csv(go_term_file, sep="\t", dtype=str)
    aspect_mapping = _get_aspect_mapping(version)

    uid_to_go: Dict[str, List[GOAnnotation]] = defaultdict(list)
    for _, row in tqdm(terms_df.iterrows(), total=len(terms_df), desc="Building GO annotations", miniters=int(len(terms_df)*0.05)):
        uid = row["EntryID"]
        term = row["term"]
        aspect_raw = row.get("aspect")

        if not isinstance(term, str) or not term.startswith("GO:"):
            continue

        standard_aspect = aspect_mapping.get(str(aspect_raw))
        if standard_aspect is None:
            logger.warning("Unknown aspect '%s' for %s – skipping", aspect_raw, term)
            continue

        uid_to_go[uid].append(GOAnnotation(term_id=term, aspect=standard_aspect))

    # Build train dataset
    train_ds = _build_dataset_from_cafa(
        sequences=seq_records.get_sequences(),
        uid_to_go=uid_to_go,
        uid_to_taxon=uid_to_tax,
        split="train",
        cafa_version=version,
    )
    dataset = _maybe_attach_cafa_test_split(
        train_ds,
        dataset_root=path,
        version=version,
        test_targets=test_targets,
    )
    dataset.metadata["name"] = f"cafa{version}"
    dataset.metadata["type"] = "sequence"
    dataset.metadata["cafa_version"] = version
    dataset.metadata["test_targets"] = test_targets
    return dataset


def load_cafa5(path: Union[str, Path], test_targets: CafaTestTargets = "annotated") -> ProteinDataset:
    """Backward-compatible convenience wrapper for CAFA5."""
    return load_cafa(path, version="5", test_targets=test_targets)


def load_cafa6(path: Union[str, Path], test_targets: CafaTestTargets = "annotated") -> ProteinDataset:
    """Convenience wrapper for CAFA6."""
    return load_cafa(path, version="6", test_targets=test_targets)


def load_cafa_files(
    fasta_file: Union[str, Path],
    go_term_file: Union[str, Path],
    taxonomy_file: Optional[Union[str, Path]] = None,
    version: Optional[Literal["5", "6"]] = None,
    split: str = "train",
) -> ProteinDataset:
    """
    Load CAFA dataset from individual file paths.
    
    This is a more flexible alternative to load_cafa() that allows you to
    specify individual file paths instead of a directory structure.
    
    Args:
        fasta_file: Path to sequences FASTA file
        go_term_file: Path to GO terms TSV file (with columns: EntryID, term, aspect)
        taxonomy_file: Path to taxonomy TSV file (optional). If not provided,
                      taxon_id will be None for all records.
        version: CAFA version ("5" or "6"). If None, auto-detected from aspect format.
        split: Split name to assign to all records (default: "train")
        
    Returns:
        ProteinDataset: The loaded dataset
        
    Example:
        >>> dataset = load_cafa_files(
        ...     fasta_file="train_sequences.fasta",
        ...     go_term_file="train_terms.tsv",
        ...     taxonomy_file="train_taxonomy.tsv",  # optional
        ...     version="5"
        ... )
    """
    fasta_file = Path(fasta_file)
    go_term_file = Path(go_term_file)
    
    if not fasta_file.exists():
        raise FileNotFoundError(f"FASTA file not found: {fasta_file}")
    if not go_term_file.exists():
        raise FileNotFoundError(f"GO term file not found: {go_term_file}")
    
    has_taxonomy = taxonomy_file is not None and Path(taxonomy_file).exists()
    
    # Detect version if not provided
    if version is None:
        if has_taxonomy:
            version = _detect_cafa_version(go_term_file, Path(taxonomy_file))
        else:
            version = _detect_cafa_version_from_terms(go_term_file)
        logger.info("Auto-detected CAFA version: %s", version)
    
    # Load sequences
    seq_records = load_cafa_fasta(fasta_file)
    
    # Load taxonomy if available
    uid_to_tax: Dict[str, str] = {}
    if has_taxonomy:
        taxonomy_file = Path(taxonomy_file)
        if version == "5":
            taxonomy_df = pd.read_csv(taxonomy_file, sep="\t", dtype=str)
            uid_to_tax = dict(zip(taxonomy_df["EntryID"], taxonomy_df["taxonomyID"]))
        else:  # "6"
            taxonomy_df = pd.read_csv(
                taxonomy_file,
                sep="\t",
                header=None,
                names=["EntryID", "taxonomyID"],
                dtype=str,
            )
            uid_to_tax = dict(zip(taxonomy_df["EntryID"], taxonomy_df["taxonomyID"]))
    else:
        logger.info("No taxonomy file provided - taxon_id will be None for all records")
    
    # Load GO annotations with version-specific aspect mapping
    terms_df = pd.read_csv(go_term_file, sep="\t", dtype=str)
    aspect_mapping = _get_aspect_mapping(version)
    
    uid_to_go: Dict[str, List[GOAnnotation]] = defaultdict(list)
    for _, row in tqdm(terms_df.iterrows(), total=len(terms_df), desc="Building GO annotations", miniters=int(len(terms_df)*0.05)):
        uid = row["EntryID"]
        term = row["term"]
        aspect_raw = row.get("aspect")
        
        if not isinstance(term, str) or not term.startswith("GO:"):
            continue
        
        standard_aspect = aspect_mapping.get(str(aspect_raw))
        if standard_aspect is None:
            logger.warning("Unknown aspect '%s' for %s – skipping", aspect_raw, term)
            continue
        
        uid_to_go[uid].append(GOAnnotation(term_id=term, aspect=standard_aspect))
    
    # Build dataset
    dataset = _build_dataset_from_cafa(
        sequences=seq_records.get_sequences(),
        uid_to_go=uid_to_go,
        uid_to_taxon=uid_to_tax if uid_to_tax else None,
        split=split,
        cafa_version=version,
    )
    return dataset


# ---------------------------------------------------------------------------
# CAFA3 (different layout)
# ---------------------------------------------------------------------------

def load_cafa3(
    path: Union[str, Path],
    test_targets: CafaTestTargets = "annotated",
) -> ProteinDataset:
    """
    Load CAFA3 dataset.

    Expected structure:
        Train/uniprot_sprot_exp.fasta
        Train/uniprot_sprot_exp.txt
        Test (Targets)/testsuperset.fasta
        Test (Targets)/test_terms.tsv

    By default, the test split keeps only proteins that have annotations in
    `test_terms.tsv`. Use `test_targets="superset"` to keep the full test
    superset for inference-only workflows.

    Aspect is not provided for CAFA3 train; we store aspect=None there.
    """
    path = Path(path)
    # --- Train ---
    train_fasta = path / "Train" / "uniprot_sprot_exp.fasta"
    train_terms = path / "Train" / "uniprot_sprot_exp.txt"

    if not train_fasta.exists() or not train_terms.exists():
        raise FileNotFoundError(
            f"CAFA3 train files not found under {path / 'Train'} "
            f"(expected uniprot_sprot_exp.fasta / uniprot_sprot_exp.txt)"
        )

    train_seqs = load_cafa_fasta(train_fasta)

    aspect_mapping = _get_aspect_mapping(3)

    train_df = pd.read_csv(train_terms, sep="\t", header=None, dtype=str)
    train_df.columns = ["EntryID", "term", "aspect"]


    uid_to_go_train: Dict[str, List[GOAnnotation]] = defaultdict(list)
    for _, row in tqdm(train_df.iterrows(), total=len(train_df), desc="Building GO annotations (train)", miniters=int(len(train_df)*0.05)):
        uid = row["EntryID"]
        term = row["term"]
        aspect = aspect_mapping.get(row["aspect"], None)

        if isinstance(term, str) and term.startswith("GO:"):
            uid_to_go_train[uid].append(GOAnnotation(term_id=term, aspect=aspect))

    train_ds = _build_dataset_from_cafa(
        sequences=train_seqs.get_sequences(),
        uid_to_go=uid_to_go_train,
        uid_to_taxon=None,
        split="train",
        cafa_version="3",
        name_suffix="_train",
    )

    dataset = _maybe_attach_cafa_test_split(
        train_ds,
        dataset_root=path,
        version="3",
        test_targets=test_targets,
    )
    dataset.metadata["name"] = "cafa3"
    dataset.metadata["type"] = "sequence"
    dataset.metadata["cafa_version"] = "3"
    dataset.metadata["test_targets"] = test_targets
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


def _detect_cafa_version_from_terms(go_term_file: Path) -> str:
    """
    Auto-detect CAFA version by examining the aspect format in terms file.
    
    CAFA5 uses: BPO, MFO, CCO
    CAFA6 uses: P, F, C
    
    Args:
        go_term_file: Path to train_terms.tsv
        
    Returns:
        str: "5" or "6"
    """
    terms_df = pd.read_csv(go_term_file, sep="\t", nrows=10)
    sample_aspects = terms_df["aspect"].unique()
    
    if any(aspect in ["BPO", "MFO", "CCO"] for aspect in sample_aspects):
        return "5"
    elif any(aspect in ["P", "F", "C"] for aspect in sample_aspects):
        return "6"
    else:
        logger.warning("Could not determine CAFA version from aspects %s, defaulting to 5", sample_aspects)
        return "5"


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

def write_cafa(dataset: ProteinDataset, path: str, version: Literal["5", "6"] = "5"):
    """
    Write CAFA dataset to a tab-separated file.

    EntryID is record.uid, not the dataset's dict key: a merged dataset stores the later
    copy of a protein listed in several splits under <uid>_1, but it is the same protein.
    Each (EntryID, term, aspect) row is written once.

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
        written = set()
        for rec in dataset.records.values():
            unique_annotations = set((rec.uid, ann.term_id, aspect_mapping.get(ann.aspect, ann.aspect)) for ann in rec.go_annotations)
            for ann in unique_annotations - written:
                writer.writerow(list(ann))
            written |= unique_annotations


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

    # Auto-detect version from first sequence if not specified
    current_version = version
    if current_version is None:
        # Read just the first sequence to detect version
        first_record = next(SeqIO.parse(fasta_path, "fasta"), None)
        if first_record is None:
            return ProteinDataset()
        current_version = "5" if re.match(r'^[A-Z0-9]+\s+(?:sp|tr)\|', first_record.description) else "6"
        print(f"Auto-detected CAFA FASTA version: {current_version}")
    
    for seq_record in tqdm(SeqIO.parse(fasta_path, "fasta"), desc="Loading FASTA sequences"):
        # Parse the FASTA header
        header = seq_record.description
        seq_id = seq_record.id
                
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
        # CAFA5 pattern: Handle both Swiss-Prot (sp|) and TrEMBL (tr|)
        # >P20536 sp|P20536|UNG_VACCC Protein Name OS=...
        # >tr|A0A0C5B5G6|A0A0C5B5G6_HUMAN Protein Name OS=...
        name_match = re.search(r'(?:sp|tr)\|[^|]+\|[^\s]+\s+(.+?)\s+OS=', header)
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


def load_cafa_auto(
    path: Union[str, Path],
    version: Optional[Literal["5", "6"]] = None,
    test_targets: CafaTestTargets = "annotated",
) -> ProteinDataset:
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
        return load_cafa(str(path), version=version, test_targets=test_targets)
    elif path.is_file() and path.suffix.lower() in ['.fasta', '.fa', '.fas']:
        # Single FASTA file - use FASTA-only loader
        return load_cafa_fasta(path, version=version)
    else:
        raise ValueError(f"Invalid path: {path}. Must be either a directory with CAFA format or a FASTA file.")


def load_cafa5_auto(
    path: Union[str, Path],
    test_targets: CafaTestTargets = "annotated",
) -> ProteinDataset:
    """
    Automatically load CAFA5 dataset (backward compatibility wrapper).
    
    Args:
        path (Union[str, Path]): Path to either a directory or FASTA file.
            
    Returns:
        ProteinDataset: ProteinDataset object containing the CAFA5 dataset.
    """
    return load_cafa_auto(path, version="5", test_targets=test_targets)


def load_cafa6_auto(
    path: Union[str, Path],
    test_targets: CafaTestTargets = "annotated",
) -> ProteinDataset:
    """
    Automatically load CAFA6 dataset.
    
    Args:
        path (Union[str, Path]): Path to either a directory or FASTA file.
            
    Returns:
        ProteinDataset: ProteinDataset object containing the CAFA6 dataset.
    """
    return load_cafa_auto(path, version="6", test_targets=test_targets)

def filter_to_cafa5_proteins(train_path: Union[str, Path], test_path: Union[str, Path]) -> set[str]:
    """
    Get the set of protein IDs from CAFA5 train and test FASTA files.
    
    Args:
        train_path: Path to the train sequences FASTA file
        test_path: Path to the test sequences FASTA file
        
    Returns:
        set: Set of UniProt protein IDs from both train and test sets
    """
    # Load train sequences
    train_dataset = load_cafa_fasta(train_path, version="5")
    
    # Load test sequences
    test_dataset = load_cafa_fasta(test_path, version="5")
    
    # Get protein IDs from both datasets
    train_proteins = set(train_dataset.records.keys())
    test_proteins = set(test_dataset.records.keys())
    
    # Combine both sets
    all_proteins = train_proteins | test_proteins
    
    return all_proteins


if __name__ == "__main__":
    # Check individual datasets
    train = load_cafa_fasta("cafa5/Train/train_sequences.fasta")
    test = load_cafa_fasta("cafa5/Test (Targets)/testsuperset.fasta")

    print(f"Train proteins: {len(train.records)}")
    print(f"Test proteins: {len(test.records)}")
    print(f"Union should be: {len(set(train.records.keys()) | set(test.records.keys()))}")    
    print(len(filter_to_cafa5_proteins("cafa5/Train/train_sequences.fasta", "cafa5/Test (Targets)/testsuperset.fasta")))
    
