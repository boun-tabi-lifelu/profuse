import csv
import logging
import zipfile
from typing import Dict, Union, Iterable
from pathlib import Path
from profuse.data.dataset import ProteinDataset, ProteinRecord, GOAnnotation, StructureInfo
from Bio import SeqIO
from tqdm import tqdm
from collections import defaultdict


logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def normalize_pdbch_uid(raw_uid: str) -> str:
    """
    Convert PDBCH-style IDs to dataset UID format:
    1ABC-A -> 1abc_A
    """
    token = str(raw_uid).strip().split()[0]
    token = token[1:] if token.startswith(">") else token
    if "-" not in token:
        return token.strip().lower()
    pdb, chain = token.split("-", 1)
    return f"{pdb.lower()}_{chain}"


def _load_pdbch_sequence_map(data_dir: Path) -> Dict[str, str]:
    """
    Load sequences from available PDBCH FASTA files and map them to dataset UIDs.
    """
    fasta_candidates = [
        data_dir / "nrPDB-GO_sequences.fasta",
        data_dir / "nrPDB-GO_train_sequences.fasta",
        data_dir / "nrPDB-GO_valid_sequences.fasta",
        data_dir / "nrPDB-GO_test_sequences.fasta",
        data_dir / "train" / "train_sequences.fasta",
        data_dir / "valid" / "valid_sequences.fasta",
        data_dir / "test" / "test_sequences.fasta",
    ]

    seq_by_uid: Dict[str, str] = {}
    for fasta_path in fasta_candidates:
        if not fasta_path.exists():
            continue

        loaded = 0
        for seq_record in SeqIO.parse(str(fasta_path), "fasta"):
            uid = normalize_pdbch_uid(seq_record.id)
            seq = str(seq_record.seq).strip()
            if uid and seq:
                seq_by_uid[uid] = seq
                loaded += 1

        logger.info("Loaded %d sequences from %s", loaded, fasta_path)

    return seq_by_uid

def load_pdbch_fasta(fasta_path: Union[str, Path]) -> Dict[str, str]:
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

    records: Dict[str, str] = {}
    for seq_record in tqdm(SeqIO.parse(str(fasta_path), "fasta"), desc="Loading FASTA sequences"):
        uid = normalize_pdbch_uid(seq_record.id)
        seq = str(seq_record.seq).strip()
        if uid and seq:
            records[uid] = seq
    return records



def _iter_pdb_members(zf: zipfile.ZipFile) -> Iterable[zipfile.ZipInfo]:
    for info in zf.infolist():
        # skip directories
        if info.is_dir():
            continue
        name = info.filename
        # zip paths always use '/' separators
        if name.lower().endswith(".pdb"):
            yield info

def _extract_pdb_zips(data_dir: Path) -> None:
    """Extract train.zip, val.zip, test.zip flat into data_dir/pdb/.

    Files land as: pdb/{PDB}-{CHAIN}_{row_idx}.pdb  (original zip filename, no subdir).
    e.g. pdb/2CBT-A_7208.pdb
    """
    pdb_dir = data_dir / "pdb"
    pdb_dir.mkdir(parents=True, exist_ok=True)
    zip_names = ["train.zip", "valid.zip", "test.zip"]

    # Already extracted heuristic: any .pdb files present in flat pdb_dir
    if any(pdb_dir.glob("*.pdb")):
        logger.info(f"PDB chain files already present: {pdb_dir}")
        return

    for zip_name in zip_names:
        zip_path = data_dir / zip_name
        if not zip_path.exists():
            zip_path = data_dir / "GeneOntology" / zip_name
        if not zip_path.exists():
            logger.warning(f"Missing zip: {zip_path} (skip)")
            continue

        logger.info(f"Extracting {zip_path} → {pdb_dir} (flat)")
        with zipfile.ZipFile(zip_path, "r") as zf:
            for info in _iter_pdb_members(zf):
                base = Path(info.filename).name   # strip any leading train/ dir component
                out_path = pdb_dir / base
                if out_path.exists() and out_path.stat().st_size > 0:
                    continue
                with zf.open(info, "r") as rf, open(out_path, "wb") as wf:
                    wf.write(rf.read())

    n = sum(1 for _ in pdb_dir.glob("*.pdb"))
    logger.info(f"Done. Total .pdb files in {pdb_dir}: {n}")



def load_pdbch(path: str) -> ProteinDataset:
    """
    Load PDBCH dataset from a tab-separated file.
    PDBCH dataset has a specific format with header sections:
    - GO-terms (molecular_function): List of GO term IDs
    - GO-names (molecular_function): List of GO term names
    - GO-terms (biological_process): List of GO term IDs
    - GO-names (biological_process): List of GO term names
    - GO-terms (cellular_component): List of GO term IDs
    - GO-names (cellular_component): List of GO term names
    - PDB-chain: Protein data with GO annotations
    
    Args:
        path (str): Path to the PDBCH dataset file.
    Returns:
        ProteinDataset: ProteinDataset object containing the PDBCH dataset.
    """
    dataset = ProteinDataset()
    
    # Parse header sections to get GO term mappings
    go_terms = {"MFO": [], "BPO": [], "CCO": []}
    go_names = {"MFO": [], "BPO": [], "CCO": []}

    data_dir = Path(path)

    # ── Extract PDB chain zips if present ──
    _extract_pdb_zips(data_dir)
    pdb_dir = data_dir / "pdb"

    split_files = {
        "train": data_dir / "nrPDB-GO_train.txt",
        "val": data_dir / "nrPDB-GO_valid.txt",
        "test": data_dir / "nrPDB-GO_test.txt"
    }

    # Read split membership
    uid_to_split = {}
    for split, split_path in split_files.items():
        with open(split_path) as f:
            for line in f:
                uid = normalize_pdbch_uid(line.strip())
                uid_to_split[uid] = split

    logger.info(f"Loaded split info for {len(uid_to_split)} proteins")

    seq_by_uid = _load_pdbch_sequence_map(data_dir)

    with open(data_dir / "nrPDB-GO_annot.tsv", "r") as f:
        lines = f.readlines()
    
    current_section = None
    data_start_line = 0
    
    for i, line in enumerate(lines):
        line = line.strip()
        if line.startswith("### GO-terms (molecular_function)"):
            current_section = "MFO"
            continue
        elif line.startswith("### GO-names (molecular_function)"):
            current_section = "MFO_names"
            continue
        elif line.startswith("### GO-terms (biological_process)"):
            current_section = "BPO"
            continue
        elif line.startswith("### GO-names (biological_process)"):
            current_section = "BPO_names"
            continue
        elif line.startswith("### GO-terms (cellular_component)"):
            current_section = "CCO"
            continue
        elif line.startswith("### GO-names (cellular_component)"):
            current_section = "CCO_names"
            continue
        elif line.startswith("### PDB-chain"):
            data_start_line = i 
            break
        
        if current_section and line:
            if current_section == "MFO":
                go_terms["MFO"] = line.split('\t')
            elif current_section == "MFO_names":
                go_names["MFO"] = line.split('\t')
            elif current_section == "BPO":
                go_terms["BPO"] = line.split('\t')
            elif current_section == "BPO_names":
                go_names["BPO"] = line.split('\t')
            elif current_section == "CCO":
                go_terms["CCO"] = line.split('\t')
            elif current_section == "CCO_names":
                go_names["CCO"] = line.split('\t')
    
    
    # Parse the data section — row index determines PDB chain filename
    if data_start_line < len(lines):
        reader = csv.DictReader(lines[data_start_line:], delimiter='\t')
        for row_idx, row in enumerate(reader):
            raw_uid = row["### PDB-chain"].strip()
            pdb, chain = raw_uid.split("-", 1)
            uid = normalize_pdbch_uid(raw_uid)


            # Files are extracted as {PDB}-{CHAIN}_{row_idx}.pdb (flat in pdb/)
            # row_idx is the 0-based data row index from the annotation file
            split = uid_to_split.get(uid)
            pdb_path = None
            if split:
                pdb_filename = f"{raw_uid}_{row_idx}.pdb"
                for candidate_dir in [pdb_dir, data_dir]:
                    candidate = candidate_dir / pdb_filename
                    if candidate.exists():
                        pdb_path = candidate
                        break
            if pdb_path is None:
                if split:
                    logger.warning(f"Skipping: PDB chain file not found for UID {uid} (expected {pdb_filename} in {pdb_dir} or {data_dir})")
                continue
            else:
                st = StructureInfo(
                    source="pdb",
                    structure_id=pdb.lower(),
                    chain=chain,
                    path=str(pdb_path),
                    file_key=f"{raw_uid}_{row_idx}"
                )
            
            annotations = []
            
            # Parse GO annotations for each aspect
            aspect_columns = {
                "MFO": "GO-terms (molecular_function)",
                "BPO": "GO-terms (biological_process)", 
                "CCO": "GO-terms (cellular_component)"
            }
            
            for aspect, column_name in aspect_columns.items():
                go_terms_str = row.get(column_name, "")
                if go_terms_str:
                    term_list = [term.strip() for term in go_terms_str.split(',') if term.strip()]
                    for term in term_list:
                        annotations.append(GOAnnotation(term_id=term, aspect=aspect))
            if split:
                dataset.add_record(
                    ProteinRecord(
                        uid=uid,
                        sequence=seq_by_uid.get(uid),
                        go_annotations=annotations,
                        structures={uid: st},
                        preferred_structure_id=uid,
                        metadata={"split": split},
                    )
                )
            else:
                logger.warning(f"UID {uid} not found in split information; skipping.")

    dataset.metadata['name'] = 'pdbch'
    dataset.metadata['type'] = 'structure'

    # Log summary of structure file coverage
    n_with_path = sum(1 for r in dataset.records.values()
                      for s in r.structures.values() if s.path)
    n_total = len(dataset.records)
    n_missing = n_total - n_with_path
    if n_missing > 0:
        logger.warning(
            f"{n_missing}/{n_total} records have no PDB chain file. "
            f"Ensure train.zip/val.zip/test.zip are present in {data_dir} "
            f"and have been extracted flat into {data_dir / 'pdb'}/."
        )
    else:
        logger.info(f"All {n_total} records have PDB chain file paths set.")

    return dataset

def write_pdbch(dataset: ProteinDataset, path: str):
    """
    Write PDBCH dataset to a tab-separated file with proper header structure.
    PDBCH dataset has a specific format with header sections:
    - GO-terms (molecular_function): List of GO term IDs
    - GO-names (molecular_function): List of GO term names
    - GO-terms (biological_process): List of GO term IDs
    - GO-names (biological_process): List of GO term names
    - GO-terms (cellular_component): List of GO term IDs
    - GO-names (cellular_component): List of GO term names
    - PDB-chain: Protein data with GO annotations
    
    Args:
        dataset (ProteinDataset): ProteinDataset object containing the PDBCH dataset.
        path (str): Path to the output PDBCH dataset file.
    Returns:
        None
    """
    
    # Collect all unique GO terms by aspect
    go_terms_by_aspect = {"MFO": set(), "BPO": set(), "CCO": set()}
    
    for record in dataset.records.values():
        for annotation in record.go_annotations:
            go_terms_by_aspect[annotation.aspect].add(annotation.term_id)
    
    # Convert sets to sorted lists for consistent output
    go_terms = {aspect: sorted(terms) for aspect, terms in go_terms_by_aspect.items()}
    
    # For now, we'll use placeholder names since we don't have GO term names in the dataset
    # In a real implementation, you might want to fetch these from a GO ontology database
    go_names = {
        "MFO": ["molecular_function"] * len(go_terms["MFO"]),
        "BPO": ["biological_process"] * len(go_terms["BPO"]),
        "CCO": ["cellular_component"] * len(go_terms["CCO"])
    }
    
    with open(path, "w", newline="") as f:
        # Write GO terms headers
        f.write("### GO-terms (molecular_function)\n")
        f.write("\t".join(go_terms["MFO"]) + "\n")
        
        f.write("### GO-names (molecular_function)\n")
        f.write("\t".join(go_names["MFO"]) + "\n")
        
        f.write("### GO-terms (biological_process)\n")
        f.write("\t".join(go_terms["BPO"]) + "\n")
        
        f.write("### GO-names (biological_process)\n")
        f.write("\t".join(go_names["BPO"]) + "\n")
        
        f.write("### GO-terms (cellular_component)\n")
        f.write("\t".join(go_terms["CCO"]) + "\n")
        
        f.write("### GO-names (cellular_component)\n")
        f.write("\t".join(go_names["CCO"]) + "\n")
        
        # Write data header
        f.write("### PDB-chain\tGO-terms (molecular_function)\tGO-terms (biological_process)\tGO-terms (cellular_component)\n")
        
        # Write protein data: one row per record.uid (a merged dataset can hold one record
        # per split for the same protein under suffixed dict keys; their terms are merged).
        terms_by_uid: dict[str, dict[str, dict[str, None]]] = {}
        for rec in dataset.records.values():
            # Group GO terms by aspect
            by_aspect = terms_by_uid.setdefault(rec.uid, {"MFO": {}, "BPO": {}, "CCO": {}})
            for ann in rec.go_annotations:
                by_aspect[ann.aspect][ann.term_id] = None

        for uid, by_aspect in terms_by_uid.items():
            go_dict = {aspect: list(terms) for aspect, terms in by_aspect.items()}
            # Write the row
            f.write(f"{uid}\t{','.join(go_dict['MFO'])}\t{','.join(go_dict['BPO'])}\t{','.join(go_dict['CCO'])}\n")
