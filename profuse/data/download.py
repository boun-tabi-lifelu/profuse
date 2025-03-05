import os
import logging
import urllib.request
import tarfile
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Set, Optional
from graphein.ml import ProteinGraphDataset
import subprocess
import re

logger = logging.getLogger(__name__)

def fetch_dataset(uniprot_version: str, evidence_codes: List[str]):
    """
    Download protein data from UniProt and corresponding structures.
    
    Args:
        uniprot_version: UniProt release version (e.g., '2023_01')
        evidence_codes: List of GO evidence codes to filter by
    
    Returns:
        Path: Path to the filtered and processed dataset
    """
    logger.info(f"Downloading UniProt {uniprot_version} data...")
    dat_file = download_uniprot_release(uniprot_version)
    
    logger.info("Filtering by GO evidence codes...")
    evidence_codes_set = set(evidence_codes)
    filtered_file = dat_file.parent / f"filtered_{dat_file.name}"
    filter_proteins_by_evidence(dat_file, filtered_file, evidence_codes_set)
    
    logger.info("Converting to structured format...")
    df = parse_uniprot_dat_to_dataframe(filtered_file)
    output_csv = filtered_file.parent / "filtered_go_annotations.csv"
    df.to_csv(output_csv, index=False)
    
    logger.info("Fetching corresponding structure data...")
    structure_dir = filtered_file.parent / "structures"
    download_afdb_structures(output_csv, structure_dir / "afdb")
    download_pdb_structures(output_csv, structure_dir / "pdb")
    
    return output_csv

def filter_proteins_by_evidence(input_file: Path, output_file: Path, evidence_codes: Set[str]):
    """
    Extracts protein entries with specified Gene Ontology (GO) annotations and evidence codes.

    Args:
        input_file: Path to the input UniProt .dat file
        output_file: Path to write filtered entries
        evidence_codes: Set of valid evidence codes (e.g., {"EXP", "IDA", "IPI"})
    """
    logger.info(f"Filtering proteins with evidence codes: {evidence_codes}")
    
    with open(input_file, 'r') as infile, open(output_file, 'w') as outfile:
        protein_entry = ""
        has_valid_go_annotation = False

        for line in infile:
            if line.startswith("ID"):  # Start of a new protein entry
                if has_valid_go_annotation:
                    outfile.write(protein_entry + "\n" + "-"*50 + "\n")
                
                protein_entry = line
                has_valid_go_annotation = False
            else:
                protein_entry += line

            if line.startswith("DR   GO;"):
                evidence_code = line.split(";")[-1].split(":")[0].strip()
                if evidence_code in evidence_codes:
                    has_valid_go_annotation = True

        # Write the last entry if valid
        if has_valid_go_annotation:
            outfile.write(protein_entry + "\n" + "-"*50 + "\n")

    logger.info(f"Filtered proteins written to {output_file}")

def parse_uniprot_dat_to_dataframe(input_file: Path) -> pd.DataFrame:
    """
    Parses a UniProt .dat file and extracts key information into a DataFrame.

    Args:
        input_file: Path to the input UniProt .dat file

    Returns:
        pd.DataFrame with columns:
            - ID: Accession ID
            - AFDB: AlphaFoldDB ID
            - PDB: PDB IDs (semicolon separated)
            - TAXONOMY: Taxonomy IDs (semicolon seperated)
            - GO ANNOTATIONS: GO annotations
            - EVIDENCE CODES: Evidence codes
            - SEQUENCE: Protein sequence
    """
    logger.info(f"Parsing UniProt data from {input_file}")
    
    # Initialize lists for data
    ids, afdb_ids, pdb_codes = [], [], []
    taxonomies = []
    go_annotations, evidence_codes, sequences = [], [], []
    
    with open(input_file, 'r') as infile:
        protein_entry = ""
        entry_id = ""
        afdb_id = ""
        pdb_code_list = []
        taxonomy_list = []
        go_annotation_list = []
        evidence_code_list = []
        sequence = ""
        
        for line in infile:
            if line.startswith("ID"):  # New entry
                if protein_entry:  # Process previous entry
                    ids.append(entry_id)
                    afdb_ids.append(afdb_id)
                    pdb_codes.append("; ".join(pdb_code_list))
                    taxonomies.append("; ".join(taxonomy_list))
                    go_annotations.append("; ".join(go_annotation_list))
                    evidence_codes.append("; ".join(evidence_code_list))
                    sequences.append(sequence.replace(" ", "").replace("\n", ""))
                
                # Reset for new entry
                protein_entry = line
                entry_id = ""
                afdb_id = ""
                pdb_code_list = []
                taxonomy_list = []
                go_annotation_list = []
                evidence_code_list = []
                sequence = ""
            
            protein_entry += line
            
            if line.startswith("AC") and not entry_id:
                entry_id = line.split()[1].replace(";", "")
                
            elif line.startswith("DR   AlphaFoldDB;"):
                afdb_id = line.split(";")[1].strip()
                
            elif line.startswith("DR   GO;"):
                parts = line.split(";")
                go_annotation = parts[1].strip()
                evidence_code = parts[-1].split(":")[0].strip()
                go_annotation_list.append(go_annotation)
                evidence_code_list.append(evidence_code)

            elif line.startswith("DR   PDB;"):
                pdb_code = line.split(";")[1].strip()
                pdb_code_list.append(pdb_code)
            
            elif line.startswith("SQ   SEQUENCE"):
                sequence = ""
            elif line.startswith("     "):
                sequence += line.strip()
            
            elif "NCBI_TaxID=" in line:
                match = re.search(r"(NCBI_TaxID=\d+)", line)
                if match:
                    taxonomy_list.append(match.group(1))  
        
        # Process final entry
        if protein_entry:
            ids.append(entry_id)
            afdb_ids.append(afdb_id)
            pdb_codes.append("; ".join(pdb_code_list))
            taxonomies.append("; ".join(taxonomy_list))
            go_annotations.append("; ".join(go_annotation_list))
            evidence_codes.append("; ".join(evidence_code_list))
            sequences.append(sequence.replace(" ", "").replace("\n", ""))

    # Create DataFrame
    df = pd.DataFrame({
        "ID": ids,
        "AFDB": afdb_ids,
        "PDB": pdb_codes,
        "TAXONOMY": taxonomies,
        "GO ANNOTATIONS": go_annotations,
        "EVIDENCE CODES": evidence_codes,
        "SEQUENCE": sequences,
    })
    
    # Clean up empty values
    df['AFDB'] = df['AFDB'].replace("", np.nan)
    df['PDB'] = df['PDB'].replace("", np.nan)
    
    logger.info(f"Parsed {len(df)} protein entries")
    return df

def download_uniprot_release(release_date: str, base_path: str = None) -> Path:
    """
    Downloads and extracts a specified UniProt release archive from the UniProt FTP server.

    Args:
        release_date: The release date of the UniProt database in the format 'YYYY_MM'.
            Example: '2024_04' represents the April 2024 release.
        base_path: Optional base directory path for downloads. If None, uses current directory.

    Returns:
        Path: Path to the extracted and renamed data file.

    Raises:
        Exception: If download, extraction, or file operations fail.
    """
    base_url = "https://ftp.uniprot.org/pub/databases/uniprot/previous_releases/release-"
    tar_file_name = f"uniprot_sprot-only{release_date}.tar.gz"
    download_url = f"{base_url}{release_date}/knowledgebase/{tar_file_name}"

    # Create a folder for the release
    if base_path is None:
        base_path = os.getcwd()
    
    release_dir = Path(base_path) / f"uniprot_release_{release_date}"
    release_dir.mkdir(parents=True, exist_ok=True)

    tar_file_path = release_dir / tar_file_name
    dat_file_name = "uniprot_sprot.dat.gz"
    renamed_dat_file_name = f"uniprot_sprot_{release_date}.dat.gz"
    renamed_dat_file_path = release_dir / renamed_dat_file_name

    # Step 1: Download the tar.gz file
    try:
        logger.info(f"Downloading {tar_file_name} from {download_url}...")
        urllib.request.urlretrieve(download_url, tar_file_path)
        logger.info(f"Downloaded {tar_file_name} to {tar_file_path}.")
    except Exception as e:
        logger.error(f"Failed to download {tar_file_name}. Error: {e}")
        raise

    # Step 2: Extract the .dat.gz file from the tar.gz file
    try:
        logger.info(f"Extracting {dat_file_name} from {tar_file_path}...")
        with tarfile.open(tar_file_path, "r:gz") as tar:
            # Extract only the uniprot_sprot.dat.gz file
            for member in tar.getmembers():
                if dat_file_name in member.name:
                    member.name = os.path.basename(member.name)  # Prevent directory traversal issues
                    tar.extract(member, release_dir)
                    os.rename(release_dir / dat_file_name, renamed_dat_file_path)
                    logger.info(f"Extracted and renamed {dat_file_name} to {renamed_dat_file_name}.")
                    break
            else:
                raise FileNotFoundError(f"{dat_file_name} not found in {tar_file_name}.")
    except Exception as e:
        logger.error(f"Failed to extract {dat_file_name}. Error: {e}")
        raise

    # Step 3: Delete the tar.gz file
    try:
        tar_file_path.unlink()
        logger.info(f"Deleted {tar_file_name}.")
    except Exception as e:
        logger.warning(f"Failed to delete {tar_file_name}. Error: {e}")

    # Step 4: Extract the .dat.gz file
    try:
        logger.info(f"Extracting {renamed_dat_file_name} using gunzip...")
        subprocess.run(["gunzip", str(renamed_dat_file_path)], check=True)
        extracted_dat_file_path = renamed_dat_file_path.with_suffix('')  # Remove .gz extension
        logger.info(f"Extracted {renamed_dat_file_name} to {extracted_dat_file_path}.")
    except Exception as e:
        logger.error(f"Failed to extract {renamed_dat_file_name}. Error: {e}")
        raise
    return extracted_dat_file_path


def download_afdb_structures(filtered_csv: Path, output_dir: Path):
    """
    Downloads AlphaFoldDB structures based on UniProt IDs.

    Args:
        filtered_csv: Path to the filtered GO annotations CSV file
        output_dir: Directory to save AFDB structures
    """
    logger.info("Reading filtered GO annotations for AFDB...")
    df = pd.read_csv(filtered_csv)
    
    uniprot_ids = df['ID'].dropna().unique().tolist()

    if not uniprot_ids:
        logger.warning("No valid UniProt IDs found for AlphaFoldDB.")
        return

    logger.info("Downloading AlphaFoldDB structures...")
    ds = ProteinGraphDataset(
        root=output_dir,
        uniprot_ids=uniprot_ids,
        pdb_codes=None  # download only afdb structures
    )
    logger.info(f"AlphaFoldDB structures saved in {output_dir}")

def download_pdb_structures(filtered_csv: Path, output_dir: Path):
    """
    Downloads PDB structures based on PDB codes.

    Args:
        filtered_csv: Path to the filtered GO annotations CSV file
        output_dir: Directory to save PDB structures
    """
    logger.info("Reading filtered GO annotations for PDB...")
    df = pd.read_csv(filtered_csv)
    
    pdb_codes = df['PDB'].str.replace(' ', '', regex=True).str.split(';').explode().dropna().unique().tolist()

    if not pdb_codes:
        logger.warning("No valid PDB codes found.")
        return

    logger.info("Downloading PDB structures...")
    ds = ProteinGraphDataset(
        root=output_dir,
        uniprot_ids=None,  # download only PDB structures
        pdb_codes=pdb_codes
    )

    logger.info(f"PDB structures saved in {output_dir}")