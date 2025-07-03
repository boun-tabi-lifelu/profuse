import os
import logging
import tarfile
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Set, Optional
from graphein.ml import ProteinGraphDataset
import subprocess
import re
import requests
import tempfile
import shutil
from collections import defaultdict
import sys
from tqdm import tqdm
import gzip


logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s"
)

def cdhit_wrapper(ids, sequences, sim_thresh=0.95, n_jobs=1):
    """
    Cluster sequences using CD-HIT.

    Parameters:
        ids (list): List of protein IDs.
        sequences (list): List of protein sequences.
        sim_thresh (float): Similarity threshold for clustering.
        n_jobs (int): Number of threads for CD-HIT.

    Returns:
        pdb2cluster (dict): Mapping of protein IDs to cluster IDs.
        cluster2pdb (dict): Mapping of cluster IDs to protein IDs.
    """
    assert 0.4 <= sim_thresh <= 1.0, "Similarity threshold must be in [0.4, 1]."

    if sim_thresh < 0.5:
        word_size = 2
    elif sim_thresh < 0.6:
        word_size = 3
    elif sim_thresh < 0.7:
        word_size = 4
    else:
        word_size = 5

    assert shutil.which('cd-hit') is not None, "CD-HIT is not installed. Install it from https://github.com/weizhongli/cdhit"

    n_jobs = max(1, n_jobs)

    cdhit_path = shutil.which('cd-hit')
    assert cdhit_path is not None, "CD-HIT is not installed or not in PATH."

    with tempfile.TemporaryDirectory() as tmpdir:
        in_file = os.path.join(tmpdir, 'in.fasta')
        out_file = os.path.join(tmpdir, 'out.fasta')

        # Write input FASTA
        with open(in_file, 'w') as f:
            for id, seq in zip(ids, sequences):
                f.write(f">{id}\n{seq}\n")

        # Run CD-HIT
        cmd = [
            cdhit_path,
            '-c', str(sim_thresh),
            '-i', in_file,
            '-o', out_file,
            '-n', str(word_size),
            '-T', str(n_jobs),
            '-M', '0'  # Use all available memory
        ]
        print(f"Running CD-HIT: {' '.join(cmd)}")
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        print("CD-HIT finished.")
        print("STDOUT:")
        print(result.stdout.decode())
        print("STDERR:")
        print(result.stderr.decode())

        # Parse CD-HIT .clstr output
        pdb2cluster = {}
        cluster2pdb = defaultdict(list)
        with open(out_file + '.clstr', 'r') as f:
            cluster_id = -1
            for line in f:
                if line.startswith('>Cluster'):
                    cluster_id += 1
                else:
                    pdb_id = line.split('>')[1].split('.')[0]
                    pdb2cluster[pdb_id] = cluster_id
                    cluster2pdb[cluster_id].append(pdb_id)

        return pdb2cluster, cluster2pdb

def filter_redundant_sequences(input_csv: Path, output_csv: Path, sim_thresh=0.95, n_jobs=1) -> pd.DataFrame:
    """
    Filters out redundant sequences from a CSV with 'PDB-CHAIN' as identifier using CD-HIT.

    Args:
        input_csv (Path): Path to CSV with 'ID', 'PDB-CHAIN', and 'SEQUENCE' columns.
        output_csv (Path): Path to save the filtered CSV.
        sim_thresh (float): Similarity threshold (e.g., 0.95).
        n_jobs (int): Number of threads for CD-HIT.

    Returns:
        pd.DataFrame: Filtered DataFrame.
    """

    print(f"Reading input from {input_csv}")
    df = pd.read_csv(input_csv)

    # Use 'PDB-CHAIN' as unique identifier
    ids = df['PDB-CHAIN'].tolist()
    sequences = df['PDB-SEQUENCE'].tolist()

    print(f"Clustering with similarity threshold: {sim_thresh}")
    pdb2cluster, cluster2pdb = cdhit_wrapper(ids, sequences, sim_thresh=sim_thresh, n_jobs=n_jobs)

    # Keep only the first representative per cluster
    kept_ids = [members[0] for members in cluster2pdb.values()]
    filtered_df = df[df['PDB-CHAIN'].isin(kept_ids)].reset_index(drop=True)

    print(f"Original dataset size: {len(df)}")
    print(f"Filtered dataset size: {len(filtered_df)} (kept one per cluster)")

    filtered_df.to_csv(output_csv, index=False)
    print(f"Filtered dataset saved to {output_csv}")

    return filtered_df


def fetch_uniprot(uniprot_version: str, evidence_codes: List[str]):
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
    logger.info(f"Filtered data saved to {output_csv}")
    
    logger.info("Fetching corresponding structure data...")
    structure_dir = filtered_file.parent / "structures"
    # fetch_afdb(output_csv, structure_dir / "afdb")
    # fetch_pdb(output_csv, structure_dir / "pdb")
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
    df['AFDB'] = df['AFDB'].replace("", np.nan).infer_objects()
    df['PDB'] = df['PDB'].replace("", np.nan).infer_objects()
    
    logger.info(f"Parsed {len(df)} protein entries")
    return df

def decompress_gz_file(gz_path):
    gz_path = Path(gz_path)
    output_path = gz_path.with_suffix('')  # remove .gz

    with gzip.open(gz_path, 'rb') as f_in:
        with open(output_path, 'wb') as f_out:
            shutil.copyfileobj(f_in, f_out)

    return output_path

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
        response = requests.get(download_url, stream=True)
        response.raise_for_status()

        total_size = int(response.headers.get("Content-Length", 0))
        block_size = 1024  # 1 KB

        with open(tar_file_path, "wb") as f, tqdm(
            desc=f"Downloading {tar_file_name}",
            total=total_size,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
        ) as progress_bar:
            for chunk in response.iter_content(chunk_size=block_size):
                if chunk:  # skip keep-alive chunks
                    f.write(chunk)
                    progress_bar.update(len(chunk))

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
        extracted_dat_file_path = decompress_gz_file(renamed_dat_file_path)
        logger.info(f"Extracted {renamed_dat_file_name} to {extracted_dat_file_path}.")
    except Exception as e:
        logger.error(f"Failed to extract {renamed_dat_file_name}. Error: {e}")
        raise
    return extracted_dat_file_path

def fetch_afdb(filtered_csv: Path, output_dir: Path):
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
        uniprot_ids=uniprot_ids
    )
    logger.info(f"AlphaFoldDB structures saved in {output_dir}")

def fetch_pdb(filtered_csv: Path, output_dir: Path):
    """
    Downloads PDB structures based on PDB codes.

    Args:
        filtered_csv: Path to the filtered GO annotations CSV file
        output_dir: Directory to save PDB structures
    """
    logger.info("Reading filtered GO annotations for PDB...")
    df = pd.read_csv(filtered_csv)
    df["PDB"] = df["PDB"].astype(str)

    pdb_codes = (
    df["PDB"]
    .str.replace(" ", "", regex=True)
    .str.split(";")
    .explode()
    .dropna()
    .loc[lambda x: x != "nan"]  # remove literal "nan"
    .unique()
    .tolist()
    )

    if not pdb_codes:
        logger.warning("No valid PDB codes found.")
        return

    logger.info("Downloading PDB structures...")
    ds = ProteinGraphDataset(
        root=output_dir,
        pdb_codes=pdb_codes
    )

    logger.info(f"PDB structures saved in {output_dir}")

def fetch_go(go_version: str, base_path: str = None) -> Path:
    """
    Downloads a specific version of the Gene Ontology go-basic.obo file.

    Args:
        go_version: Version string (e.g., "2024-11-03")
        output_dir: Directory where the OBO file will be saved

    Returns:
        Path to the downloaded OBO file
    """

    url = f"https://release.geneontology.org/{go_version}/ontology/go-basic.obo"
    logger.info(f"Downloading GO file from {url}...")

    try:
        response = requests.get(url)
        response.raise_for_status()
    except requests.RequestException as e:
        logger.error(f"Failed to download GO file: {e}")
        raise

    # Create a folder for the release
    if base_path is None:
        base_path = os.getcwd()
    
    release_dir = Path(base_path) / f"go_{go_version}"
    release_dir.mkdir(parents=True, exist_ok=True)

    # Expand the user's home directory
    obo_filename = f"go-basic.obo"
    file_path = release_dir / obo_filename

    total_size = int(response.headers.get('Content-Length', 0))
    block_size = 1024  # 1 KiB

    with open(file_path, "wb") as file, tqdm(
        total=total_size, unit='B', unit_scale=True, desc="Downloading GO", ncols=80
    ) as bar:
        for chunk in response.iter_content(chunk_size=block_size):
            file.write(chunk)
            bar.update(len(chunk))
    
    logger.info(f"GO file saved to {file_path}")
    return file_path

def extract_go_terms(file_path: Path):
    """
    Parses a Gene Ontology .obo file to extract term metadata and saves it as a CSV.

    Args:
        file_path (Path): Path to the downloaded .obo file.

    Output:
        Creates a CSV file with columns: ["GO_ID", "Name", "Namespace"]
        in the same directory as the input file.
    """
    terms: list[list[str]] = []               # [[go_id, name, namespace], …]

    go_id = go_name = go_namespace = None
    in_term_block = False                     # True while we are inside a [Term] block

    logger.info(f"Parsing GO terms from {file_path} …")

    try:
        with open(file_path, encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()

                if line.startswith("["):
                    # If we are leaving a [Term], store the term first
                    if in_term_block and go_id and go_name and go_namespace:
                        terms.append([go_id, go_name, go_namespace])

                    in_term_block = (line == "[Term]")

                    go_id = go_name = go_namespace = None
                    continue

                if not in_term_block:
                    continue

                if line.startswith("id: "):
                    go_id = line[4:].strip()
                elif line.startswith("name: "):
                    go_name = line[6:].strip()
                elif line.startswith("namespace: "):
                    go_namespace = line[10:].strip()

        # EOF: flush the last term
        if in_term_block and go_id and go_name and go_namespace:
            terms.append([go_id, go_name, go_namespace])

        df = pd.DataFrame(terms, columns=["GO_ID", "Name", "Namespace"])
        csv_out = file_path.with_suffix(".csv")
        df.to_csv(csv_out, index=False)
        logger.info(f"Saved {len(df):,} GO terms → {csv_out}")
        return csv_out

    except FileNotFoundError:
        logger.error(f"File not found: {file_path}")
        raise
    except Exception as exc:
        logger.error(f"Failed to extract GO terms from {file_path}: {exc}")
        raise

def extract_pdb_chain_sequences(input_file: Path) -> Path:
    """
    Extracts UniProt ID, PDB-CHAIN, and mapped sequence segment for each chain from a UniProt .dat file.

    Args:
        input_file: Path to the UniProt .dat file

    Returns:
        pd.DataFrame with columns: ID, PDB-CHAIN, PDB-SEQUENCE
    """
    entries = []
    with open(input_file, 'r') as infile:
        entry_id = ""
        sequence = ""
        recording_sequence = False
        pdb_chain_data = []

        for line in infile:
            if line.startswith("ID"):
                # Finalize previous entry
                if entry_id and sequence and pdb_chain_data:
                    for pdb_id, chain_id, start, end in pdb_chain_data:
                        subseq = sequence[start-1:end]  # UniProt is 1-based
                        entries.append({
                            "ID": entry_id,
                            "PDB-CHAIN": f"{pdb_id}-{chain_id}",
                            "PDB-SEQUENCE": subseq
                        })

                # Reset for next entry
                entry_id = ""
                sequence = ""
                recording_sequence = False
                pdb_chain_data = []

            if line.startswith("AC") and not entry_id:
                entry_id = line.split()[1].replace(";", "")

            elif line.startswith("DR   PDB;"):
                parts = line.split(";")
                if len(parts) >= 5:
                    pdb_id = parts[1].strip()
                    chain_info = parts[4].strip().rstrip(".")

                    # Example format: A=1-120 or A/B=1-120
                    for segment in chain_info.split("/"):
                        match = re.match(r"([A-Za-z0-9]):(\d+)-(\d+)", segment.replace("=", ":"))
                        if match:
                            chain_id = match.group(1)
                            start = int(match.group(2))
                            end = int(match.group(3))
                            pdb_chain_data.append((pdb_id, chain_id, start, end))

            elif line.startswith("SQ   SEQUENCE"):
                recording_sequence = True
                sequence = ""

            elif recording_sequence and line.startswith("     "):
                sequence += line.strip().replace(" ", "")

        # Process last entry
        if entry_id and sequence and pdb_chain_data:
            for pdb_id, chain_id, start, end in pdb_chain_data:
                subseq = sequence[start-1:end]
                entries.append({
                    "ID": entry_id,
                    "PDB-CHAIN": f"{pdb_id}-{chain_id}",
                    "PDB-SEQUENCE": subseq
                })

    df = pd.DataFrame(entries, columns=["ID", "PDB-CHAIN", "PDB-SEQUENCE"])
    logger.info(f"Extracted {len(df)} PDB chains with sequences from UniProt .dat")

    pdb_chain_filename = "pdb_chain_sequences.csv"
    pdb_chain_filename = Path(pdb_chain_filename)
    output_file = input_file.parent /  pdb_chain_filename
    df.to_csv(output_file, index=False)
    print(f"Saved PDB-CHAIN sequences to {output_file}")
    return output_file

def create_final_df(filtered_input_file:Path , pdb_chain_file:Path, output_file:Path):
    """
    Merges filtered GO annotations with PDB-CHAIN sequences and saves to a CSV file.

    Args:
        filtered_input_file: Path to the filtered GO annotations CSV file
        pdb_chain_file: Path to the PDB-CHAIN sequences CSV file
        output_file: Path to save the merged DataFrame
    """
    logger.info("Merging filtered GO annotations with PDB-CHAIN sequences...")
    
    # Read the filtered GO annotations
    go_df = pd.read_csv(filtered_input_file)
    
    # Read the PDB-CHAIN sequences
    pdb_chain_df = pd.read_csv(pdb_chain_file)
    
    # Merge on 'ID' and 'PDB-CHAIN'
    merged_df = pd.merge(go_df, pdb_chain_df, on=['ID'], how='inner')

    # Keep only desired columns in specified order
    final_df = merged_df[['ID', 'AFDB','PDB-CHAIN','TAXONOMY','GO ANNOTATIONS', 'EVIDENCE CODES', 'PDB-SEQUENCE']]

    # Write to output CSV
    final_df.to_csv(output_file, index=False)

    print(f"Merged DataFrame saved to {output_file}")



def download_progress_hook(count, block_size, total_size):
    downloaded = count * block_size
    percent = int(downloaded * 100 / total_size) if total_size > 0 else 0
    bar_length = 50
    filled_length = int(bar_length * percent // 100)
    bar = '=' * filled_length + '-' * (bar_length - filled_length)
    sys.stdout.write(f'\rDownloading: |{bar}| {percent}%')
    sys.stdout.flush()
    if downloaded >= total_size:
        sys.stdout.write('\n')
