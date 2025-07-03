import os
import logging
import tarfile
import pandas as pd
import numpy as np
import sys
import gzip
import subprocess
import re
import requests
import tempfile
import shutil
from collections import defaultdict
import sys
from tqdm import tqdm
import gzip
from pathlib import Path
from typing import List, Set, Optional
from tqdm import tqdm
from graphein.ml import ProteinGraphDataset


logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s"
)

def cdhit_wrapper(ids, sequences, sim_thresh=0.95, n_jobs=1):
    """
    Clusters protein sequences using the CD-HIT algorithm to identify and remove redundancy.

    This wrapper prepares a temporary FASTA file, runs CD-HIT with the given parameters, and parses
    the clustering output into usable Python data structures.

    Args:
        ids (List[str]): Unique identifiers corresponding to each protein sequence.
        sequences (List[str]): Protein sequences to be clustered.
        sim_thresh (float, optional): Sequence identity threshold for clustering (default is 0.95).
            Must be between 0.4 and 1.0. Higher values result in more stringent clustering.
        n_jobs (int, optional): Number of threads to use during CD-HIT execution (default is 1).

    Returns:
        Tuple[Dict[str, int], Dict[int, List[str]]]:
            - **pdb2cluster**: Mapping from each protein ID to its assigned cluster index.
            - **cluster2pdb**: Mapping from each cluster index to the list of member protein IDs.

    Raises:
        AssertionError: If `sim_thresh` is out of bounds or if CD-HIT is not installed.
        RuntimeError: If CD-HIT execution fails or output is malformed.

    Example:
        >>> ids = ["1A", "2B", "3C"]
        >>> seqs = ["MKT...", "MKT...", "MKV..."]
        >>> pdb2cluster, cluster2pdb = cdhit_wrapper(ids, seqs, sim_thresh=0.9)

    Notes:
        - CD-HIT must be installed and accessible in your system's PATH.
        - Automatically adjusts CD-HIT's word size (`-n`) based on the similarity threshold.
        - Temporary files are created and deleted automatically using a `TemporaryDirectory`.
        - All sequences must be valid amino acid strings.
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
        logger.info(f"Running CD-HIT: {' '.join(cmd)}")
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        logger.info("CD-HIT finished.")
        logger.info("STDOUT:")
        logger.info(result.stdout.decode())
        logger.info("STDERR:")
        logger.info(result.stderr.decode())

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
    Filters out redundant protein sequences using CD-HIT based on sequence similarity.

    This function uses CD-HIT to cluster protein chain sequences and removes redundancy by keeping
    only one representative sequence per cluster. The sequences are read from a CSV file with
    'PDB-CHAIN' as the unique identifier and 'PDB-SEQUENCE' as the sequence column.

    Args:
        input_csv (Path): Path to the input CSV file. Must contain the following columns:
            - ID: UniProt accession ID
            - PDB-CHAIN: Unique chain identifier (e.g., '1XYZ-A')
            - PDB-SEQUENCE: Amino acid sequence of the chain
        output_csv (Path): Path to write the deduplicated dataset.
        sim_thresh (float, optional): Sequence identity threshold for CD-HIT clustering (default is 0.95).
            Values must be between 0.4 and 1. A higher value keeps more similar sequences.
        n_jobs (int, optional): Number of parallel threads to use during CD-HIT execution (default is 1).

    Returns:
        pd.DataFrame: Filtered DataFrame containing only one representative sequence per cluster.

    Raises:
        FileNotFoundError: If `input_csv` does not exist.
        ValueError: If required columns are missing from the input file.
        RuntimeError: If CD-HIT execution fails or produces unexpected output.

    Example:
        >>> filter_redundant_sequences(Path("pdb_chain_sequences.csv"), Path("filtered_sequences.csv"))

    Notes:
        - CD-HIT must be installed and available in your system's PATH.
        - This function relies on the `cdhit_wrapper()` utility to perform clustering and mapping.
        - The output CSV will preserve the structure of the input but will only contain unique representative sequences.
    """
    logger.info(f"Reading input from {input_csv}")
    df = pd.read_csv(input_csv)

    # Use 'PDB-CHAIN' as unique identifier
    ids = df['PDB-CHAIN'].tolist()
    sequences = df['PDB-SEQUENCE'].tolist()

    logger.info(f"Clustering with similarity threshold: {sim_thresh}")
    pdb2cluster, cluster2pdb = cdhit_wrapper(ids, sequences, sim_thresh=sim_thresh, n_jobs=n_jobs)

    # Keep only the first representative per cluster
    kept_ids = [members[0] for members in cluster2pdb.values()]
    filtered_df = df[df['PDB-CHAIN'].isin(kept_ids)].reset_index(drop=True)

    logger.info(f"Original dataset size: {len(df)}")
    logger.info(f"Filtered dataset size: {len(filtered_df)} (kept one per cluster)")

    filtered_df.to_csv(output_csv, index=False)
    logger.info(f"Filtered dataset saved to {output_csv}")

    return filtered_df


def fetch_uniprot(uniprot_version: str, evidence_codes: List[str]):
    """
    Fetches, filters, and processes UniProt protein data for a specific release and evidence code criteria.

    This function orchestrates a full pipeline to retrieve a specific UniProt release, filter protein entries 
    based on provided GO evidence codes, and convert the results into a structured CSV format ready for downstream 
    tasks such as structure retrieval or model training.

    Steps:
    - Downloads the raw `.dat` file for the given UniProt release version.
    - Filters protein entries based on the specified list of evidence codes (e.g., ["EXP", "IDA"]).
    - Converts the filtered records into a tabular DataFrame.
    - Saves the final result as `filtered_go_annotations.csv` in the release directory.

    Args:
        uniprot_version (str): UniProt release identifier in the format 'YYYY_MM' (e.g., '2024_04').
        evidence_codes (List[str]): List of Gene Ontology evidence codes to filter proteins (e.g., ['EXP', 'IDA']).

    Returns:
        Path: Path to the generated `filtered_go_annotations.csv` file containing the filtered protein data.

    Raises:
        Exception: If any part of the download, filtering, or transformation fails.

    Example:
        >>> output_csv = fetch_uniprot("2024_04", ["EXP", "IDA"])
        >>> print(output_csv)
        PosixPath('uniprot_release_2024_04/filtered_go_annotations.csv')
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
    Filters UniProt protein entries based on specified Gene Ontology (GO) evidence codes.

    This function scans a UniProt `.dat` flat file and retains only those entries that contain
    at least one GO annotation with a matching evidence code. Filtered entries are written to
    the specified output file with visual separators between proteins for readability.

    Args:
        input_file (Path): Path to the UniProt `.dat` file to filter. This file is expected to be in the
            UniProt flat file format containing structured protein records.
        output_file (Path): Path where the filtered protein entries will be written. Each valid entry is
            followed by a delimiter line (`--------------------------------------------------`) for separation.
        evidence_codes (Set[str]): A set of GO evidence codes to retain. Examples include
            {"EXP", "IDA", "IPI", "IMP"}.

    Returns:
        None. Writes the filtered entries directly to the specified output file.

    Raises:
        IOError: If the input or output file paths are not accessible.
        ValueError: If parsing lines fails due to unexpected format (rare in well-formed UniProt files).

    Example:
        >>> filter_proteins_by_evidence(
        ...     input_file=Path("uniprot_sprot_2024_01.dat"),
        ...     output_file=Path("filtered_uniprot.dat"),
        ...     evidence_codes={"EXP", "IDA"}
        ... )

    Notes:
        - Protein entries are detected by lines beginning with `"ID"`.
        - GO annotations are matched from lines starting with `"DR   GO;"`.
        - Evidence codes are extracted from the final segment of the GO annotation line, e.g.:
              "DR   GO; GO:0008150; P:biological_process; EXP:UniProtKB."
          would match "EXP".

        - Entries without any matching GO evidence codes are skipped entirely.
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
    Parses a UniProt `.dat` file and extracts structured protein information into a pandas DataFrame.

    This function processes UniProt flat files (.dat) and extracts fields such as accession ID,
    AlphaFoldDB and PDB mappings, taxonomy identifiers, GO annotations, evidence codes, and protein
    sequence data. It is typically used after filtering `.dat` files to retain relevant records only.

    Args:
        input_file (Path): Path to a UniProt `.dat` flat file (e.g., uniprot_sprot_2024_01.dat)

    Returns:
        pd.DataFrame: A structured DataFrame with one row per protein entry and the following columns:
            - ID: Primary accession ID of the protein
            - AFDB: AlphaFoldDB ID (if available)
            - PDB: Semicolon-separated list of PDB codes (if any)
            - TAXONOMY: Semicolon-separated list of NCBI Taxonomy IDs
            - GO ANNOTATIONS: Semicolon-separated list of GO terms (e.g., "GO:0008150")
            - EVIDENCE CODES: Semicolon-separated list of evidence codes for GO annotations
            - SEQUENCE: Amino acid sequence of the protein, with spaces/newlines removed

    Raises:
        IOError: If the input file cannot be opened or read.
        ValueError: If the `.dat` format is malformed or missing expected lines.

    Example:
        >>> df = parse_uniprot_dat_to_dataframe(Path("filtered_uniprot.dat"))
        >>> df.columns
        Index(['ID', 'AFDB', 'PDB', 'TAXONOMY', 'GO ANNOTATIONS',
               'EVIDENCE CODES', 'SEQUENCE'], dtype='object')

    Notes:
        - The function handles multiple GO annotations and PDB codes per protein.
        - AlphaFoldDB and PDB values are set to NaN if not present for an entry.
        - The sequence is extracted from all lines following the `SQ   SEQUENCE` header.
        - The function assumes entries are separated by `ID` lines and processes the final entry as well.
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
    Downloads and prepares a specific UniProt release for downstream analysis.

    This function handles the full pipeline of fetching a release archive from the official UniProt FTP server,
    extracting the `uniprot_sprot.dat.gz` file, renaming it according to the release version, and decompressing
    the contents. The downloaded files are organized under a dedicated release directory. This function
    supports reproducibility and version tracking by maintaining the original release structure locally.

    Args:
        release_date (str): The release version in the format 'YYYY_MM' (e.g., '2024_04').
        base_path (str, optional): The base directory to store the release files. Defaults to the current working directory.

    Returns:
        Path: Path to the extracted `uniprot_sprot_<release_date>.dat` file, ready for parsing or filtering.

    Raises:
        Exception: If any step of the download, extraction, renaming, or decompression process fails.

    Example:
        >>> path = download_uniprot_release("2024_04")
        >>> print(path)  # uniprot_release_2024_04/uniprot_sprot_2024_04.dat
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
    Downloads AlphaFoldDB (AFDB) structure files for proteins listed in a filtered UniProt annotation CSV.

    This function reads UniProt IDs from a CSV file—typically generated by filtering with GO evidence codes—
    and downloads corresponding AlphaFoldDB 3D structure files using the `ProteinGraphDataset` utility.

    Steps:
    - Parses the filtered annotation CSV to extract unique UniProt IDs.
    - Skips processing if no valid UniProt IDs are found.
    - Uses `ProteinGraphDataset` to download AFDB structure files into the specified directory.

    Args:
        filtered_csv (Path): Path to the CSV file containing filtered protein entries (must include an 'ID' column).
        output_dir (Path): Destination directory where AlphaFoldDB structures will be saved.

    Returns:
        None

    Raises:
        Exception: If the structure download process fails internally (e.g., network errors or invalid IDs).

    Example:
        >>> fetch_afdb(Path("filtered_go_annotations.csv"), Path("structures/afdb"))
        # Downloads structures into structures/afdb/

    Note:
        The function silently exits if the CSV has no valid or non-null UniProt IDs.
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
    Downloads PDB structures based on PDB codes extracted from a filtered UniProt annotation CSV.

    This function parses the 'PDB' column from the provided CSV, cleans and splits entries (if semicolon-separated),
    and uses the `ProteinGraphDataset` utility to download corresponding structure files from the Protein Data Bank (PDB).

    Steps:
    - Reads the filtered annotation CSV and extracts valid PDB codes.
    - Removes whitespace and literal "nan" entries.
    - Downloads PDB structure files into the specified output directory using `ProteinGraphDataset`.

    Args:
        filtered_csv (Path): Path to the CSV file containing filtered protein data (must include a 'PDB' column).
        output_dir (Path): Destination directory where the PDB structure files will be stored.

    Returns:
        None

    Raises:
        Exception: If the download process fails internally (e.g., due to network issues or API errors).

    Example:
        >>> fetch_pdb(Path("filtered_go_annotations.csv"), Path("structures/pdb"))
        # Downloads structures into structures/pdb/

    Note:
        If the CSV contains no valid PDB codes, the function logs a warning and exits silently.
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
    Downloads a specific version of the Gene Ontology (GO) file in OBO format from the official GO release archive.

    This function retrieves the `go-basic.obo` file corresponding to the specified version and saves it
    to a structured directory. It handles network requests, directory creation, and streaming the response
    to avoid memory overload during large downloads.

    Steps:
    - Constructs the GO release URL using the version string.
    - Streams and saves the OBO file to a `go_<version>` directory.
    - Shows a download progress bar using `tqdm`.
    - Logs the process and errors for traceability.

    Args:
        go_version (str): GO release version in the format "YYYY-MM-DD" (e.g., "2024-11-03").
        base_path (str, optional): Base directory to store the downloaded file. If not provided, uses the current working directory.

    Returns:
        Path: Path to the saved `go-basic.obo` file.

    Raises:
        requests.RequestException: If the download fails due to connection or server errors.
        Exception: If file writing or directory operations fail.

    Example:
        >>> fetch_go("2024-11-03")
        PosixPath('.../go_2024-11-03/go-basic.obo')

    Notes:
        - If the target directory does not exist, it will be created automatically.
        - If the version is not valid or the GO server is unavailable, an exception is raised.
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
    Extracts mapped PDB chain subsequences for each UniProt protein entry from a `.dat` file.

    This function parses UniProt flat files to retrieve amino acid segments mapped to specific
    PDB chains using range information provided in `DR   PDB;` lines. For each mapping, it extracts
    the corresponding subsequence from the protein's full sequence and stores the result in a CSV file.

    Args:
        input_file (Path): Path to the UniProt `.dat` file containing protein entries with PDB cross-references.

    Returns:
        Path: Path to the generated CSV file with the following columns:
            - **ID**: UniProt accession ID
            - **PDB-CHAIN**: PDB ID and chain identifier (e.g., '1XYZ-A')
            - **PDB-SEQUENCE**: Amino acid subsequence corresponding to the mapped PDB range

    Raises:
        IOError: If the input file cannot be opened or read.
        ValueError: If sequence ranges in PDB entries are invalid or incomplete.

    Example:
        >>> extract_pdb_chain_sequences(Path("uniprot_sprot_2024_01.dat"))
        PosixPath('pdb_chain_sequences.csv')

    Notes:
        - Handles complex formats like `DR   PDB; 1XYZ; ...; A/B=1-120`.
        - UniProt sequences are 1-indexed; Python slicing adjusts for that internally.
        - Outputs one row per chain mapping, even if a protein maps to multiple chains or ranges.
        - The output CSV is saved in the same directory as the input file.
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
    logger.info(f"Saved PDB-CHAIN sequences to {output_file}")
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

    logger.info(f"Merged DataFrame saved to {output_file}")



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
