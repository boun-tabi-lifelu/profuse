from pathlib import Path
import gzip
import shutil
import tarfile
import os
from typing import Optional, Dict
import pandas as pd
import zipfile
import logging

logger = logging.getLogger(__name__)

def decompress_gz_file(gz_path):
    gz_path = Path(gz_path)
    output_path = gz_path.with_suffix('')  # remove .gz

    with gzip.open(gz_path, 'rb') as f_in:
        with open(output_path, 'wb') as f_out:
            shutil.copyfileobj(f_in, f_out)

    return output_path


def extract_zip(zip_path: Path, extract_to: Path) -> Path:
    """
    Decompresses a .zip file and returns the path to the decompressed file.
    Args:
        zip_path (Path): Path to the .zip file.
        extract_to (Path): Directory to extract the contents to.

    Returns:
        Path to the extracted directory.
    """
    
    logger.info(f"Extracting {zip_path} to {extract_to}")
            
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            members = [m for m in zip_ref.namelist() if "MACOSX" not in m]
            
            if not members:
                raise Exception("No valid files found in zip archive")
            
            top_level_dirs = set()
            for member in members:
                if member.endswith('/'):  # It's a directory
                    top_level_dirs.add(member.split('/')[0])
                else:  # It's a file
                    parts = member.split('/')
                    if len(parts) > 1: 
                        top_level_dirs.add(parts[0])
            
            # flatten extraction
            if len(top_level_dirs) == 1:
                top_dir = list(top_level_dirs)[0]
                logger.info(f"Flattening extraction: removing top-level directory '{top_dir}'")
                
                for member in zip_ref.namelist():
                    if "MACOSX" not in member:
                        if member == top_dir + '/':
                            continue
                            
                        if member.startswith(top_dir + '/'):
                            # Calculate the target path without the top-level directory
                            relative_path = member[len(top_dir) + 1:]
                            if relative_path: 
                                target_path = extract_to / relative_path
                                
                                if member.endswith('/'):
                                    # It's a directory
                                    target_path.mkdir(parents=True, exist_ok=True)
                                else:
                                    # It's a file
                                    target_path.parent.mkdir(parents=True, exist_ok=True)
                                    
                                    # Extract the file
                                    with zip_ref.open(member) as source, open(target_path, 'wb') as target:
                                        shutil.copyfileobj(source, target)
            else:
                # Normal extraction
                for member in zip_ref.namelist():
                    if "MACOSX" not in member:
                        zip_ref.extract(member, extract_to)

        return extract_to
    
    except zipfile.BadZipFile as e:
        logger.error(f"Invalid zip file: {zip_path}")
        raise Exception(f"Invalid zip file: {zip_path}")
    
    except Exception as e:
        logger.error(f"Failed to extract zip file: {e}")
        raise Exception(f"Failed to extract zip file: {e}")
    
def extract_and_decompress_tar_file(tar_path: Path) -> Path:
    """
    Extracts the .dat.gz file from a UniProt tar archive and decompresses it.

    Returns:
        Path to the decompressed .dat file.
    """
    with tarfile.open(tar_path, 'r') as tar:
        for member in tar.getmembers():
            filename = Path(member.name).name.lower()
            if filename.endswith('.dat.gz'):
                # Extract .dat.gz
                gz_path = tar_path.parent / filename
                tar.extract(member, path=tar_path.parent)

                # Decompress .gz to .dat
                dat_path = gz_path.with_suffix('')  # removes .gz
                with gzip.open(gz_path, 'rb') as f_in:
                    with open(dat_path, 'wb') as f_out:
                        shutil.copyfileobj(f_in, f_out)

                return dat_path

    raise FileNotFoundError("No .dat.gz file found in tar archive")


def get_data_root() -> Path:
    """Return the canonical data directory (env-var override)."""
    return Path(os.getenv("PROFUSE_DATA_DIR", "./data")).expanduser().resolve()

# Map UniProt category letters to our aspects
UNIPROT_CAT_MAP = {"F": "MFO", "P": "BPO", "C": "CCO"}

def aspect_from_uniprot_field(field: str) -> Optional[str]:
    """
    UniProt DR GO field looks like 'F:protein binding' or 'P:...' or 'C:...'.
    Returns 'MFO'/'BPO'/'CCO' or None if not recognized.
    """
    if not field or len(field) < 2 or field[1] != ":":
        return None
    return UNIPROT_CAT_MAP.get(field[0].upper())

def load_go_csv_to_aspect_map(csv_path: Path) -> Dict[str, str]:
    """
    Build GO_ID -> aspect map from a GO terms CSV. Handles common column name variants.
    """
    df = pd.read_csv(csv_path)

    # Robust column detection
    col_id = "GO_ID" if "GO_ID" in df.columns else ("id" if "id" in df.columns else None)
    col_ns = "Namespace" if "Namespace" in df.columns else ("namespace" if "namespace" in df.columns else None)
    if not col_id or not col_ns:
        raise ValueError(f"GO CSV must have GO_ID/id and Namespace/namespace columns. Found: {list(df.columns)}")

    ns_map = {
        "molecular_function": "MFO",
        "biological_process": "BPO",
        "cellular_component": "CCO",
        # be tolerant to variants
        "mf": "MFO", "bp": "BPO", "cc": "CCO",
        "MF": "MFO", "BP": "BPO", "CC": "CCO",
    }

    go2aspect: Dict[str, str] = {}
    for _, row in df.iterrows():
        ns = str(row[col_ns]).strip()
        key = ns_map.get(ns.lower())
        if key:
            go2aspect[str(row[col_id]).strip()] = key
    return go2aspect