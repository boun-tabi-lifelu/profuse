from pathlib import Path
import gzip
import shutil
import tarfile
import os
from typing import Optional, Dict
import pandas as pd
import zipfile
import logging
from typing import List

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

def _check_existing_filtered_dataset(
        root_path: Path,
        evidence_codes: Optional[List[str] | str],
        uniprot_version: str,
        use_sifts: bool = False,
        structure_source: Optional[str] = None,
        structure_strategy: Optional[str] = None,
        extract_pdb_chains: bool = False,
        protein_ids: Optional[List[str]] = None,
        go_version: Optional[str] = None,
        goa_version: Optional[str] = None,
        seq_sources: Optional[List[str] | str] = None,
        benchmark: Optional[List[str] | str] = None,
        support_threshold: Optional[int] = None,
        test_targets: Optional[str] = None,
        download_structures: bool = False,
        structure_format: Optional[str] = None,
        afdb_version: Optional[int] = None,
        propagate_go: Optional[bool] = True,
        go_strategy: str = 'remove',
        filter_terms_to_ontology: bool = True,
        output_format: Optional[str] = "json",
    ) -> Optional[Path]:
        """
        Check if a compatible filtered dataset already exists by comparing metadata.
        
        Args:
            evidence_codes: List of evidence codes used for filtering
            version: UniProt version
            use_sifts: Whether SIFTS mappings were used
            structure_source: Structure source preference
            structure_strategy: Structure selection strategy
            extract_pdb_chains: Whether PDB chains were extracted
            protein_ids: Specific protein IDs filter (if any)
            go_version: GO version used
            goa_version: GOA version used
            seq_sources: Sequence sources used for GOA filtering
            download_structures: Whether structures were downloaded
            structure_format: Format of downloaded structures
            afdb_version: AlphaFold DB version used
            output_format: Output format (json, parquet, hdf5, or lmdb)
            
        Returns:
            Path to existing dataset if found and compatible, None otherwise
        """
        import json
        from profuse.data.dataset import ProteinDataset

        # Search in benchmarks directory for matching datasets
        root_dir = root_path / "benchmarks"

        if not root_dir.exists():
            logger.debug("No benchmarks directory found")
            return None
        
        def _normalize_cli_list(raw, *, lower: bool = False, upper: bool = False):
            if raw is None:
                return None

            if isinstance(raw, str):
                values = [item.strip() for item in raw.split(",") if item.strip()]
            else:
                values = [str(item).strip() for item in raw if str(item).strip()]

            if lower:
                values = [item.lower() for item in values]
            if upper:
                values = [item.upper() for item in values]

            return sorted(values) if values else None

        # Prepare current request parameters for comparison
        current_params = {
            # Data source versions
            "uniprot_version": uniprot_version,
            "go_version": go_version,
            "goa_version": goa_version,
            
            # Filtering options
            "benchmark": _normalize_cli_list(benchmark, lower=True),
            "evidence_codes": _normalize_cli_list(evidence_codes, upper=True),
            "protein_ids_file": str(protein_ids) if protein_ids else None,
            "seq_sources": _normalize_cli_list(seq_sources, lower=True),
            "support_threshold": support_threshold,
            "test_targets": test_targets,
            
            # Structure options
            "structure_source": structure_source,
            "structure_strategy": structure_strategy,
            "extract_pdb_chains": extract_pdb_chains,
            "download_structures": download_structures,
            "structure_format": structure_format if download_structures else None,
            "afdb_version": afdb_version if download_structures else None,
            
            # GO processing options
            "propagate_go": propagate_go,
            "go_strategy": go_strategy,
            "filter_terms_to_ontology": filter_terms_to_ontology,

            # SIFTS usage
            "sifts_used": use_sifts,

            # Output format
            "output_format": output_format,
        }
        
        # Iterate through all dataset directories
        for dataset_dir in root_dir.iterdir():
            if not dataset_dir.is_dir():
                continue
                
            metadata_path = dataset_dir / "metadata.json"
            
            # Check common dataset artifact names
            dataset_json_path = dataset_dir / "dataset.json"
            dataset_parquet_path = dataset_dir / "dataset.parquet"
            dataset_hdf5_path = dataset_dir / "dataset.h5"
            dataset_lmdb_path = dataset_dir / "dataset.lmdb"
            
            # Skip if neither format exists
            if not metadata_path.exists():
                continue
            
            try:
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
                
                # Compare ALL key parameters
                is_compatible = True
                
                # Keys that must match between metadata and current params
                compatibility_keys = [
                    # Data sources
                    "benchmark",
                    "uniprot_version",
                    "go_version",
                    "goa_version",
                
                    # Filtering options
                    "evidence_codes",
                    "seq_sources",
                    "support_threshold",
                    "test_targets",
                
                    # Structure options
                    "structure_source",
                    "structure_strategy",
                    "extract_pdb_chains",
                    "download_structures",
                    "structure_format",
                    "afdb_version",

                    # GO processing options
                    "propagate_go",
                    "go_strategy",
                    "filter_terms_to_ontology",
                
                    # SIFTS usage
                    "sifts_used",
                    
                    # Output format
                    "output_format",
                ]
                
                # Check all compatibility keys
                for key in compatibility_keys:
                    if metadata.get(key) != current_params[key]:
                        is_compatible = False
                        break
                
                # If protein_ids were specified, we can't reuse (would need exact match)
                if protein_ids and metadata.get("protein_ids_file"):
                    is_compatible = False
                
                if is_compatible:
                    # Determine which file to return based on format
                    format_to_path = {
                        "json": dataset_json_path,
                        "parquet": dataset_parquet_path,
                        "hdf5": dataset_hdf5_path,
                        "lmdb": dataset_lmdb_path,
                    }
                    dataset_path = format_to_path.get(output_format or "json", dataset_json_path)
                    
                    # Verify the requested format exists
                    if not dataset_path.exists():
                        logger.debug(f"Dataset {dataset_dir.name} found but wrong format (has {metadata.get('output_format')}, need {output_format})")
                        continue
                    
                    logger.info(f"Found compatible existing dataset: {dataset_dir.name}")
                    logger.info(f"  - Format: {metadata.get('output_format', 'unknown')}")
                    logger.info(f"  - Created: {metadata.get('creation_timestamp', 'unknown')}")
                    logger.info(f"  - Proteins: {metadata.get('total_proteins', 0)}")
                    logger.info(f"  - Annotations: {metadata.get('total_annotations', 0)}")
                    
                    # Log matching parameters for clarity
                    logger.info(f"  - UniProt version: {metadata.get('uniprot_version')}")
                    logger.info(f"  - GO version: {metadata.get('go_version')}")
                    logger.info(f"  - Evidence codes: {metadata.get('evidence_codes')}")
                    logger.info(f"  - Structure source: {metadata.get('structure_source')}")
                    logger.info(f"  - Structure strategy: {metadata.get('structure_strategy')}")
                    logger.info(f"  - GO strategy: {metadata.get('go_strategy')}")
                    logger.info(f"  - Propagate GO: {metadata.get('propagate_go')}")
                    logger.info(f"  - Filter terms to ontology: {metadata.get('filter_terms_to_ontology')}")
                    # Verify dataset is not corrupted
                    try:
                        test_dataset = ProteinDataset()
                        if output_format == "parquet":
                            test_dataset = ProteinDataset.load_parquet(dataset_path)
                        elif output_format == "hdf5":
                            test_dataset.load(input_path=dataset_path, format="hdf5")
                        elif output_format == "lmdb":
                            test_dataset.load(input_path=dataset_path, format="lmdb")
                        else:
                            test_dataset.load(input_path=dataset_path, format="json")
                        
                        if len(test_dataset.records) == 0:
                            logger.warning(f"Dataset {dataset_dir.name} is empty, skipping")
                            continue
                        
                        return dataset_path
                        
                    except Exception as e:
                        logger.warning(f"Could not load dataset {dataset_dir.name}: {e}")
                        continue
            
            except Exception as e:
                logger.debug(f"Could not read metadata from {metadata_path}: {e}")
                continue
        
        logger.debug("No compatible existing dataset found")
        return None
