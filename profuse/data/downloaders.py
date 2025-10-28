from importlib.abc import PathEntryFinder
import logging
from tokenize import String
from click import Option
import requests
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Union, Literal, Tuple
from abc import ABC, abstractmethod
import re
from collections import defaultdict
from graphein.protein.utils import download_pdb_multiprocessing, download_alphafold_structure
from profuse.data.dataset import OntologyAspect, StructureInfo, GOAnnotation, ProteinRecord, ProteinDataset
from profuse.data.utils import decompress_gz_file, extract_and_decompress_tar_file
from typing import Literal
from tqdm import tqdm
from profuse.data.utils import get_data_root, extract_zip, decompress_gz_file

logger = logging.getLogger(__name__)

class BaseDownloader(ABC):
    """
    Abstract base class for all downloader implementations.

    Attributes:
        output_dir (Path): The target directory where downloaded files will be stored.
    """
    
    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @abstractmethod
    def download(self, *args, **kwargs) -> Path:
        """
        Abstract method to be implemented by subclasses.

        Should download the required files and return the output directory path.
        """
        pass

class UniProtDownloader(BaseDownloader):
    def __init__(self, output_dir: Path):
        super().__init__(output_dir)
        self.base_url = "https://ftp.uniprot.org/pub/databases/uniprot/previous_releases/release-"
    
    def _merge_structure_into_list(self, structures: List[StructureInfo], new: StructureInfo) -> bool:
        """
        Merge `new` into `structures` by matching (source, structure_id).
        If a match exists update missing fields (chain, metadata, resolution, coverage, length, path).
        If no match, append new and return True. If merged into existing, return False.
        """
        new_id = (getattr(new, "structure_id", "") or "").lower()
        new_source = getattr(new, "source", None)
        for existing in structures:
            try:
                if (getattr(existing, "source", None) == new_source and
                        ((getattr(existing, "structure_id", "") or "").lower() == new_id)):
                    # update chain if missing
                    if getattr(existing, "chain", None) is None and getattr(new, "chain", None) is not None:
                        existing.chain = new.chain
                    # update scalar fields if missing
                    for attr in ("resolution", "coverage", "length", "path"):
                        if getattr(existing, attr, None) is None and getattr(new, attr, None) is not None:
                            setattr(existing, attr, getattr(new, attr))
                    # merge metadata dicts (new overrides)
                    existing_meta = dict(getattr(existing, "metadata", {}) or {})
                    new_meta = dict(getattr(new, "metadata", {}) or {})
                    merged_meta = {**existing_meta, **new_meta}
                    existing.metadata = merged_meta
                    return False
            except Exception:
                continue
        # no existing match -> append
        structures.append(new)
        return True

    def download(self, protein_ids: Optional[List[str]] = None, 
                 version: Optional[str] = None,
                 evidence_codes: Optional[List[str]] = None,
                 output_filename: str = "uniprot_annotations",
                 dataset_name : Optional[str] = None, 
                 extract_pdb_chains: bool = False,
                 aspect_source: str = "uniprot",       # 'uniprot' | 'go' | 'none'
                 go_csv_path: Optional[Path] = None,
                 go_source: str = "uniprot" 
                 ) -> Tuple[Path, ProteinDataset]:
        
        """
        Download and process UniProt SwissProt data.
        
        Args:
            protein_ids: List of specific protein IDs to filter
            version: UniProt release version (e.g., '2024_04')
            evidence_codes: GO evidence codes to filter
            output_filename: Base name for output files
            dataset_name: Name for dataset-specific output directory
            extract_pdb_chains: Whether to extract PDB chain-level sequences
            aspect_source: Source for GO aspect mapping ('uniprot' | 'go' | 'none')
            go_csv_path: Path to GO CSV file for aspect mapping
            
        Returns:
            Tuple of (output_path, original_dataset)
        """
        
        logger.info(f"Starting UniProt download to {self.output_dir}")

        # Check if we can reuse existing filtered dataset
        
        existing_dataset_path = self._check_existing_filtered_dataset(
            evidence_codes, version, go_source
        )
        print(f"Existing dataset path: {existing_dataset_path}")
        
        if existing_dataset_path and existing_dataset_path != None:
            logger.info(f"Reusing existing filtered dataset: {existing_dataset_path}")
            # Load the existing dataset
            dataset = ProteinDataset()
            dataset.load(input_path=existing_dataset_path)

            # If GO source is 'sifts', update annotations using SIFTS CSV mappings
            if go_source == "sifts":
                # Ensure SIFTS CSV is available (download if missing) and apply mappings
                try:
                    sifts_path = self._download_sifts_csv()
                except Exception as e:
                    logger.warning(f"Could not obtain SIFTS CSV: {e}")
                    sifts_path = None

                if sifts_path and Path(sifts_path).exists():
                    logger.info(f"Applying SIFTS mappings from {sifts_path} to reused dataset")
                    for uid, rec in list(dataset.records.items()):
                        try:
                            dataset.records[uid] = self._get_sifts_mappings(rec, str(sifts_path))
                        except Exception as e:
                            logger.warning(f"Failed to apply SIFTS mapping for {uid}: {e}")
                    # Attempt to overwrite existing saved dataset with updated annotations
                    try:
                        save_base = Path(existing_dataset_path).with_suffix('')
                        self._save_dataset(dataset, save_base, go_source)
                        logger.info(f"Updated existing filtered dataset with SIFTS annotations: {existing_dataset_path}")
                    except Exception as e:
                        logger.warning(f"Could not overwrite existing filtered dataset with SIFTS updates: {e}")
                else:
                    logger.warning("SIFTS CSV not available; skipping SIFTS remapping for reused dataset")

            # Ensure chain info is present in-memory when requested.
            if extract_pdb_chains:
                chain_path = self.output_dir / "pdb_chain_dataset.json"
                # try to (re)generate chain file from swissprot if missing and version provided
                if not chain_path.exists() and version:
                    try:
                        swissprot_path = self._download_swissprot(version)
                        self._parse_swissprot(swissprot_path, extract_pdb_chains=True, go_source=go_source)
                    except Exception as e:
                        logger.warning(f"Could not (re)parse SwissProt to generate chain file: {e}")

                # merge chain dataset into the loaded dataset (in-memory)
                if chain_path.exists():
                    try:
                        chain_ds = ProteinDataset()
                        chain_ds.load(input_path=chain_path)
                        merged_structs = 0
                        added_records = 0
                        for uid, chain_rec in chain_ds.records.items():
                            if uid in dataset.records:
                                target = dataset.records[uid]
                                for s in (chain_rec.structures or []):
                                    # merge helper updates existing pdb entry or appends
                                    before = len(target.structures or [])
                                    self._merge_structure_into_list(target.structures, s)
                                    after = len(target.structures or [])
                                    if after > before:
                                        merged_structs += 1
                            else:
                                dataset.add_record(chain_rec)
                                added_records += 1

                        logger.info("Merged chain info into reused dataset — chain structures updated/added where applicable")
                        # Overwrite existing filtered files so callers get chain-enriched JSON on disk
                        try:
                            save_base = Path(existing_dataset_path).with_suffix('')
                            self._save_dataset(dataset, save_base, go_source)
                            logger.info(f"Updated existing filtered dataset with chain info: {existing_dataset_path}")
                        except Exception as e:
                            logger.warning(f"Could not overwrite existing filtered dataset with merged chain info: {e}")
                    except Exception as e:
                        logger.warning(f"Failed to load/merge pdb_chain_dataset.json: {e}")

            return (existing_dataset_path, dataset)
    
        # Download and parse SwissProt data
        swissprot_path = self._download_swissprot(version)
        dataset = self._parse_swissprot(swissprot_path, extract_pdb_chains=extract_pdb_chains, go_source=go_source)
        
        filtered_dataset = self._apply_filters(dataset, evidence_codes, protein_ids)

        # If extract_pdb_chains was requested, merge chain dataset into the filtered dataset
        if extract_pdb_chains:
            chain_path = self.output_dir / "pdb_chain_dataset.json"
            if chain_path.exists():
                try:
                    chain_ds = ProteinDataset()
                    chain_ds.load(input_path=chain_path)
                    for uid, chain_rec in chain_ds.records.items():
                        if uid in filtered_dataset.records:
                            target = filtered_dataset.records[uid]
                            for s in (chain_rec.structures or []):
                                self._merge_structure_into_list(target.structures, s)
                        else:
                            filtered_dataset.add_record(chain_rec)
                    logger.info(f"Merged chain info from {chain_path} into filtered dataset")
                except Exception as e:
                    logger.warning(f"Failed to merge chain dataset: {e}")

        filter: str = None
        if evidence_codes:
            filter = f"{','.join(sorted(evidence_codes))}"
        # include go_source in the output filename to avoid name collisions
        output_path = self._get_output_path(f"{output_filename}-filtered-by-{filter if filter else 'NONE'}", version, go_source)

        # Save results
        self._save_dataset(filtered_dataset, output_path, go_source)
         
        return (output_path, dataset)
    
    def _download_swissprot(self, version) -> Path:
        """Download SwissProt .dat file for the specified version."""

        if not version:
            raise ValueError("Version must be specified for UniProt download")
        
        tar_file_name = f"uniprot_sprot-only{version}.tar.gz"
        url = f"{self.base_url}{version}/knowledgebase/{tar_file_name}"
        compressed_path = self.output_dir / f"uniprot_sprot_{version}.tar.gz"
        final_dat_path = self.output_dir / "uniprot_sprot.dat"

        # Check if final .dat file already exists
        if final_dat_path.exists():
            logger.info(f"SwissProt .dat file already exists: {final_dat_path}")
            return final_dat_path

        # Check if compressed file exists and is complete
        if compressed_path.exists():
            if self._is_file_complete(compressed_path, url):
                logger.info("Compressed file is complete, extracting...")
                return self._extract_swissprot(compressed_path)
            else:
                logger.info("Compressed file is incomplete, re-downloading...")
                compressed_path.unlink()
        
        # Download the file
        logger.info(f"Downloading SwissProt from {url}")
        self._download_file(url, compressed_path, "Downloading SwissProt")
        
        # Extract and return path to .dat file
        return self._extract_swissprot(compressed_path)
        
    def _download_sifts_csv(self,
                           csv_url: str = "https://ftp.ebi.ac.uk/pub/databases/msd/sifts/csv/pdb_chain_go.csv",
                           output_path: Optional[Path] = None) -> Path:
        """
        Download the SIFTS pdb_chain_go.csv file.

        Behaviour:
         - If output_path is not provided, prefer self.output_dir / "pdb_chain_go.csv".
         - If file exists, try to verify completeness via HEAD Content-Length; reuse if complete.
         - If incomplete or missing, download and cache _sifts_csv_path and clear any in-memory sifts map.

        Returns:
            Path to the downloaded (or existing) CSV file.
        """
        # choose default location: prefer downloader's output_dir
        if output_path is None:
            output_path = self.output_dir / "pdb_chain_go.csv"

        output_path.parent.mkdir(parents=True, exist_ok=True)

        # If file exists try to verify completeness
        if output_path.exists():
            try:
                resp = requests.head(csv_url, timeout=30)
                expected = int(resp.headers.get("Content-Length", 0))
                actual = output_path.stat().st_size
                if expected and actual >= expected:
                    logger.info(f"SIFTS CSV already exists and appears complete: {output_path}")
                    # cache path for other methods
                    self._sifts_csv_path = str(output_path)
                    return output_path
                else:
                    logger.info("Existing SIFTS CSV appears incomplete; removing and re-downloading")
                    output_path.unlink()
            except Exception as e:
                # If we cannot verify, assume existing file is usable (match other methods' leniency)
                logger.warning(f"Could not verify SIFTS CSV completeness ({e}); reusing existing file: {output_path}")
                self._sifts_csv_path = str(output_path)
                return output_path

        # Download file
        logger.info(f"Downloading SIFTS CSV from {csv_url} to {output_path}")
        try:
            # reuse _download_file helper (description string shown in progress bar)
            self._download_file(csv_url, output_path, "Downloading SIFTS CSV")
        except Exception as e:
            logger.error(f"Failed to download SIFTS CSV: {e}")
            raise

        # cache and clear any previously loaded map so callers reload fresh data
        self._sifts_csv_path = str(output_path)
        self._sifts_map = None

        logger.info(f"SIFTS CSV saved to {output_path}")
        return output_path

    def _is_file_complete(self, file_path: Path, url: str) -> bool:
        """Check if downloaded file is complete by comparing sizes."""
        try:
            response = requests.head(url, timeout=30)
            expected_size = int(response.headers.get('Content-Length', 0))
            actual_size = file_path.stat().st_size
            return actual_size >= expected_size
        except (requests.RequestException, ValueError) as e:
            logger.warning(f"Could not verify file size: {e}. Assuming file is complete.")
            return True
        
    def _download_file(self, url: str, output_path: Path, description: str) -> None:
        """Download a file with progress bar."""
        try:
            response = requests.get(url, stream=True, timeout=30)
            response.raise_for_status()
            
            total_size = int(response.headers.get('Content-Length', 0))
            block_size = 1024 * 256  # 256KB chunks
            
            with open(output_path, 'wb') as f, tqdm(
                total=total_size, 
                unit='B', 
                unit_scale=True, 
                desc=description, 
                ncols=80
            ) as bar:
                for chunk in response.iter_content(chunk_size=block_size):
                    if chunk:  # Filter out keep-alive chunks
                        f.write(chunk)
                        bar.update(len(chunk))
                        
        except requests.RequestException as e:
            logger.error(f"Failed to download from {url}: {e}")
            if output_path.exists():
                output_path.unlink()  # Clean up partial download
            raise

    def _extract_swissprot(self, compressed_path: Path) -> Path:
        """Extract SwissProt data from compressed archive."""
        try:
            # First decompress .gz if needed
            if compressed_path.suffix == '.gz':
                decompressed_path = decompress_gz_file(compressed_path)
            else:
                decompressed_path = compressed_path

            # Then extract .tar if needed
            if decompressed_path.suffix == '.tar':
                extracted_path = extract_and_decompress_tar_file(decompressed_path)
            else:
                extracted_path = decompressed_path
                
            logger.info(f"Extracted SwissProt to {extracted_path}")

            # Clean up the intermediate files
            compressed_path.unlink(missing_ok=True)
            decompressed_path.unlink(missing_ok=True)
            extracted_path.with_suffix('.dat.gz').unlink(missing_ok=True)
            return extracted_path
            
        except Exception as e:
            logger.error(f"Failed to extract SwissProt archive: {e}")
            raise

    def _apply_filters(self, dataset: ProteinDataset, 
                      evidence_codes: Optional[List[str]], 
                      protein_ids: Optional[List[str]]) -> ProteinDataset:
        """Apply evidence code and protein ID filters to the dataset."""
        filtered_dataset = dataset
        
        if evidence_codes:
            logger.info(f"Filtering by evidence codes: {evidence_codes}")
            filtered_dataset = filtered_dataset.filter_by_evidence(evidence_codes)
            
        if protein_ids:
            logger.info(f"Filtering by {len(protein_ids)} protein IDs")
            filtered_dataset = filtered_dataset.filter_by_protein_ids(protein_ids)
            
        return filtered_dataset

    def _get_output_path(self, output_filename: str, version: str, go_source: str = "uniprot") -> Path:
        """Determine the appropriate output path based on filtering and dataset name.

        Appends a -gosrc-{go_source} tag to the filename to separate datasets by GO source.
        """
        base_dir = get_data_root() / "raw" / "uniprot" / f"release_{version}"
        filename = f"{output_filename}-gosrc-{go_source}"
        return base_dir / filename

    def _save_dataset(self, dataset: ProteinDataset, output_path: Path, go_source: str = "uniprot") -> None:
        """Save dataset in both CSV and JSON formats.

        If output_path already contains the gosrc tag, it is used as-is; otherwise the tag is appended.
        """
        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # If caller didn't include gosrc in output_path name, append it to keep naming consistent
        gosrc_tag = f"-gosrc-{go_source}"
        if gosrc_tag not in output_path.name:
            base_path = output_path.parent / f"{output_path.name}{gosrc_tag}"
        else:
            base_path = output_path

        csv_path = base_path.with_suffix(".csv")
        json_path = base_path.with_suffix(".json")

        dataset.save(csv_path, fmt="csv")
        dataset.save(json_path, fmt="json")

        logger.info(f"Saved dataset with {len(dataset.records)} records:")
        logger.info(f"  - CSV: {csv_path}")
        logger.info(f"  - JSON: {json_path}")
    
    def _check_existing_filtered_dataset(self, evidence_codes: Optional[List[str]], version: str, go_source: str = "uniprot") -> Optional[Path]:
        """
        Check if a filtered dataset already exists for the given parameters.
        
        Args:
            dataset_name: Name of the dataset
            evidence_codes: List of evidence codes used for filtering
            
        Returns:
            Path to existing dataset if found, None otherwise
        """

        # build expected base path using _get_output_path so naming is consistent
        filename_base = f"uniprot_{version}-filtered-by-{','.join(sorted(evidence_codes)) if evidence_codes else 'None'}"
        expected_base = self._get_output_path(filename_base, version, go_source)
        expected_path: Path = expected_base.with_suffix(".json")

        if not expected_path.exists():
            logger.debug(f"No existing filtered dataset found at: {expected_path}")
            return None
        
        # Check if the dataset metadata matches our requirements
        try:
            dataset = ProteinDataset()
            dataset.load(input_path=expected_path)
            
            # Check if dataset has records
            if len(dataset.records) == 0:
                logger.warning(f"Existing dataset is empty: {expected_path}")
                return None

            logger.info(f"Found compatible existing filtered dataset with {len(dataset.records)} records")
            return expected_path
            
        except Exception as e:
            logger.warning(f"Could not load existing dataset {expected_path}: {e}")
            return None

    def _parse_swissprot(self, swissprot_path: Path, extract_pdb_chains: bool = False, go_source: str = "uniprot") -> ProteinDataset:
        logger.info(f"Parsing SwissProt file: {swissprot_path} with GO source: {go_source}")
        dataset = ProteinDataset()
        pdb_chain_data = {}  # Store PDB chain mapping for extraction

        with open(swissprot_path, 'r') as infile:
            entry_id = ""
            afdb_id = ""
            pdb_code_list = []
            taxonomy_list = []
            go_annotation_list = []
            evidence_code_list = []
            sequence = ""
            current_pdb_chains = []

            for line in infile:
                if line.startswith("ID"):
                    # If we have an existing entry, process and store it
                    if entry_id:
                        # Merge same GO IDs by collecting evidence codes
                        go_map = defaultdict(set)  # go_id -> set(evidence)
                        for go, ev in zip(go_annotation_list, evidence_code_list):
                            if not go:
                                continue
                            if ev and ev != "":
                                go_map[go].add(str(ev))
                            else:
                                _ = go_map[go]
                        go_annotations = [GOAnnotation(term_id=g, aspect=None, evidence_code=sorted(list(es))) for g, es in go_map.items()]

                        # Build basic structure list (no chain info yet), keep unique pdb ids (lowercased)
                        seen = set()
                        base_structs: List[StructureInfo] = []
                        for p in pdb_code_list:
                            pid = (p or "").lower()
                            if not pid or pid in seen:
                                continue
                            seen.add(pid)
                            base_structs.append(StructureInfo(source="pdb", structure_id=pid))
                        if afdb_id:
                            base_structs.append(StructureInfo(source="afdb", structure_id=afdb_id))

                        record = ProteinRecord(
                            uid=entry_id,
                            sequence=sequence.replace(" ", "").replace("\n", ""),
                            go_annotations=go_annotations,
                            structures=base_structs,
                            taxon_id=taxonomy_list[0] if taxonomy_list else None
                        )

                        # If SIFTS mapping requested, update GO annotations from SIFTS
                        if go_source == "sifts":
                            try:
                                sifts_path = self._download_sifts_csv()
                            except Exception as e:
                                logger.warning(f"Could not obtain SIFTS CSV for parsing: {e}")
                                sifts_path = None
                            if sifts_path and Path(sifts_path).exists():
                                record = self._get_sifts_mappings(record, str(sifts_path))
                            else:
                                logger.warning("SIFTS CSV not available; keeping original GO annotations")

                        # If chain extraction enabled, attach chain-level StructureInfo objects to the same record
                        if extract_pdb_chains and current_pdb_chains:
                            for pdb_code, chain_id, start, end in current_pdb_chains:
                                new_struct = StructureInfo(
                                    source="pdb",
                                    structure_id=(pdb_code or "").lower(),
                                    chain=chain_id,
                                    metadata={"start": start, "end": end}
                                )
                                # merge into record.structures (update existing structure if same pdb id)
                                self._merge_structure_into_list(record.structures, new_struct)

                            # keep data for separate chain dataset file as well
                            pdb_chain_data[entry_id] = {
                                'sequence': sequence.replace(" ", "").replace("\n", ""),
                                'pdb_chains': list(current_pdb_chains)
                            }

                        # Add the processed record to the dataset
                        dataset.add_record(record)

                    # Reset for new entry
                    entry_id = ""
                    afdb_id = ""
                    pdb_code_list = []
                    taxonomy_list = []
                    go_annotation_list = []
                    evidence_code_list = []
                    sequence = ""
                    current_pdb_chains = []

                if line.startswith("AC") and not entry_id:
                    parts = line.split()
                    if len(parts) > 1:
                        entry_id = parts[1].replace(";", "")

                elif line.startswith("DR   AlphaFoldDB;"):
                    afdb_id = line.split(";")[1].strip()

                elif line.startswith("DR   GO;"):
                    parts = line.split(";")
                    if len(parts) >= 3:
                        go_annotation = parts[1].strip()
                        evidence_code = parts[-1].split(":")[0].strip()
                        go_annotation_list.append(go_annotation)
                        evidence_code_list.append(evidence_code)

                elif line.startswith("DR   PDB;"):
                    pdb_code = line.split(";")[1].strip()
                    pdb_code_list.append(pdb_code.lower())

                    # Extract PDB chain information if enabled
                    if extract_pdb_chains and len(line.split(";")) >= 5:
                        chain_info = line.split(";")[4].strip().rstrip(".")
                        for segment in chain_info.split("/"):
                            match = re.match(r"([A-Za-z0-9]):(\d+)-(\d+)", segment.replace("=", ":"))
                            if match:
                                chain_id = match.group(1)
                                start = int(match.group(2))
                                end = int(match.group(3))
                                current_pdb_chains.append((pdb_code.lower(), chain_id, start, end))

                elif line.startswith("SQ   SEQUENCE"):
                    sequence = ""
                elif line.startswith("     "):
                    sequence += line.strip()

                elif "NCBI_TaxID=" in line:
                    match = re.search(r"NCBI_TaxID=(\d+)", line)
                    if match:
                        taxonomy_list.append(match.group(1))

        # Parse the last entry if exists
        if entry_id:
            go_map = defaultdict(set)
            for go, ev in zip(go_annotation_list, evidence_code_list):
                if not go:
                    continue
                if ev and ev != "":
                    go_map[go].add(str(ev))
                else:
                    _ = go_map[go]
            go_annotations = [GOAnnotation(term_id=g, aspect=None, evidence_code=sorted(list(es))) for g, es in go_map.items()]
            seen = set()
            base_structs = []
            for p in pdb_code_list:
                pid = (p or "").lower()
                if not pid or pid in seen:
                    continue
                seen.add(pid)
                base_structs.append(StructureInfo(source="pdb", structure_id=pid))
            if afdb_id:
                base_structs.append(StructureInfo(source="afdb", structure_id=afdb_id))

            record = ProteinRecord(
                uid=entry_id,
                sequence=sequence.replace(" ", "").replace("\n", ""),
                go_annotations=go_annotations,
                structures=base_structs,
                taxon_id=taxonomy_list[0] if taxonomy_list else None
            )

            if go_source == "sifts":
                try:
                    sifts_path = self._download_sifts_csv()
                except Exception as e:
                    logger.warning(f"Could not obtain SIFTS CSV for parsing: {e}")
                    sifts_path = None
                if sifts_path and Path(sifts_path).exists():
                    record = self._get_sifts_mappings(record, str(sifts_path))
                else:
                    logger.warning("SIFTS CSV not available; keeping original GO annotations")

            if extract_pdb_chains and current_pdb_chains:
                for pdb_code, chain_id, start, end in current_pdb_chains:
                    new_struct = StructureInfo(
                        source="pdb",
                        structure_id=(pdb_code or "").lower(),
                        chain=chain_id,
                        metadata={"start": start, "end": end}
                    )
                    self._merge_structure_into_list(record.structures, new_struct)
                pdb_chain_data[entry_id] = {
                    'sequence': sequence.replace(" ", "").replace("\n", ""),
                    'pdb_chains': list(current_pdb_chains)
                }

            dataset.add_record(record)

        if extract_pdb_chains and pdb_chain_data:
            # Generate an aggregated chain dataset where uid stays as UniProt ID and structures are appended
            self._save_pdb_chain_dataset(pdb_chain_data, self.output_dir, dataset)

        logger.info(f"Parsed {len(dataset.records)} protein records")
        return dataset

    def _save_pdb_chain_dataset(self,
                                    pdb_chain_data: Dict[str, Dict],
                                    output_dir: Path,
                                    original_dataset: ProteinDataset) -> Path:
        """
        Save extracted PDB chains as a ProteinDataset in JSON format.

        New behavior:
         - Keep UID as the original UniProt ID (do NOT create uid_pdb_chain records).
         - For proteins with multiple PDB/chain entries, aggregate the StructureInfo entries under the same record.
        """
        logger.info("Saving PDB chains as aggregated ProteinDataset")
        chain_dataset = ProteinDataset()

        for uniprot_id, data in pdb_chain_data.items():
            full_sequence = data.get("sequence")
            chain_info_list = data.get("pdb_chains", [])

            # Try to reuse original record metadata if available
            parent_record = original_dataset.records.get(uniprot_id)

            # Create or reuse a chain_record with the same UID as UniProt ID
            if parent_record:
                chain_record = ProteinRecord(
                    uid=parent_record.uid,
                    sequence=full_sequence or parent_record.sequence,
                    go_annotations=list(parent_record.go_annotations) if parent_record.go_annotations else [],
                    taxon_id=parent_record.taxon_id,
                    taxon_name=parent_record.taxon_name,
                    structures=[s for s in (parent_record.structures or [])],  # shallow copy
                    metadata=dict(parent_record.metadata or {})
                )
            else:
                chain_record = ProteinRecord(
                    uid=uniprot_id,
                    sequence=full_sequence,
                    go_annotations=[],
                    taxon_id=None,
                    taxon_name=None,
                    structures=[],
                    metadata={}
                )

            # Append chain-level StructureInfo entries, avoiding duplicates
            for pdb_id, chain_id, start, end in chain_info_list:
                new_struct = StructureInfo(
                    source="pdb",
                    structure_id=(pdb_id or "").lower(),
                    chain=chain_id,
                    metadata={"start": start, "end": end}
                )
                self._merge_structure_into_list(chain_record.structures, new_struct)

            # Add or merge the chain_record into the chain_dataset (avoid duplicate UIDs)
            if uniprot_id in chain_dataset.records:
                existing = chain_dataset.records[uniprot_id]
                # merge sequence if missing
                if not existing.sequence and chain_record.sequence:
                    existing.sequence = chain_record.sequence
                # merge annotations if missing
                if not existing.go_annotations and chain_record.go_annotations:
                    existing.go_annotations = chain_record.go_annotations
                # merge structures
                for s in chain_record.structures:
                    self._merge_structure_into_list(existing.structures, s)
            else:
                chain_dataset.add_record(chain_record)

        output_path = output_dir / "pdb_chain_dataset.json"
        chain_dataset.save(output_path)
        logger.info(f"Saved {len(chain_dataset.records)} chain records to {output_path}")
        return output_path
    

    def _load_sifts_csv(self, csv_path: str) -> dict:
        """
        Load SIFTS CSV once and return mapping: pdb_id_lower -> list of (GO_ID, EVIDENCE).
        Uses usecols to avoid mixed-type columns and lowercases PDB codes.
        Handles files with leading comment/metadata lines and variant column names.
        """
        if getattr(self, "_sifts_map", None) is not None and getattr(self, "_sifts_csv_path", None) == str(csv_path):
            return self._sifts_map

        usecols = ["PDB", "GO_ID", "EVIDENCE"]
        # first attempt: try reading only the needed columns, skipping comment lines
        try:
            df = pd.read_csv(
                csv_path,
                usecols=usecols,
                dtype={"PDB": str, "GO_ID": str, "EVIDENCE": str},
                low_memory=False,
                comment="#",
            )
        except ValueError as e:
            # fallback: read whole header/body, detect equivalent column names, then select/rename
            logger.debug(f"pd.read_csv usecols failed ({e}), falling back to full read to detect columns")
            df_full = pd.read_csv(csv_path, dtype=str, low_memory=False, comment="#")
            cols_normalized = {c: c.strip().upper() for c in df_full.columns}

            # helper to find actual column name by case-insensitive match
            def find_col(target):
                target_up = target.strip().upper()
                for actual, norm in cols_normalized.items():
                    if norm == target_up:
                        return actual
                # also try contains (e.g., "GO_ID" might appear as "GO ID")
                for actual, norm in cols_normalized.items():
                    if target_up.replace("_", "") in norm.replace("_", ""):
                        return actual
                return None

            pdb_col = find_col("PDB")
            go_col = find_col("GO_ID") or find_col("GO")
            evidence_col = find_col("EVIDENCE") or find_col("EVID")

            if not pdb_col or not go_col or not evidence_col:
                logger.error(
                    "SIFTS CSV does not contain required columns. "
                    f"Detected columns: {list(df_full.columns)}"
                )
                raise ValueError(
                    f"Required columns not found in SIFTS CSV. Found: {list(df_full.columns)}"
                )

            # select and rename to canonical names
            df = df_full[[pdb_col, go_col, evidence_col]].rename(
                columns={pdb_col: "PDB", go_col: "GO_ID", evidence_col: "EVIDENCE"}
            )

        # normalize pdb ids to lowercase and strip
        df["PDB"] = df["PDB"].astype(str).str.strip().str.lower()
        sifts_map = defaultdict(list)
        for _, r in df.iterrows():
            pdb = r["PDB"]
            if pd.isna(pdb) or pdb == "":
                continue
            sifts_map[pdb].append((r["GO_ID"], r["EVIDENCE"]))
        # cache on downloader instance
        self._sifts_map = sifts_map
        self._sifts_csv_path = str(csv_path)
        return sifts_map

    def _get_sifts_mappings(self, protein_record: ProteinRecord, csv_path: str) -> ProteinRecord:
        """
        Update GO annotations for a given protein record using SIFTS data from a CSV file.
        Uses prebuilt dict lookup for speed.
        """
        # accumulate GO_ID -> set(evidence)
        go_evidence_map: Dict[str, set] = defaultdict(set)
        updated_ids = []

        try:
            sifts_map = self._load_sifts_csv(csv_path)

            # collect GO annotations per protein without repeated full-DF filtering
            seen = set()  # avoid duplicate GO terms
            for structure in protein_record.structures:
                if structure.source != "pdb":
                    logger.debug(f"Skipping structure with source {structure.source} for protein_record {protein_record.uid}")
                    continue

                pdb_id = (structure.structure_id or "").strip().lower()
                if not pdb_id:
                    logger.warning(f"Empty PDB ID for structure in protein_record: {protein_record.uid}")
                    continue

                logger.debug(f"Lookup SIFTS rows for PDB ID: {pdb_id}")
                entries = sifts_map.get(pdb_id)
                if not entries:
                    logger.warning(f"No GO data found for PDB ID: {pdb_id}")
                    continue

                for go_id, evidence in entries:
                    if not go_id:
                        continue
                    ev = str(evidence) if pd.notna(evidence) and evidence is not None else None
                    if ev:
                        go_evidence_map[str(go_id)].add(ev)
                    else:
                        _ = go_evidence_map[str(go_id)]
                updated_ids.append(pdb_id)

            # convert to GOAnnotation objects with evidence_code list
            final_annotations = []
            for go_id, ev_set in go_evidence_map.items():
                ev_list = sorted(list(ev_set)) if ev_set else []
                final_annotations.append(GOAnnotation(term_id=go_id, aspect=None, evidence_code=ev_list))

            protein_record.go_annotations = final_annotations
            logger.info(f"Updated GO annotations for {protein_record.uid} using SIFTS CSV")
            logger.info(f"Updated PDB IDs: {', '.join(sorted(set(updated_ids))) if updated_ids else 'None'}")

        except Exception as e:
            logger.error(f"Unexpected error while processing SIFTS data for {protein_record.uid}: {e}")
            raise RuntimeError(f"Error processing SIFTS data for PDB ID: {protein_record.uid}")

        return protein_record


class PDBDownloader(BaseDownloader):
    """
    Downloader class for retrieving PDB structures using Graphein utilities.

    Supports downloading structure files in parallel using multiprocessing.
    """

    def __init__(self, output_dir: Path):
        """
        Initialize the downloader.

        Args:
            output_dir (Path): Directory to store downloaded PDB files.
        """
        super().__init__(output_dir)

    def download(
        self,
        ids: Optional[Union[str, List[str]]] = None,
        format: Literal["pdb", "mmcif", "cif", "bcif"] = "pdb",
        overwrite: bool = False,
        max_workers: int = 8,
        chunksize: int = 16,
    ) -> Path:
        """
        Downloads PDB structures using Graphein's parallel downloader.

        Args:
            ids (Union[str, List[str]]): PDB IDs (e.g., '1AKE').
            format (str): Structure format to download.
            overwrite (bool): Overwrite existing files if True.
            max_workers (int): Number of parallel workers.
            chunksize (int): Chunk size per worker.

        Returns:
            Path: Directory where structures were saved.
        """
        if ids is None or ids == []:
            logger.warning("No PDB IDs provided for download.")
            return self.output_dir

        if isinstance(ids, str):
            ids = [ids]

        logger.info(f"Downloading {len(ids)} PDB structures to {self.output_dir}")
        download_pdb_multiprocessing(
            pdb_codes=ids,
            out_dir=self.output_dir,
            format=format,
            overwrite=overwrite,
            max_workers=max_workers,
            chunksize=chunksize,
        )
        return self.output_dir


class AFDBDownloader(BaseDownloader):
    """
    Downloader class for retrieving AlphaFold DB models using Graphein utilities.

    Supports downloading .pdb and optionally aligned score files.
    """

    def __init__(self, output_dir: Path):
        """
        Initialize the downloader.

        Args:
            output_dir (Path): Directory to store downloaded AlphaFold structures.
        """
        super().__init__(output_dir)

    def download(
        self,
        ids: Optional[Union[str, List[str]]] = None,
        version: int = 4,
        aligned_score: bool = False,
        rename: bool = True,
    ) -> Path:
        """
        Download AlphaFold models by UniProt ID.

        Args:
            ids (Union[str, List[str]]): UniProt IDs (e.g., 'P00533').
            version (int): AlphaFold model version.
            aligned_score (bool): Whether to also download predicted aligned error.
            rename (bool): Rename files to `<uniprot_id>.pdb`.

        Returns:
            Path: Directory where structures were saved.
        """
        if ids is None:
            logger.warning("No AlphaFold UniProt IDs provided for download.")
            return self.output_dir

        if isinstance(ids, str):
            ids = [ids]

        logger.info(f"Downloading {len(ids)} AlphaFold models to {self.output_dir}")
        for uid in ids:
            result = download_alphafold_structure(
                uniprot_id=uid,
                version=version,
                out_dir=str(self.output_dir),
                rename=rename,
                pdb=True,
                aligned_score=aligned_score,
            )
            if result is None:
                logger.warning(f"Could not download AlphaFold structure for {uid}")

        return self.output_dir


class GODownloader(BaseDownloader):
    """
    Downloader class for retrieving Gene Ontology (GO) files and extracting term metadata.

    This class supports downloading a specific version of the Gene Ontology from the
    official GO archive and extracting basic term information (GO ID, Name, Namespace)
    into a CSV file.

    Example:
        downloader = GODownloader(output_dir=Path("data/go"))
        obo_path = downloader.download("2024-11-03")
        csv_path = downloader.extract_terms(obo_path)
        # Alternatively, use the download_and_extract method
        csv_path = downloader.download_and_extract("2024-11-03")
    """

    def __init__(self, output_dir: Path = Path("data/go")):
        """
        Initialize the GO downloader.

        Args:
            output_dir (Path): Directory where GO files will be downloaded and saved.
        """
        super().__init__(output_dir)
        self.go_base_url = "https://release.geneontology.org"

    def download(self, go_version: str) -> Path:
        """
        Download a specific GO release version as an OBO file.

        Args:
            go_version (str): GO release version (e.g., "2024-11-03").

        Returns:
            Path: Path to the downloaded `go-basic.obo` file.
        """
        url = f"{self.go_base_url}/{go_version}/ontology/go-basic.obo"
        release_dir = self.output_dir / go_version
        release_dir.mkdir(parents=True, exist_ok=True)
        file_path = release_dir / "go-basic.obo"

        logger.info(f"Downloading GO file from {url} ...")
        
        if file_path.exists():
            response = requests.head(url)
            expected_size = int(response.headers.get('Content-Length', 0))
            actual_size = file_path.stat().st_size
            if actual_size < expected_size:
                logger.info("File is incomplete, deleting and downloading again")
                file_path.unlink()
                return self.download(go_version)  # Recursive call to retry
            else:
                logger.info(f"GO file already exists: {file_path}")
                return file_path
        
        try:
            response = requests.get(url, stream=True)
            response.raise_for_status()
        except requests.RequestException as e:
            logger.error(f"Failed to download GO file: {e}")
            raise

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

    def extract_terms(self, file_path: Path) -> Path:
        """
        Extracts GO term metadata from a `.obo` file and saves it to a `.csv`.

        Args:
            file_path (Path): Path to the GO `.obo` file.

        Returns:
            Path: Path to the output CSV file containing ["GO_ID", "Name", "Namespace"].
        """
        terms: list[list[str]] = []
        go_id = go_name = go_namespace = None
        in_term_block = False

        if file_path.with_suffix(".csv").exists():
            logger.info(f"GO terms CSV already exists: {file_path.with_suffix('.csv')}")
            return file_path.with_suffix(".csv")
        
        logger.info(f"Parsing GO terms from {file_path} ...")

        try:
            with open(file_path, encoding="utf-8") as fh:
                for raw_line in fh:
                    line = raw_line.strip()

                    if line.startswith("["):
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

            if in_term_block and go_id and go_name and go_namespace:
                terms.append([go_id, go_name, go_namespace]) 
                           
            df = pd.DataFrame(terms, columns=["GO_ID", "Name", "Namespace"])
            csv_out = file_path.with_suffix(".csv")
            df.to_csv(csv_out, index=False)

            logger.info(f"Extracted {len(df):,} GO terms → {csv_out}")
            return csv_out

        except FileNotFoundError:
            logger.error(f"File not found: {file_path}")
            raise FileNotFoundError(f"File not found: {file_path}")
        except Exception as exc:
            logger.error(f"Failed to extract GO terms from {file_path}: {exc}")
            raise Exception(f"Failed to extract GO terms from {file_path}: {exc}")

    def download_and_extract(self, go_version: str) -> Path:
        """
        Download and extract GO terms from a specific version.

        Args:
            go_version (str): GO release version (e.g., "2024-11-03").

        Returns:
            Path: Path to the output CSV file containing ["GO_ID", "Name", "Namespace"].
        """
        obo_path = self.download(go_version)
        return self.extract_terms(obo_path)

class UniProtCurrentFastaDownloader(BaseDownloader):
    """
    Downloader for UniProt SwissProt Current FASTA sequence files.
    Downloads the current release of uniprot_sprot.fasta.gz from UniProt FTP.
    """
    
    def __init__(self, output_dir: Path):
        super().__init__(output_dir)
        self.url = "https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/complete/uniprot_sprot.fasta.gz"

    def download(self) -> Path:
        """
        Download UniProt SwissProt FASTA file from current release.
        
        Returns:
            Path to the downloaded FASTA file
        """
        logger.info(f"Starting UniProt FASTA download to {self.output_dir}")
        
        output_path = self.output_dir / "uniprot_sprot.fasta.gz"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Check if file already exists and is complete
        if output_path.exists():
            if self._is_file_complete(output_path):
                logger.info(f"UniProt FASTA file already exists and is complete: {output_path}")
                return output_path
            else:
                logger.info("Existing file is incomplete, re-downloading...")
                output_path.unlink()
        
        # Download the file
        logger.info(f"Downloading UniProt FASTA from {self.url}")
        self._download_file(output_path)
        
        return output_path

    def _is_file_complete(self, file_path: Path) -> bool:
        """Check if downloaded file is complete by comparing sizes."""
        try:
            response = requests.head(self.url, timeout=30)
            expected_size = int(response.headers.get('Content-Length', 0))
            actual_size = file_path.stat().st_size
            return actual_size >= expected_size
        except (requests.RequestException, ValueError) as e:
            logger.warning(f"Could not verify file size: {e}. Assuming file is complete.")
            return True
        
    def _download_file(self, output_path: Path) -> None:
        """Download a file with progress bar."""
        try:
            response = requests.get(self.url, stream=True, timeout=30)
            response.raise_for_status()
            
            total_size = int(response.headers.get('Content-Length', 0))
            block_size = 1024 * 256  # 256KB chunks
            
            with open(output_path, 'wb') as f, tqdm(
                total=total_size, 
                unit='B', 
                unit_scale=True, 
                desc="Downloading UniProt FASTA", 
                ncols=80
            ) as bar:
                for chunk in response.iter_content(chunk_size=block_size):
                    if chunk:  # Filter out keep-alive chunks
                        f.write(chunk)
                        bar.update(len(chunk))
                        
        except requests.RequestException as e:
            logger.error(f"Failed to download from {self.url}: {e}")
            if output_path.exists():
                output_path.unlink()  # Clean up partial download
            raise

    def extract(self, fasta_gz_path: Path, keep_compressed: bool = True) -> Path:
        """
        Extract the downloaded FASTA.gz file.
        
        Args:
            fasta_gz_path: Path to the compressed FASTA file
            keep_compressed: Whether to keep the original .gz file after extraction
            
        Returns:
            Path to the extracted FASTA file
        """
        logger.info(f"Extracting FASTA file: {fasta_gz_path}")
        
        extracted_path = fasta_gz_path.with_suffix('')  # Remove .gz extension
        
        if extracted_path.exists():
            logger.info(f"Extracted FASTA file already exists: {extracted_path}")
            return extracted_path
        
        try:
            extracted_path = decompress_gz_file(fasta_gz_path)
            
            if not keep_compressed and fasta_gz_path.exists():
                fasta_gz_path.unlink()
                logger.info(f"Removed compressed file: {fasta_gz_path}")
            
            logger.info(f"Successfully extracted FASTA to: {extracted_path}")
            return extracted_path
            
        except Exception as e:
            logger.error(f"Failed to extract FASTA file: {e}")
            raise

    def download_and_extract(self, keep_compressed: bool = True) -> Path:
        """
        Download and extract UniProt FASTA file in one step.
        
        Args:
            keep_compressed: Whether to keep the original .gz file after extraction
            
        Returns:
            Path to the extracted FASTA file
        """
        fasta_gz_path = self.download()
        return self.extract(fasta_gz_path, keep_compressed=keep_compressed)


class GOADownloader(BaseDownloader):
    """
    Downloader for Gene Ontology Annotation (GOA) files from UniProt.
    Downloads goa_uniprot_all.gaf files which contain GO annotations for all UniProt entries.
    """
    
    def __init__(self, output_dir: Path):
        super().__init__(output_dir)
        self.base_url = "http://ftp.ebi.ac.uk/pub/databases/GO/goa/old/UNIPROT/goa_uniprot_all.gaf."

    def download(self, version: str, evidence_codes: Optional[list[str]]) -> Path:
        """
        Download the GOA UniProt file for a specific version.

        Args:
            version: Optional version date (e.g., '2024-01-01').
        Returns:
            Path to the downloaded GAF file
        """
        raw_path: Path = self._download_raw(version)

        # If no filtering requested, return raw file
        if not evidence_codes:
            logger.info(f"No evidence code filtering requested. Raw GOA file: {raw_path}")
            return raw_path
        
        # Filter by evidence codes using bash streaming
        filtered_path = self._filter_by_evidence_codes_bash_streaming(
            raw_path, evidence_codes, version
        )
        logger.info(f"GOA file filtered by evidence codes {evidence_codes}: {filtered_path}")
        return filtered_path

        
    def _download_raw(self, version: str) -> Path:
        """
        Download GOA UniProt file.
        
        Args:
            version: Optional version date (e.g., '2024-01-01'). If None, downloads latest.
            output_filename: Name for the output file (without extension)
            
        Returns:
            Path to the downloaded GAF file
        """
        logger.info(f"Starting GOA download to {self.output_dir}")

        output_path = self.output_dir / f"goa_uniprot_all-{version}.gaf.gz"

        version_date_to_number = {
            "2016-06-08": 156,
            "2016-07-05": 157,
            "2016-09-16": 158,
            "2016-10-04": 159,
            "2016-11-01": 160,
            "2016-11-29": 161,
            "2017-01-17": 162,
            "2017-02-14": 163,
            "2017-03-15": 164,
            "2017-04-11": 165,
            "2017-05-08": 166,
            "2017-06-05": 167,
            "2017-07-04": 168,
            "2017-08-29": 169,
            "2017-09-25": 170,
            "2017-10-24": 171,
            "2017-11-22": 172,
            "2017-12-20": 173,
            "2018-01-31": 174,
            "2018-02-27": 175,
            "2018-03-27": 176,
            "2018-04-24": 177,
            "2018-06-05": 178,
            "2018-06-21": 179,
            "2018-07-16": 180,
            "2018-09-10": 181,
            "2018-10-11": 182,
            "2018-11-07": 183,
            "2018-12-03": 184,
            "2019-01-14": 185,
            "2019-02-14": 186,
            "2019-04-08": 187,
            "2019-05-09": 188,
            "2019-06-04": 189,
            "2019-07-02": 190,
            "2019-07-30": 191,
            "2019-10-17": 192,
            "2019-10-17": 193,
            "2019-11-12": 194,
            "2019-12-17": 195,
            "2020-03-13": 196,
            "2020-04-22": 197,
            "2020-06-17": 198,
            "2020-08-13": 199,
            "2020-10-07": 200,
            "2020-12-08": 201,
            "2021-02-17": 202,
            "2021-04-12": 203,
            "2021-06-17": 204,
            "2021-11-09": 205,
            "2022-09-16": 211,
            "2022-11-17": 212,
            "2023-02-02": 213,
            "2023-03-16": 214,
            "2023-05-18": 215,
            "2023-07-12": 216,
            "2023-09-21": 217,
            "2023-12-04": 218,
            "2024-02-09": 219,
            "2024-04-16": 220,
            "2024-06-14": 221,
            "2024-08-01": 222,
            "2024-10-21": 223,
            "2024-12-21": 224,
            "2025-03-08": 225
        }
        
        if version not in version_date_to_number:
            logger.error(f"Unknown GOA version: {version}, available versions are: {list(version_date_to_number.keys())}")
            raise ValueError(f"Unknown GOA version: {version}")

        url = f"{self.base_url}{version_date_to_number[version]}.gz"
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        if output_path.exists():
            logger.info(f"GOA file already exists: {output_path}")
            try:
                response = requests.head(url)
                expected_size = int(response.headers.get('Content-Length', 0))
                
                actual_size = output_path.stat().st_size

                if actual_size < expected_size:
                    logger.info("File is incomplete, deleting and downloading again")
                    output_path.unlink()
                    return self._download_raw(version)  # Recursive call to retry
                
                logger.info("File already exists and is complete.")
                return output_path
            
            except requests.RequestException as e:
                logger.warning(f"Could not verify file size from server: {e}. Using existing file.")
                return output_path
        
        logger.info(f"Downloading GOA from {url}")
        try:
            response = requests.get(url, stream=True)
            total_size = int(response.headers.get('Content-Length', 0))
            response.raise_for_status()

        except Exception as e:
            logger.error(f"Failed to download GOA: {e}")
            raise Exception(f"Failed to download GOA: {e}")

    def _filter_by_evidence_codes_bash_streaming(self, input_path: Path, evidence_codes: List[str], version: str) -> Path:
        """
        Use bash streaming pipeline for maximum performance.
        Equivalent to: zcat file.gz | grep "^UniProtKB" | grep -P "(\\tEXP\\t)|(\\tIDA\\t)" > output.gaf
        """
        output_path = self.output_dir / f"goa_uniprot_all-{version}_filtered_by_{'_'.join(evidence_codes)}.gaf"

        if output_path.exists():
            logger.info(f"Filtered GOA file already exists: {output_path}")
            return output_path
        
        if not evidence_codes:
            raise ValueError("No evidence codes provided for filtering. Please provide at least one evidence code.")
        
        evidence_patterns = []
        for code in evidence_codes:
            evidence_patterns.append(f"(\\t{code}\\t)")
        pattern = "|".join(evidence_patterns)
        evidence_pattern = "|".join(evidence_codes)
     
        import shlex
        inner_command = f'''gunzip -c "{input_path}" | grep "^UniProtKB" | grep -E $'\\t({evidence_pattern})\\t' > "{output_path}"'''
        bash_command = f"bash -lc {shlex.quote(inner_command)}"
        
        logger.info(f"Running bash streaming filter for evidence codes: {evidence_codes}")
        logger.info(f"Command: {bash_command}")
        #logger.info(f"Command: {awk_bash_command}")

        import subprocess
        try:
            result = subprocess.run(
                bash_command,
                shell=True,
                check=True,
                capture_output=True,
                text=True,
                timeout=3600
            )
            
            # Count lines in output for logging
            line_count = sum(1 for _ in open(output_path))
            logger.info(f"Bash streaming filter complete: {line_count} annotations kept")

            """ if input_path.exists():
                input_path.unlink()  # Remove the original gz file to save space """

            return output_path
            
        except subprocess.CalledProcessError as e:
            logger.error(f"Bash filtering failed with return code {e.returncode}")
            logger.error(f"STDOUT: {e.stdout}")
            logger.error(f"STDERR: {e.stderr}")
            
            # Clean up partial output file
            if output_path.exists():
                output_path.unlink()
                
            raise RuntimeError(f"GOA filtering failed: {e.stderr}")    
        
    def parse_goa(self, goa_version: str, evidence_codes: Optional[List[str]] = None) -> ProteinDataset:
        """
        Parse GOA GAF file into a ProteinDataset.

        Args:
            goa_version: Version of GOA data to use
            evidence_codes: Optional evidence codes filter used during download
        Returns:
            ProteinDataset containing GOA annotations    
        """
        # Get filtered GOA data path
        evidence_filter = '_'.join(evidence_codes) if evidence_codes else None
        if evidence_codes:
            goa_csv_path = self.output_dir / f"goa_uniprot_all-{goa_version}_filtered_by_{evidence_filter}.gaf"
        else:
            goa_csv_path = self.output_dir / f"goa_uniprot_all-{goa_version}.gaf.gz"
        
        if not goa_csv_path.exists():
            logger.error(f"GOA file not found: {goa_csv_path}")
            raise FileNotFoundError(f"GOA file not found: {goa_csv_path}")
        
        dataset = ProteinDataset()
        # db_object_id -> go_id -> set(evidence_codes)
        goa_annotations = defaultdict(lambda: defaultdict(set))
        protein_taxons = {}  # Store taxon IDs per protein
        aspect_map = {
            "F": "MFO",
            "P": "BPO",
            "C": "CCO",
        }

        try:
            # Read GOA file (either .gaf or .gaf.gz)
            import gzip
            opener = gzip.open if goa_csv_path.suffix == '.gz' else open
            
            with opener(goa_csv_path, 'rt') as goa_file:
                for line in goa_file:
                    if line.startswith('!') or line.strip() == '':
                        continue  # Skip comments and empty lines
                    
                    parts = line.strip().split('\t')
                    cleaned_parts = [p.strip() for p in parts if p.strip() != '']
                    if len(cleaned_parts) >= 3:
                        db_object_id = cleaned_parts[1]  # UniProt ID
                        i = 0
                        if not cleaned_parts[3].startswith("GO"):
                            i = 1
                        go_id = cleaned_parts[3 + i]         # GO term
                        evidence_code = cleaned_parts[5 + i] # Evidence code

                        if not str(cleaned_parts[6]) in aspect_map:
                            i = i + 1
                        goa_aspect = cleaned_parts[6 + i] if cleaned_parts[6 + i] in aspect_map else None  # Aspect (F, P, C)
                        if goa_aspect is None:
                            goa_aspect = cleaned_parts[6 + i - 1] if cleaned_parts[6 + i - 1] in aspect_map else None  # try - 1
                            if goa_aspect is None:
                                goa_aspect = cleaned_parts[6 + i + 1] if cleaned_parts[6 + i + 1] in aspect_map else None  # try + 1
                        aspect = aspect_map.get(goa_aspect, None)
                        
                        taxon_field = cleaned_parts[-3] # Taxon field is second last
                        taxon_id = None
                        if taxon_field.startswith("taxon:"):
                            taxon_id = taxon_field.split(":")[1]

                        if evidence_code and evidence_code != "":
                            goa_annotations[db_object_id][go_id].add(str(evidence_code))
                        else:
                            _ = goa_annotations[db_object_id][go_id]
                        #goa_annotations[db_object_id].append(
                        #    GOAnnotation(term_id=go_id, aspect=aspect, evidence_code=evidence_code)
                        #)
                        # Store taxon ID for this protein
                        if taxon_id and db_object_id not in protein_taxons:
                            protein_taxons[db_object_id] = taxon_id 
            
        except Exception as e:
            logger.error(f"Failed to parse GOA file: {e}")
            raise RuntimeError(f"Failed to parse GOA file: {e}")

        # convert map -> list of GOAnnotation with merged evidence lists
        for uniprot_id, go_map in goa_annotations.items():
            annotations = []
            for go_id, ev_set in go_map.items():
                ev_list = sorted(list(ev_set)) if ev_set else []
                annotations.append(GOAnnotation(term_id=go_id, aspect=None, evidence_code=ev_list))
            taxon_id = protein_taxons.get(uniprot_id, None)
            record = ProteinRecord(
                uid=uniprot_id,
                sequence=None,
                labels=None,
                go_annotations=annotations,
                structures=[],
                preferred_structure_id=None,
                taxon_id=taxon_id,
                taxon_name=None,
                metadata={}
            )
            dataset.add_record(record)
        
        logger.info(f"Parsed {len(dataset.records)} protein records with {sum(len(r.go_annotations) for r in dataset.records.values())} GO annotations")
        return dataset

    def filter_current_swissprot(self, goa_dataset: ProteinDataset, fasta_path: Path, goa_version: str, evidence_codes: Optional[List[str]] = None) -> ProteinDataset:
        """
        Filter GOA annotations for proteins in current SwissProt FASTA file to create a ProteinDataset.
        
        Args:
            goa_dataset: ProteinDataset containing GOA annotations
            fasta_path: Path to the current SwissProt FASTA file
            goa_version: Version of GOA data to use for filtering
            evidence_codes: Optional evidence codes filter
            
        Returns:
            ProteinDataset containing proteins from FASTA with GOA annotations
        """
        logger.info(f"Parsing current SwissProt FASTA: {fasta_path}")
        
        # Read FASTA file to get protein IDs and sequences
        fasta_proteins = {}
        try:
            from Bio import SeqIO
            with open(fasta_path, 'r') as fasta_file:
                for record in SeqIO.parse(fasta_file, 'fasta'):
                    # Extract UniProt ID from FASTA header
                    # Format: >sp|P12345|PROTEIN_SPECIES or >tr|Q9XYZ1|PROTEIN_SPECIES
                    header_parts = record.id.split('|')
                    if len(header_parts) >= 2:
                        uniprot_id = header_parts[1]
                        fasta_proteins[uniprot_id] = str(record.seq)
               
        except Exception as e:
            logger.error(f"Failed to parse FASTA file: {e}")
            raise RuntimeError(f"Failed to parse FASTA file: {e}")

        logger.info(f"Found {len(fasta_proteins)} proteins in FASTA file")
        
        dataset = ProteinDataset()
        # Create ProteinRecord for proteins that have GO annotations
        for uniprot_id, record in goa_dataset.records.items():
            if uniprot_id in fasta_proteins:
                # Get sequence from FASTA (we already filtered GOA by FASTA proteins)
                sequence = fasta_proteins[uniprot_id]
                record.sequence = sequence
                dataset.add_record(record)
        
        logger.info(f"Created dataset with {len(dataset.records)} proteins and {sum(len(r.go_annotations) for r in dataset.records.values())} GO annotations")
        return dataset

    def filter_cafa5(self, goa_dataset: ProteinDataset, cafa5_fasta_path: Path, goa_version: str, evidence_codes: Optional[List[str]] = None) -> ProteinDataset:
        """
        Filter GOA annotations for proteins in the CAFA5 FASTA file to create a ProteinDataset.
        
        Args:
            goa_dataset: ProteinDataset containing GOA annotations
            cafa5_fasta_path: Path to the CAFA5 FASTA file
            goa_version: Version of GOA data to use for filtering
            evidence_codes: Optional evidence codes filter
            
        Returns:
            ProteinDataset containing proteins from CAFA5 FASTA with GOA annotations
        """
        logger.info(f"Parsing CAFA5 FASTA: {cafa5_fasta_path}")
        
        # Read CAFA5 FASTA file to get protein IDs and sequences
        from profuse.data.io.cafa5 import load_cafa5_fasta
        cafa5_dataset = load_cafa5_fasta(cafa5_fasta_path)
        cafa5_proteins = {record.uid: record.sequence for record in cafa5_dataset.records.values()}
        
        logger.info(f"Found {len(cafa5_proteins)} proteins in CAFA5 FASTA file")

        dataset = ProteinDataset()
        # Create ProteinRecord for proteins that have GO annotations
        for uniprot_id, record in goa_dataset.records.items():
            if uniprot_id in cafa5_proteins:
                # Get sequence from CAFA5 dataset
                sequence = cafa5_proteins[uniprot_id]
                
                # Also get metadata from original CAFA5 dataset
                original_record = cafa5_dataset.records[uniprot_id]
                metadata = original_record.metadata.copy()
                metadata['source'] = 'cafa5'

                record.metadata = metadata
                record.taxon_id = record.taxon_id or original_record.taxon_id
                
                dataset.add_record(record)
        
        logger.info(f"Created dataset with {len(dataset.records)} proteins and {sum(len(r.go_annotations) for r in dataset.records.values())} GO annotations")
        return dataset


class UniProtRestAPIDownloader:
    """Downloads protein sequences from UniProt REST API."""
    
    def get_sequence(self, uniprot_id: str) -> Optional[str]:   
        """
        Retrieve protein sequence from UniProt REST API.
        
        Args:
            uniprot_id: UniProt protein identifier
            
        Returns:
            Protein sequence or None if not found
        """  

        url = f"https://rest.uniprot.org/unisave/{uniprot_id}?format=fasta&versions=1"
        
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            
            content = response.text.strip()
            if not content or 'Error' in content:
                logger.warning(f"UniProt ID {uniprot_id} not found in REST API")
                return None
            
            # Parse FASTA format
            lines = content.split('\n')
            if len(lines) < 2:
                return None
                
            sequence = ''.join(line.strip() for line in lines[1:])
            return sequence
            
        except Exception as e:
            logger.warning(f"Failed to download sequence for {uniprot_id}: {e}")
            return None

