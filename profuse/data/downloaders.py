from importlib.abc import PathEntryFinder
import logging
from math import e
import os
import time
from click import Option
import requests
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Union, Literal, Tuple
from abc import ABC, abstractmethod
import re
from collections import defaultdict
from dataclasses import dataclass
from graphein.protein.utils import download_pdb_multiprocessing, download_alphafold_structure
from profuse.data.dataset import OntologyAspect, StructureInfo, GOAnnotation, ProteinRecord, ProteinDataset
from profuse.data.utils import decompress_gz_file, extract_and_decompress_tar_file
from typing import Literal
from tqdm import tqdm
from profuse.data.utils import get_data_root, extract_zip, decompress_gz_file

logger = logging.getLogger(__name__)


StructureSourcePref = Literal["pdb", "afdb", "both"]
StructureStrategy = Literal["all_pdbs", "best_pdb", "afdb_only", "pdb_list", "afdb_fallback"]

def _pdb_key(pdb_id: str, chain: Optional[str] = None) -> str:
    return f"pdb:{pdb_id.lower()}:{chain or ''}"

def _afdb_key(uniprot_id: str) -> str:
    return f"afdb:{uniprot_id}"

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



_RESOLUTION = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*A", re.IGNORECASE)


class UniProtDownloader(BaseDownloader):
    def __init__(self, output_dir: Path):
        super().__init__(output_dir)
        self.base_url = "https://ftp.uniprot.org/pub/databases/uniprot/previous_releases/release-"
        self.current_release_base_url = "https://ftp.uniprot.org/pub/databases/uniprot/current_release"


    def download(self, protein_ids: Optional[List[str]] = None,
                 version: Optional[str] = None,
                 evidence_codes: Optional[List[str]] = None,
                 output_filename: str = "uniprot_annotations",
                 dataset_name: Optional[str] = None,
                 extract_pdb_chains: bool = False,
                 structure_source: Optional[StructureSourcePref] = None,
                 structure_strategy: Optional[StructureStrategy] = None,
                 pdb_go_mapping: Optional[Dict[str, List[Tuple[str, str]]]] = None,
                 ) -> Tuple[Path, ProteinDataset]:
        
        """
        Download and process UniProt SwissProt data.
        
        Args:
            protein_ids: Deprecated and ignored. Filter in create-dataset instead.
            version: UniProt release version (e.g., '2024_04')
            evidence_codes: Deprecated and ignored. Filter in create-dataset instead.
            output_filename: Base name for output files
            dataset_name: Deprecated and ignored.
            extract_pdb_chains: Whether to extract PDB chain-level sequences.
            structure_source: Deprecated and ignored. Filter at dataset-creation time.
            structure_strategy: Deprecated and ignored. Select best structures at dataset-creation time.
            pdb_go_mapping: Deprecated and ignored. Apply SIFTS mapping at dataset-creation time.
            
        Returns:
            Tuple of (output_path, dataset)
        """
        
        logger.info(f"Starting UniProt download to {self.output_dir}")

        if (
            protein_ids is not None
            or evidence_codes is not None
            or dataset_name is not None
            or structure_source is not None
            or structure_strategy is not None
            or pdb_go_mapping is not None
        ):
            logger.warning(
                "UniProtDownloader.download dataset-curation arguments are deprecated and ignored. "
                "protein_ids=%s evidence_codes=%s dataset_name=%s structure_source=%s "
                "structure_strategy=%s pdb_go_mapping=%s. "
                "Use create-dataset for filtered or structure-curated UniProt datasets.",
                protein_ids,
                evidence_codes,
                dataset_name,
                structure_source,
                structure_strategy,
                "provided" if pdb_go_mapping is not None else None,
            )

        # Download and parse SwissProt data
        swissprot_path = self._download_swissprot(version)
        dataset = self._parse_swissprot(swissprot_path, extract_pdb_chains=extract_pdb_chains)

        # Save the processed raw dataset without create-dataset level filtering.
        output_path = self._get_output_path(
            output_filename=output_filename,
            use_sifts=False
        )

        # Save results
        self._save_dataset(dataset, output_path)
        
        return (output_path, dataset)
    
    def _download_swissprot(self, version) -> Path:
        """Download SwissProt .dat file for the specified version."""

        if not version:
            raise ValueError("Version must be specified for UniProt download")
        final_dat_path = self.output_dir / "uniprot_sprot.dat"

        # Check if final .dat file already exists
        if final_dat_path.exists():
            logger.info(f"SwissProt .dat file already exists: {final_dat_path}")
            return final_dat_path

        candidate_urls = [
            f"{self.base_url}{version}/knowledgebase/complete/uniprot_sprot.dat.gz",
            f"{self.base_url}{version}/knowledgebase/uniprot_sprot-only{version}.tar.gz",
            f"{self.current_release_base_url}/knowledgebase/complete/uniprot_sprot.dat.gz",
        ]

        last_error: Exception | None = None
        for url in candidate_urls:
            compressed_path = self.output_dir / Path(url).name

            if compressed_path.exists():
                if self._is_file_complete(compressed_path, url):
                    logger.info("Compressed file is complete, extracting...")
                    return self._extract_swissprot(compressed_path)
                logger.info("Compressed file is incomplete, re-downloading...")
                compressed_path.unlink()

            try:
                logger.info(f"Downloading SwissProt from {url}")
                self._download_file(url, compressed_path, "Downloading SwissProt")
                return self._extract_swissprot(compressed_path)
            except requests.RequestException as e:
                last_error = e
                logger.warning("SwissProt download failed from %s: %s", url, e)
                compressed_path.unlink(missing_ok=True)
                continue

        if last_error is not None:
            raise last_error

        raise RuntimeError(f"Unable to download SwissProt for UniProt version {version}")
        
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
            extracted_path.with_suffix('.dat.gz').unlink(missing_ok=True)
            return extracted_path
            
        except Exception as e:
            logger.error(f"Failed to extract SwissProt archive: {e}")
            raise

    def _get_output_path(self, output_filename: str, use_sifts: bool = False) -> Path:
        """
        Determine the appropriate output path for the downloaded dataset.
        
        Args:
            output_filename: Base filename
            use_sifts: Whether SIFTS mappings were used
        """
        filename = f"{output_filename}-sifts" if use_sifts else output_filename
        return self.output_dir / filename
    
    def _save_dataset(self, dataset: ProteinDataset, output_path: Path) -> None:
        """Save dataset in both CSV and JSON formats."""
        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save in both formats
        csv_path = output_path.with_suffix(".csv")
        json_path = output_path.with_suffix(".json")
        
        dataset.save(csv_path, fmt="csv")
        dataset.save(json_path, fmt="json")
        
        logger.info(f"Saved dataset with {len(dataset.records)} records:")
        logger.info(f"  - CSV: {csv_path}")
        logger.info(f"  - JSON: {json_path}")
    

    def _apply_pdb_go_mapping(self, dataset: ProteinDataset, pdb_go_mapping: Dict[str, List[Tuple[str, str]]], structure_source: Optional[str] = None) -> ProteinDataset:
        """Apply PDB-GO mapping to the dataset."""
        logger.info("Applying PDB-GO mapping to dataset")
        
        added_annotations = 0
        for record in dataset.records.values():
            # Build a dict of existing GO terms -> set of evidence codes
            existing_go: Dict[str, set] = defaultdict(set)
            for ann in record.go_annotations:
                # Normalize evidence codes to set
                if isinstance(ann.evidence_code, list):
                    existing_go[ann.term_id].update(ann.evidence_code)
                elif ann.evidence_code:
                    existing_go[ann.term_id].add(ann.evidence_code)
            
            # Collect new annotations from SIFTS
            new_go: Dict[str, set] = defaultdict(set)
            
            for structure_key, structure in record.structures.items():
                # Only apply mapping to PDB structures
                if structure.source != "pdb":
                    continue
                    
                # Check if this structure has GO annotations in SIFTS
                if structure_key in pdb_go_mapping:
                    for go_id, evidence_code in pdb_go_mapping[structure_key]:
                        # Skip if this GO term + evidence code already exists
                        if go_id in existing_go and evidence_code in existing_go[go_id]:
                            continue
                        
                        new_go[go_id].add(evidence_code)
                        added_annotations += 1
            
            # Merge new annotations with existing ones
            for go_id, ev_codes in new_go.items():
                if go_id in existing_go:
                    # GO term exists, merge evidence codes
                    for ann in record.go_annotations:
                        if ann.term_id == go_id:
                            # Merge evidence codes
                            existing_codes = set(ann.evidence_code) if isinstance(ann.evidence_code, list) else {ann.evidence_code} if ann.evidence_code else set()
                            merged_codes = sorted(list(existing_codes | ev_codes))
                            ann.evidence_code = merged_codes
                            break
                else:
                    # New GO term, add it
                    annotation = GOAnnotation(
                        term_id=go_id, 
                        aspect=None,  # SIFTS doesn't provide aspect, will be filled later if GO mapping is applied
                        evidence_code=sorted(list(ev_codes))
                    )
                    record.go_annotations.append(annotation)
                        
        logger.info(f"Applied PDB-GO mapping: added {added_annotations} annotations to {len(dataset.records)} records")
        return dataset
    
    def _filter_by_structure(self, dataset: ProteinDataset,
                            structure_source: Optional[StructureSourcePref],
                            structure_strategy: Optional[StructureStrategy]) -> ProteinDataset:
        """Filter dataset by structure source and strategy."""
        logger.info(f"Filtering dataset by structure source: {structure_source}, strategy: {structure_strategy}")
        filtered_dataset = ProteinDataset()

        if structure_source == "pdb":
            logger.info("Filtering structures by PDB source")
        elif structure_source == "afdb":
            logger.info("Filtering structures by AlphaFold DB source")
        else:
            logger.info("Filtering structures by all sources")
        
        if structure_strategy == "best_pdb":
            logger.info("Selecting best PDB structure based on resolution")
    
        
        for record in dataset.records.values():
            # record.structures is a Dict[str, StructureInfo], iterate over values
            structure_list = list(record.structures.values())
            selected_structures = {}  # Will be a dict again
            
            if structure_source == "pdb":
                # logger.info("Filtering structures by PDB source")
                selected_structures = {k: v for k, v in record.structures.items() if v.source == "pdb"}
            elif structure_source == "afdb":
                # logger.info("Filtering structures by AlphaFold DB source")
                selected_structures = {k: v for k, v in record.structures.items() if v.source == "afdb"}
            else:
                # logger.info("Filtering structures by all sources")
                selected_structures = record.structures.copy()

            if structure_strategy == "best_pdb":
                # logger.info("Selecting best PDB structure based on resolution")
                best_struct = record.get_best_structure()
                if best_struct:
                    # Create a dict with the best structure
                    # Use the preferred_structure_id as key if available
                    key = record.preferred_structure_id or f"pdb:{best_struct.structure_id}:{best_struct.chain or ''}"
                    selected_structures = {key: best_struct}
                else:
                    selected_structures = {}

            if selected_structures:
                new_record = ProteinRecord(
                    uid=record.uid,
                    sequence=record.sequence,
                    go_annotations=record.go_annotations,
                    structures=selected_structures,
                    taxon_id=record.taxon_id,
                    taxon_name=record.taxon_name,
                    metadata=record.metadata
                )
                filtered_dataset.add_record(new_record)
                
        logger.info(f"Filtered dataset: {len(filtered_dataset.records)} records with structures")
        return filtered_dataset

    def _parse_swissprot(self, swissprot_path: Path, extract_pdb_chains: bool = False) -> ProteinDataset:
        logger.info(f"Parsing SwissProt file: {swissprot_path}")
        dataset = ProteinDataset()
        pdb_chain_data = {}
        
        with open(swissprot_path, 'r') as infile:
            entry_id = ""
            afdb_id = ""
            pdb_code_list = []
            taxonomy_list = []
            go_annotation_dict = defaultdict(set)  # GO term -> set of evidence codes
            sequence = ""
            current_pdb_chains = []
            
            for line in infile:
                if line.startswith("ID"):
                    if entry_id:
                        # Aggregate evidence codes for same GO term
                        go_annotations = [
                            GOAnnotation(term_id=go_id, aspect=None, evidence_code=sorted(list(ev_codes)))
                            for go_id, ev_codes in go_annotation_dict.items()
                        ]
                        
                        # Build structures dict with chain info if available
                        structures = {}
                        
                        # Use current_pdb_chains if extract_pdb_chains is enabled
                        if extract_pdb_chains and current_pdb_chains:
                            for pdb_id, chain_id, start, end, method, resolution in current_pdb_chains:
                                key = _pdb_key(pdb_id, chain_id)
                                structures[key] = StructureInfo(
                                    source="pdb",
                                    structure_id=pdb_id,
                                    chain=chain_id,
                                    resolution=resolution,
                                    method=method,
                                    metadata={"start": start, "end": end}
                                )
                        else:
                            # Fallback: use pdb_code_list without chain info
                            for pdb_code in pdb_code_list:
                                key = _pdb_key(pdb_code, None)
                                structures[key] = StructureInfo(source="pdb", structure_id=pdb_code)
                        
                        if afdb_id:
                            key = _afdb_key(entry_id)
                            structures[key] = StructureInfo(source="afdb", structure_id=afdb_id)
                        
                        record = ProteinRecord(
                            uid=entry_id,
                            sequence=sequence.replace(" ", "").replace("\n", ""),
                            go_annotations=go_annotations,
                            structures=structures,
                            taxon_id=taxonomy_list[0] if taxonomy_list else None
                        )
                        dataset.add_record(record)
                        
                        if extract_pdb_chains and current_pdb_chains:
                            pdb_chain_data[entry_id] = {
                                'sequence': sequence.replace(" ", "").replace("\n", ""),
                                'pdb_chains': current_pdb_chains
                            }

                    entry_id = ""
                    afdb_id = ""
                    pdb_code_list = []
                    taxonomy_list = []
                    go_annotation_dict = defaultdict(set)  # Reset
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
                        go_id = parts[1].strip()
                        evidence_code = parts[-1].split(":")[0].strip()
                        go_annotation_dict[go_id].add(evidence_code)  # Aggregate

                elif line.startswith("DR   PDB;"):
                    parts = line.split(';')
                    if parts and parts[-1].endswith('.'):
                        parts[-1] = parts[-1].rstrip('.')

                    pdb_code = parts[1].strip().lower() if len(parts) >= 2 else ""
                    method = parts[2].strip().replace(".", "") if len(parts) >= 3 else None
                    resolution: Optional[float] = None
                    pdb_code_list.append(pdb_code)

                    if len(parts) >= 4:
                        m = _RESOLUTION.search(parts[3])
                        if m:
                            try:
                                resolution = float(m.group(1))
                            except Exception:
                                resolution = None

                    # COMPLETE FIX: Chain extraction with comma-separated groups
                    if extract_pdb_chains and len(parts) >= 5:
                        chain_info = parts[4].strip()  # "A/D=80-126, B/E=129-333"
                        
                        if '=' not in chain_info:
                            continue  # No mapping info
                        
                        # Step 1: Split by comma to get separate chain groups
                        # "A/D=80-126, B/E=129-333" → ["A/D=80-126", "B/E=129-333"]
                        chain_groups = [g.strip() for g in chain_info.split(',')]
                        
                        for group in chain_groups:
                            if '=' not in group:
                                continue
                            
                            # Step 2: Parse each group
                            # Format: "CHAIN1/CHAIN2/...=START-END"
                            chains_part, mapping_part = group.split('=', 1)
                            
                            # Parse mapping (START-END)
                            match = re.match(r"(\d+)-(\d+)", mapping_part.strip())
                            if not match:
                                continue
                            
                            start = int(match.group(1))
                            end = int(match.group(2))
                            
                            # Step 3: Extract all chains in this group
                            # "A/D" → ["A", "D"]
                            chain_ids = chains_part.split('/')
                            for chain_id in chain_ids:
                                chain_id = chain_id.strip()
                                if chain_id:
                                    current_pdb_chains.append((pdb_code, chain_id, start, end, method, resolution))

                elif line.startswith("SQ   SEQUENCE"):
                    sequence = ""
                elif line.startswith("     "):
                    sequence += line.strip()

                elif "NCBI_TaxID=" in line:
                    match = re.search(r"NCBI_TaxID=(\d+)", line)
                    if match:
                        taxonomy_list.append(match.group(1))

        # Process last entry
        if entry_id:
            go_annotations = [
                GOAnnotation(term_id=go_id, aspect=None, evidence_code=sorted(list(ev_codes)))
                for go_id, ev_codes in go_annotation_dict.items()
            ]
            
            structures = {}
            if extract_pdb_chains and current_pdb_chains:
                for pdb_id, chain_id, start, end, method, resolution in current_pdb_chains:
                    key = _pdb_key(pdb_id, chain_id)
                    structures[key] = StructureInfo(
                        source="pdb",
                        structure_id=pdb_id,
                        chain=chain_id,
                        resolution=resolution,
                        method=method,
                        metadata={"start": start, "end": end}
                    )
            else:
                for pdb_code in pdb_code_list:
                    key = _pdb_key(pdb_code, None)
                    structures[key] = StructureInfo(source="pdb", structure_id=pdb_code)
            
            if afdb_id:
                key = _afdb_key(entry_id)
                structures[key] = StructureInfo(source="afdb", structure_id=afdb_id)
            
            record = ProteinRecord(
                uid=entry_id,
                sequence=sequence.replace(" ", "").replace("\n", ""),
                go_annotations=go_annotations,
                structures=structures,
                taxon_id=taxonomy_list[0] if taxonomy_list else None
            )
            dataset.add_record(record)
            
            if extract_pdb_chains and current_pdb_chains:
                pdb_chain_data[entry_id] = {
                    'sequence': sequence.replace(" ", "").replace("\n", ""),
                    'pdb_chains': current_pdb_chains
                }

        if extract_pdb_chains and pdb_chain_data:
            logger.info("Enriching PDB structures with coverage and length information...")
            dataset = self._enrich_pdb_structures_with_coverage(dataset)
            self._generate_pdb_chain_dataset(pdb_chain_data, self.output_dir, dataset)


        logger.info(f"Parsed {len(dataset.records)} protein records")
        return dataset
    
    def _generate_pdb_chain_dataset(self,
                                pdb_chain_data: Dict[str, Dict],
                                output_dir: Path,
                                original_dataset: ProteinDataset) -> Path:
        """
        Save extracted PDB chains as a ProteinDataset in JSON format.

        Args:
            pdb_chain_data: Dict mapping UniProt ID → sequence and list of (pdb_id, chain, start, end, method, resolution)
            output_dir: Where to save the dataset
            original_dataset: The original UniProt ProteinDataset (for GO annotations, coverage, length, etc.)

        Returns:
            Path to the saved dataset
        """
        logger.info("Saving PDB chains as ProteinDataset")
        chain_dataset = ProteinDataset()

        for uniprot_id, data in pdb_chain_data.items():
            full_sequence = data["sequence"]
            chain_info_list = data["pdb_chains"]
            parent_record = original_dataset.records.get(uniprot_id)

            for pdb_id, chain_id, start, end, method, resolution in chain_info_list:
                uid = f"{uniprot_id}_{pdb_id}_{chain_id}"
                subseq = full_sequence[start - 1:end]
                
                # Get coverage and length from parent record's structure
                coverage = None
                length = None
                
                if parent_record:
                    # Look up the corresponding structure in parent record
                    parent_structure_key = f"pdb:{pdb_id}:{chain_id}"
                    parent_structure = parent_record.structures.get(parent_structure_key)
                    
                    if parent_structure:
                        coverage = parent_structure.coverage
                        length = parent_structure.length

            structure_key = f"pdb:{pdb_id}:{chain_id}"
            
            record = ProteinRecord(
                uid=uid,
                sequence=subseq,
                go_annotations=parent_record.go_annotations if parent_record else [],
                taxon_id=parent_record.taxon_id if parent_record else None,
                taxon_name=parent_record.taxon_name if parent_record else None,
                structures={
                    structure_key: StructureInfo(
                        source="pdb",
                        structure_id=pdb_id,
                        chain=chain_id,
                        resolution=resolution,
                        method=method,
                        coverage=coverage,
                        length=length,    
                        metadata={"start": start, "end": end}
                    )
                },
                metadata={"parent_uid": uniprot_id}
            )
            chain_dataset.add_record(record)

        output_path = output_dir / "pdb_chain_dataset.json"
        chain_dataset.save(output_path, fmt="json")
        logger.info(f"Saved {len(chain_dataset.records)} chain records to {output_path}")
        return output_path
    


    def _enrich_pdb_structures_with_coverage(self, dataset: ProteinDataset) -> ProteinDataset:
        """
        Enrich PDB structures with coverage and length information from pdb_chain_uniprot.csv.

        Coverage = (SP_END - SP_BEG + 1) / len(uniprot_sequence)
        Length = (RES_END - RES_BEG + 1)

        Args:
            dataset: ProteinDataset with PDB structures
            
        Returns:
            Enriched ProteinDataset
        """
        from profuse.data.downloaders import SIFTSDownloader

        # Check if SIFTS pdb_chain_uniprot.csv exists
        
        sifts_dir = get_data_root() / "raw" / "sifts"

        sifts_downloader = SIFTSDownloader(sifts_dir)

        try:
            # Ensure SIFTS files are downloaded
            sifts_files = sifts_downloader.ensure_downloaded()
            
            if not sifts_files.pdb_chain_uniprot_csv or not sifts_files.pdb_chain_uniprot_csv.exists():
                logger.warning("pdb_chain_uniprot.csv not found. Skipping coverage/length enrichment.")
                return dataset

            logger.info(f"Reading pdb_chain_uniprot.csv for coverage/length enrichment from {sifts_files.pdb_chain_uniprot_csv}")

            import pandas as pd
            
            # Read the CSV file
            uniprot_df = pd.read_csv(
                sifts_files.pdb_chain_uniprot_csv,
                dtype=str,
                low_memory=False,
                comment="#"
            )
            
            # Normalize column names
            uniprot_df.columns = [c.strip().upper() for c in uniprot_df.columns]
            
            # Build lookup dictionary: (pdb_id.lower(), chain) -> row
            lookup = {}
            for _, row in uniprot_df.iterrows():
                pdb_id = str(row.get("PDB", "")).strip().lower()
                chain = str(row.get("CHAIN", "")).strip()
                
                if pdb_id and chain:
                    key = (pdb_id, chain)
                    lookup[key] = row
            
            logger.info(f"Built lookup table with {len(lookup)} PDB chain mappings")
            
            # Enrich structures in dataset
            enriched_count = 0
            
            for record in dataset.records.values():
                uniprot_sequence_length = len(record.sequence) if record.sequence else None
                
                for struct_key, structure in record.structures.items():
                    # Only process PDB structures
                    if structure.source != "pdb":
                        continue
                    
                    # Get PDB ID and chain from structure
                    pdb_id = structure.structure_id.lower() if structure.structure_id else None
                    chain = structure.chain
                    
                    if not pdb_id or not chain:
                        continue
                    
                    # Lookup in pdb_chain_uniprot.csv
                    lookup_key = (pdb_id, chain)
                    if lookup_key not in lookup:
                        continue
                    
                    row = lookup[lookup_key]
                    
                    # Extract values (handle None/empty strings)
                    try:
                        sp_beg = row.get("SP_BEG")
                        sp_end = row.get("SP_END")
                        res_beg = row.get("RES_BEG")
                        res_end = row.get("RES_END")
                        
                        # Convert to int if possible
                        sp_beg = int(sp_beg) if sp_beg and str(sp_beg).strip() not in ["", "None", "nan"] else None
                        sp_end = int(sp_end) if sp_end and str(sp_end).strip() not in ["", "None", "nan"] else None
                        res_beg = int(res_beg) if res_beg and str(res_beg).strip() not in ["", "None", "nan"] else None
                        res_end = int(res_end) if res_end and str(res_end).strip() not in ["", "None", "nan"] else None
                        
                        # Calculate length
                        length = None
                        if res_beg is not None and res_end is not None:
                            length = res_end - res_beg + 1
                            
                        # Calculate coverage
                        coverage = None
                        if sp_beg is not None and sp_end is not None and uniprot_sequence_length:
                            coverage = (sp_end - sp_beg + 1) / uniprot_sequence_length
                        
                        # Update structure
                        if coverage is not None or length is not None:
                            structure.coverage = round(coverage, 3) if coverage is not None else None  # 4 decimal
                            structure.length = int(length) if length is not None else None  # Integer
                            enriched_count += 1
                            
                    except Exception as e:
                        logger.debug(f"Could not calculate coverage/length for {pdb_id}:{chain}: {e}")
                        continue
            
            logger.info(f"Enriched {enriched_count} PDB structures with coverage/length information")
            
        except Exception as e:
            logger.warning(f"Could not enrich structures with coverage/length: {e}")

        return dataset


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
            try:
                response = requests.head(url, timeout=30)
                expected_size = int(response.headers.get('Content-Length', 0))
                actual_size = file_path.stat().st_size
                if actual_size < expected_size:
                    logger.info("File is incomplete, deleting and downloading again")
                    file_path.unlink()
                    return self.download(go_version)  # Recursive call to retry
                logger.info(f"GO file already exists: {file_path}")
                return file_path
            except requests.RequestException as e:
                logger.warning(
                    "Could not verify GO file against %s (%s); using cached file %s",
                    url,
                    e,
                    file_path,
                )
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

    def download(self, version: str, evidence_codes: Optional[list[str]] = None) -> Path:
        """
        Download the GOA UniProt file for a specific version.

        Args:
            version: Optional version date (e.g., '2024-01-01').
        Returns:
            Path to the downloaded GAF file
        """
        if evidence_codes is not None:
            logger.warning(
                "GOADownloader.download evidence_codes is deprecated and ignored. "
                "Use create-dataset for filtered GOA datasets."
            )

        raw_path: Path = self._download_raw(version)
        logger.info(f"Raw GOA file ready: {raw_path}")
        return raw_path

        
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
            "2025-03-08": 225,
            "2025-05-03": 226,
            "2025-09-04": 227,
            "2025-11-10": 228,
            "2025-12-04": 229,
            "2026-03-04": 230,
            "2026-04-10": 231,
            "2026-04-30": 232,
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
            block_size = 1024 * 256
            
            with open(output_path, 'wb') as f, tqdm(
                total=total_size, unit='B', unit_scale=True, desc="Downloading GOA", ncols=80
            ) as bar:
                for chunk in response.iter_content(chunk_size=block_size):
                    f.write(chunk)
                    bar.update(len(chunk))
            
            logger.info(f"Downloaded GOA to {output_path}")
            return output_path

        except Exception as e:
            logger.error(f"Failed to download GOA: {e}")
            raise Exception(f"Failed to download GOA: {e}")

    def _filter_by_evidence_codes_bash_streaming(self, input_path: Path, evidence_codes: List[str], version: str) -> Path:
        """
        Use bash streaming pipeline for maximum performance. The output keeps the UniProtKB lines
        with one of the evidence codes; parse it with ``parse_goa(path=...)``.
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
        partial_path = output_path.with_name(output_path.name + ".part")
        # grep exits 1 when nothing matches; gunzip must succeed (a truncated archive is an error).
        inner_command = (
            f'''gunzip -c "{input_path}" | grep "^UniProtKB" | grep -E $'\\t({evidence_pattern})\\t' > "{partial_path}"; '''
            f'''s=("${{PIPESTATUS[@]}}"); [ "${{s[0]}}" -eq 0 ] && [ "${{s[1]}}" -le 1 ] && [ "${{s[2]}}" -le 1 ] '''
            f'''&& mv "{partial_path}" "{output_path}"'''
        )
        bash_command = f"bash -c {shlex.quote(inner_command)}"
        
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
            for path in (partial_path, output_path):
                if path.exists():
                    path.unlink()
                
            raise RuntimeError(f"GOA filtering failed: {e.stderr}")    
        
    def parse_goa(self, goa_version: str, evidence_codes: Optional[List[str]] = None,
                  path: Optional[Path] = None) -> ProteinDataset:
        """
        Parse GOA GAF file into a ProteinDataset.

        Args:
            goa_version: Version of GOA data to use
            evidence_codes: Deprecated and ignored. Filter in create-dataset instead.
            path: GAF file to parse (e.g. a pre-filtered one); defaults to the raw release file.
        Returns:
            ProteinDataset containing GOA annotations    
        """
        if evidence_codes is not None:
            logger.warning(
                "GOADownloader.parse_goa evidence_codes is deprecated and ignored. "
                "Use create-dataset for filtered GOA datasets."
            )

        goa_csv_path = Path(path) if path is not None else self.output_dir / f"goa_uniprot_all-{goa_version}.gaf.gz"
        if path is None and not goa_csv_path.exists() and evidence_codes:
            legacy_filtered_path = self.output_dir / (
                f"goa_uniprot_all-{goa_version}_filtered_by_{'_'.join(evidence_codes)}.gaf"
            )
            if legacy_filtered_path.exists():
                logger.warning(
                    "Using legacy filtered GOA file %s because the raw GOA file is missing.",
                    legacy_filtered_path,
                )
                goa_csv_path = legacy_filtered_path
        
        if not goa_csv_path.exists():
            logger.error(f"GOA file not found: {goa_csv_path}")
            raise FileNotFoundError(f"GOA file not found: {goa_csv_path}")
        
        dataset = ProteinDataset()
        goa_annotations = defaultdict(list)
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

                        goa_annotations[db_object_id].append(
                            GOAnnotation(term_id=go_id, aspect=aspect, evidence_code=evidence_code)
                        )
                        # Store taxon ID for this protein
                        if taxon_id and db_object_id not in protein_taxons:
                            protein_taxons[db_object_id] = taxon_id 
            
        except Exception as e:
            logger.error(f"Failed to parse GOA file: {e}")
            raise RuntimeError(f"Failed to parse GOA file: {e}")

        for uniprot_id, annotations in goa_annotations.items():
            # Get taxon ID if available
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
            evidence_codes: Deprecated and ignored.
            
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
            evidence_codes: Deprecated and ignored.
            
        Returns:
            ProteinDataset containing proteins from CAFA5 FASTA with GOA annotations
        """
        logger.info(f"Parsing CAFA5 FASTA: {cafa5_fasta_path}")
        
        # Read CAFA5 FASTA file to get protein IDs and sequences
        from profuse.data.io.cafa import load_cafa5_fasta
        cafa5_dataset = load_cafa5_fasta(cafa5_fasta_path)
        cafa5_proteins = {record.uid: record.sequence for record in cafa5_dataset.records.values()}

        logger.info(f"Found {len([seq for seq in cafa5_proteins.values() if seq is None or len(seq) == 0])} records with missing sequences in CAFA5 FASTA")
        logger.info(f"Found {len(cafa5_proteins)} proteins in CAFA5 FASTA file")

        dataset = ProteinDataset()
        # Create ProteinRecord for proteins that have GO annotations
        for uniprot_id, record in goa_dataset.records.items():
            if uniprot_id in cafa5_proteins:
                # Get sequence from CAFA5 dataset
                sequence = cafa5_proteins[uniprot_id]
                record.sequence = sequence
                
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

    STREAM_URL = "https://rest.uniprot.org/uniprotkb/stream"
    DEFAULT_BATCH_SIZE = 100
    MAX_BATCH_WORKERS = 3

    @staticmethod
    def _chunk_protein_ids(protein_ids: List[str], batch_size: int) -> List[List[str]]:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        return [protein_ids[i:i + batch_size] for i in range(0, len(protein_ids), batch_size)]

    @staticmethod
    def _extract_accession_from_fasta_header(header: str) -> Optional[str]:
        if not header.startswith(">"):
            return None

        token = header[1:].strip().split()[0]
        if "|" in token:
            parts = token.split("|")
            if len(parts) >= 2 and parts[1]:
                return parts[1]
        return token or None

    def _parse_fasta_response(self, content: str) -> Dict[str, str]:
        sequences: Dict[str, str] = {}
        current_accession: Optional[str] = None
        current_sequence: List[str] = []

        for raw_line in content.splitlines():
            line = raw_line.strip()
            if not line:
                continue

            if line.startswith(">"):
                if current_accession and current_sequence:
                    sequences[current_accession] = "".join(current_sequence)
                current_accession = self._extract_accession_from_fasta_header(line)
                current_sequence = []
                continue

            if current_accession is not None:
                current_sequence.append("".join(line.split()))

        if current_accession and current_sequence:
            sequences[current_accession] = "".join(current_sequence)

        return sequences

    def get_sequences_batch(self, protein_ids: List[str], timeout: int = 60) -> Dict[str, Optional[str]]:
        """
        Retrieve multiple protein sequences from UniProt in a single stream request.

        Args:
            protein_ids: UniProt protein identifiers to fetch in one batch.
            timeout: Request timeout in seconds.

        Returns:
            Mapping from protein_id -> sequence (or None when not returned by UniProt).
        """
        if not protein_ids:
            return {}

        query = " OR ".join(f"accession:{protein_id}" for protein_id in protein_ids)

        try:
            response = requests.get(
                self.STREAM_URL,
                params={"format": "fasta", "query": f"({query})"},
                timeout=timeout,
            )
            response.raise_for_status()
        except Exception as e:
            logger.warning(
                "Failed to download UniProt batch of %d accessions via stream endpoint: %s",
                len(protein_ids),
                e,
            )
            return {protein_id: None for protein_id in protein_ids}

        sequences = self._parse_fasta_response(response.text)
        results = {protein_id: sequences.get(protein_id) for protein_id in protein_ids}

        missing_count = sum(1 for sequence in results.values() if sequence is None)
        if missing_count:
            logger.info(
                "UniProt stream batch returned %d/%d sequences; %d will use per-ID fallback",
                len(protein_ids) - missing_count,
                len(protein_ids),
                missing_count,
            )

        return results

    def _get_sequence_with_retry(self, uniprot_id: str, retries: int = 2) -> Optional[str]:
        for attempt in range(retries + 1):
            sequence = self.get_sequence(uniprot_id)
            if sequence is not None:
                return sequence
            if attempt < retries:
                logger.info(
                    "Retrying UniProt sequence download for %s (%d/%d)",
                    uniprot_id,
                    attempt + 1,
                    retries,
                )
        return None
    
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

    def get_sequences_parallel(
        self,
        protein_ids: List[str],
        max_workers: int = 8,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> Dict[str, Optional[str]]:
        """
        Download multiple protein sequences using batched UniProt stream requests.
        
        Args:
            protein_ids: List of UniProt protein identifiers
            max_workers: Requested number of parallel workers. Batch requests are capped.
            batch_size: Number of accessions to include per UniProt stream request.
            
        Returns:
            Dictionary mapping protein_id -> sequence (or None if failed)
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed

        unique_ids = list(dict.fromkeys(str(protein_id) for protein_id in protein_ids))
        total_count = len(unique_ids)
        if total_count == 0:
            return {}

        batches = self._chunk_protein_ids(unique_ids, batch_size)
        batch_workers = min(max(1, max_workers), self.MAX_BATCH_WORKERS, len(batches))
        results: Dict[str, Optional[str]] = {}

        logger.info(
            "Downloading sequences for %d proteins using %d stream workers across %d batches (batch_size=%d)",
            total_count,
            batch_workers,
            len(batches),
            batch_size,
        )

        with ThreadPoolExecutor(max_workers=batch_workers) as executor:
            future_to_batch = {
                executor.submit(self.get_sequences_batch, batch): batch
                for batch in batches
            }

            completed_batches = 0
            for future in as_completed(future_to_batch):
                batch_results = future.result()
                results.update(batch_results)
                completed_batches += 1
                logger.info("    - Completed UniProt stream batch %d/%d", completed_batches, len(batches))

        missing_ids = [protein_id for protein_id in unique_ids if results.get(protein_id) is None]
        if missing_ids:
            fallback_workers = min(max(1, max_workers), self.MAX_BATCH_WORKERS, len(missing_ids))
            logger.info(
                "Falling back to per-ID UniProt requests for %d proteins using %d workers",
                len(missing_ids),
                fallback_workers,
            )

            with ThreadPoolExecutor(max_workers=fallback_workers) as executor:
                future_to_protein = {
                    executor.submit(self._get_sequence_with_retry, protein_id): protein_id
                    for protein_id in missing_ids
                }
                for future in as_completed(future_to_protein):
                    protein_id = future_to_protein[future]
                    results[protein_id] = future.result()

        successful_downloads = sum(1 for sequence in results.values() if sequence is not None)
        logger.info("Successfully downloaded %d/%d sequences", successful_downloads, total_count)

        return results
    
    def get_sequences_with_records(self, 
                                 protein_ids: Union[List[str], set[str]], 
                                 goa_dataset: ProteinDataset,
                                 max_workers: int = 8,
                                 batch_size: int = DEFAULT_BATCH_SIZE) -> List[ProteinRecord]:
        """
        Download sequences and return updated ProteinRecord objects.
        
        Args:
            protein_ids: List of UniProt protein identifiers
            goa_dataset: Dataset containing the protein records to update
            max_workers: Number of parallel workers for downloads
            batch_size: Number of accessions per UniProt stream request
            
        Returns:
            List of ProteinRecord objects with sequences added
        """
        protein_ids_list = list(protein_ids)
        sequences = self.get_sequences_parallel(protein_ids_list, max_workers, batch_size=batch_size)
        
        updated_records = []
        for protein_id in protein_ids_list:
            sequence = sequences.get(protein_id)
            if sequence is not None and protein_id in goa_dataset.records:
                # Update the record with the sequence
                record = goa_dataset.records[protein_id]
                record.sequence = sequence
                updated_records.append(record)
        
        return updated_records

@dataclass(frozen=True)
class SiftsFiles:
    pdb_chain_go_csv: Path
    pdb_chain_uniprot_csv: Optional[Path] = None  # optional

class SIFTSDownloader(BaseDownloader):
    
    GO_CSV_URL = "https://ftp.ebi.ac.uk/pub/databases/msd/sifts/csv/pdb_chain_go.csv"
    CHAIN_UNIPROT_CSV_URL = "https://ftp.ebi.ac.uk/pub/databases/msd/sifts/csv/pdb_chain_uniprot.csv"

    def __init__(self, output_dir: Path):
        super().__init__(output_dir)
        self.output_dir = Path(output_dir)
        
        # caches
        self._files: Optional[SiftsFiles] = None
        self._pdb_to_go_cache: Optional[Dict[str, List[Tuple[str, str]]]] = None
        self._uniprot_to_pdbchains_cache: Optional[Dict[str, List[Tuple[str, str]]]] = None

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
        
    def _parse_remote_file_header(self, url: str) -> str:
        """Parse headers of a remote file to get metadata like Last-Modified."""
        from datetime import datetime
        try:
    
            resp = requests.get(url, stream=True)
            resp.raise_for_status()

            header_line = None
            for line in resp.iter_lines(decode_unicode=True):
                if not line:
                    continue
                if line.startswith("#"):
                    header_line = line
                    break

            if header_line is None:
                raise RuntimeError("‘#’ header line not found in remote file")

            # clean and parse date
            clean = header_line.lstrip("# ").split("|")[0].strip()
            dt = datetime.strptime(clean, "%Y/%m/%d - %H:%M")   
            return dt
        except Exception as e:
            logger.error(f"Failed to parse remote file header from {url}: {e}")
            return None
    
    def _parse_local_file_header(self, file_path: Path) -> str:
        """Parse headers of a local file to get metadata like Last-Modified."""
        from datetime import datetime
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.startswith("#"):
                        clean = line.lstrip("# ").split("|")[0].strip()
                        dt = datetime.strptime(clean, "%Y/%m/%d - %H:%M")   
                        return dt
            raise RuntimeError("‘#’ header line not found in local file")
        except Exception as e:
            logger.error(f"Failed to parse local file header from {file_path}: {e}")
            return None

    def _is_file_outdated(self, file_path: Path, url: str) -> bool:
        """Check if the local file is outdated compared to the server version."""
        try:
            server_last_modified = self._parse_remote_file_header(url)
            if server_last_modified is None:
                return False  # Cannot determine, assume not outdated
            
            local_time = self._parse_local_file_header(file_path)
            
            return local_time != server_last_modified
        except (requests.RequestException, ValueError) as e:
            logger.warning(f"Could not verify file modification time: {e}. Assuming file is not outdated.")
            return False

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

    def ensure_downloaded(self, force_reload: bool = False) -> SiftsFiles:
        """
        Download SIFTS files if not already cached.
        
        Args:
            force_reload: If True, re-download even if files exist
            
        Returns:
            SiftsFiles object with paths to downloaded files
        """
        if self._files is not None and not force_reload:
            return self._files
        
        # Download pdb_chain_go.csv
        go_csv_path = self.output_dir / "pdb_chain_go.csv"
        if not go_csv_path.exists() or force_reload:
            logger.info(f"Downloading SIFTS GO CSV from {self.GO_CSV_URL}")
            self._download_file(self.GO_CSV_URL, go_csv_path, "Downloading SIFTS GO CSV")
            logger.info(f"Downloaded SIFTS GO CSV to {go_csv_path}")
        elif not self._is_file_complete(go_csv_path, self.GO_CSV_URL) or self._is_file_outdated(go_csv_path, self.GO_CSV_URL):
            logger.info("SIFTS GO CSV file is incomplete or outdated, re-downloading...")
            go_csv_path.unlink()
            self._download_file(self.GO_CSV_URL, go_csv_path, "Downloading SIFTS GO CSV")
            logger.info(f"Downloaded SIFTS GO CSV to {go_csv_path}")
        else:
            logger.info(f"SIFTS GO CSV already exists and is up-to-date: {go_csv_path}")

        # Download pdb_chain_uniprot.csv.gz (optional)
        
        uniprot_csv_path = self.output_dir / "pdb_chain_uniprot.csv"
        if not uniprot_csv_path.exists() or force_reload:
            logger.info(f"Downloading SIFTS UniProt CSV from {self.CHAIN_UNIPROT_CSV_URL}")
            try:
                self._download_file(
                    self.CHAIN_UNIPROT_CSV_URL, 
                    uniprot_csv_path, 
                    "Downloading SIFTS UniProt CSV"
                )
                logger.info(f"Downloaded SIFTS UniProt CSV to {uniprot_csv_path}")
                
                
            except Exception as e:
                logger.warning(f"Could not download SIFTS UniProt CSV: {e}")
        else:
            # Check if file is complete
            if not self._is_file_complete(uniprot_csv_path, self.CHAIN_UNIPROT_CSV_URL) or self._is_file_outdated(uniprot_csv_path, self.CHAIN_UNIPROT_CSV_URL):
                logger.info("SIFTS UniProt CSV is incomplete or outdated, re-downloading...")
                uniprot_csv_path.unlink()
                try:
                    self._download_file(
                        self.CHAIN_UNIPROT_CSV_URL, 
                        uniprot_csv_path, 
                        "Downloading SIFTS UniProt CSV"
                    )
                    logger.info(f"Downloaded SIFTS UniProt CSV to {uniprot_csv_path}")
                except Exception as e:
                    logger.warning(f"Could not download SIFTS UniProt CSV: {e}")
            else:
                # Check if decompressed version exists
                uniprot_csv_path = self.output_dir / "pdb_chain_uniprot.csv"
                logger.info(f"SIFTS UniProt CSV already exists and is up-to-date: {uniprot_csv_path}")
        
        self._files = SiftsFiles(
            pdb_chain_go_csv=go_csv_path,
            pdb_chain_uniprot_csv=uniprot_csv_path
        )
        return self._files

    def combined_pdb_chain_go_table(
        self,
        *,
        ensure_sp_primary: bool = True,
        force_reload: bool = False
    ) -> pd.DataFrame:
        """
        Return a DataFrame with columns exactly:
        PDB, CHAIN, SP_PRIMARY, EVIDENCE, GO_ID

        - Reads pdb_chain_go.csv (tolerant header matching)
        - If ensure_sp_primary=True, fills missing SP_PRIMARY by merging pdb_chain_uniprot.csv on (PDB, CHAIN)
        """
        files = self.ensure_downloaded()
        go_df = self._read_go_csv_tolerant(files.pdb_chain_go_csv)

        # Normalize key columns to expected names
        cols = {c.upper().replace(" ", "_"): c for c in go_df.columns}
        def pick(*names):
            for n in names:
                key = n.upper().replace(" ", "_")
                if key in cols:
                    return cols[key]
            return None

        pdb_col  = pick("PDB")
        ch_col   = pick("CHAIN")
        go_col   = pick("GO_ID", "GO")
        ev_col   = pick("EVIDENCE", "EVID")
        sp_col   = pick("SP_PRIMARY", "UNIPROT", "ACC", "UNIPROT_ACC")

        if not (pdb_col and ch_col and go_col and ev_col):
            raise ValueError(f"pdb_chain_go.csv missing required columns. Got: {list(go_df.columns)}")

        # Prepare working table
        out = pd.DataFrame({
            "PDB": go_df[pdb_col].astype(str).str.strip().str.lower(),
            "CHAIN": go_df[ch_col].astype(str).str.strip(),
            "GO_ID": go_df[go_col].astype(str).str.strip(),
            "EVIDENCE": go_df[ev_col].astype(str).str.strip()
        })

        # SP_PRIMARY (prefer from GO CSV; if missing, fill from chain_uniprot)
        if sp_col and sp_col in go_df.columns:
            out["SP_PRIMARY"] = go_df[sp_col].astype(str).str.strip()
        else:
            out["SP_PRIMARY"] = ""

        # Fill missing SP_PRIMARY using chain_uniprot if requested
        if ensure_sp_primary and (out["SP_PRIMARY"] == "").any():
            if files.pdb_chain_uniprot_csv:
                cu = pd.read_csv(files.pdb_chain_uniprot_csv, dtype=str, low_memory=False, comment="#")
                cu_cols = {c.upper().strip(): c for c in cu.columns}
                cu_pdb  = cu_cols.get("PDB") or cu_cols.get("PDB_ID")
                cu_ch   = cu_cols.get("CHAIN")
                cu_sp   = cu_cols.get("SP_PRIMARY") or cu_cols.get("UNIPROT") or cu_cols.get("UNIPROT_ACC") or cu_cols.get("ACC")
                if cu_pdb and cu_ch and cu_sp:
                    cu = cu[[cu_pdb, cu_ch, cu_sp]].rename(columns={cu_pdb:"PDB", cu_ch:"CHAIN", cu_sp:"SP_PRIMARY"})
                    cu["PDB"]   = cu["PDB"].astype(str).str.strip().str.lower()
                    cu["CHAIN"] = cu["CHAIN"].astype(str).str.strip()
                    cu["SP_PRIMARY"] = cu["SP_PRIMARY"].astype(str).str.strip()
                    # merge (left) to fill blanks only
                    mask = out["SP_PRIMARY"] == ""
                    if mask.any():
                        out.loc[mask, "SP_PRIMARY"] = out[mask].merge(
                            cu.drop_duplicates(subset=["PDB","CHAIN"]),
                            how="left", on=["PDB","CHAIN"]
                        )["SP_PRIMARY"].fillna("").values

        # Reorder columns
        out = out[["PDB", "CHAIN", "SP_PRIMARY", "EVIDENCE", "GO_ID"]]
        return out

    def _read_go_csv_tolerant(self, path: Path) -> pd.DataFrame:
        """
        Robust manual CSV parser that handles WITH_STRING column with arbitrary commas.
        
        Expected format (last 3 columns are fixed):
        PDB, CHAIN, SP_PRIMARY, WITH_STRING (can have commas!), EVIDENCE, GO_ID
        
        Strategy: Read from end of line backwards to extract GO_ID, EVIDENCE, 
        then everything else before is WITH_STRING.
        """
        try:
            logger.info(f"Reading SIFTS GO CSV with manual parser from {path}")
            
            records = []
            skipped = 0
            total = 0
            
            with open(path, 'r') as f:
                # Skip header line
                header = f.readline()
                
                for line_num, line in enumerate(f, start=2):
                    if line.startswith('#') or not line.strip():
                        continue
                    
                    total += 1
                    parts = line.strip().split(',')
                    
                    # Minimum valid line: PDB, CHAIN, SP_PRIMARY, WITH_STRING, EVIDENCE, GO_ID
                    # = at least 6 columns (but WITH_STRING may contain commas)
                    if len(parts) < 6:
                        skipped += 1
                        if total % 10000 == 0:
                            logger.debug(f"Line {line_num}: Too few columns ({len(parts)}), skipped")
                        continue
                    
                    # Extract fixed columns from start
                    pdb = parts[0].strip()
                    chain = parts[1].strip()
                    sp_primary = parts[2].strip()
                    
                    # Extract fixed columns from end (GO_ID and EVIDENCE are last 2)
                    go_id = parts[-1].strip()
                    evidence = parts[-2].strip()
                    
                    # Validate GO_ID format
                    if not go_id.startswith('GO:') or not go_id[3:].replace(':', '').isdigit():
                        skipped += 1
                        if total % 10000 == 0:
                            logger.debug(f"Line {line_num}: Invalid GO_ID '{go_id}', skipped")
                        continue
                    
                    # Validate required fields
                    if not pdb or not chain or not evidence:
                        logger.warning(f"Line {line_num}: Missing required fields, skipped")
                        skipped += 1
                        continue
                    
                    # Everything between SP_PRIMARY and EVIDENCE is WITH_STRING (ignored)
                    # parts[3:-2] = WITH_STRING columns (we don't use them)
                    
                    records.append({
                        'PDB': pdb.lower(),
                        'CHAIN': chain,
                        'SP_PRIMARY': sp_primary,
                        'EVIDENCE': evidence,
                        'GO_ID': go_id
                    })
                                
            # Convert to DataFrame
            df = pd.DataFrame(records)
            
            logger.info(f"Manual parsing complete:")
            logger.info(f"  Total lines: {total:,}")
            logger.info(f"  Valid records: {len(df):,}")
            skipped_pct = (skipped / total * 100) if total else 0.0
            logger.info(f"  Skipped: {skipped:,} ({skipped_pct:.2f}%)")
            
            if df.empty:
                raise ValueError(f"No valid data in {path}")
            
            return df
            
        except Exception as e:
            logger.error(f"Manual parsing failed: {e}")
            raise

    def build_pdb_chain_go_dataset(
        self,
        *,
        evidence_codes: Optional[List[str]] = None,
        require_sp_primary: bool = False
    ) -> "ProteinDataset":
        """
        Build a ProteinDataset of PDB+CHAIN records using the normalized table.
        Ultra-optimized with pure vectorization (no multiprocessing).
        
        Args:
            evidence_codes: Deprecated and ignored. Filter after dataset creation instead.
            require_sp_primary: If True, only keep records with SP_PRIMARY
        """
        import time
        start = time.time()
        
        df = self.combined_pdb_chain_go_table(ensure_sp_primary=True)
        logger.info(f"combined_pdb_chain_go_table: {time.time() - start:.2f}s")
        
        filter_start = time.time()
        if evidence_codes is not None:
            logger.warning(
                "SIFTSDownloader.build_pdb_chain_go_dataset evidence_codes is deprecated and ignored. "
                "Filter after dataset creation instead."
            )
        if require_sp_primary:
            df = df[df["SP_PRIMARY"].astype(str).str.len() > 0]
        logger.info(f"filtering: {time.time() - filter_start:.2f}s")

        # Pure vectorization with minimal Python loops**
        build_start = time.time()
        
        # Create composite keys
        df["uid"] = (df["PDB"] + "_" + df["CHAIN"]).str.lower()
        df["pdb_chain_key"] = "pdb:" + df["PDB"] + ":" + df["CHAIN"]
        
        # Group and aggregate
        grouped = df.groupby("uid", sort=False).agg({
            "PDB": "first",
            "CHAIN": "first",
            "pdb_chain_key": "first",
            "GO_ID": list,
            "EVIDENCE": list,
            "SP_PRIMARY": lambda x: ";".join(sorted(set(str(s).strip() for s in x if str(s).strip())))
        }).reset_index()
        
        logger.info(f"groupby aggregation: {time.time() - build_start:.2f}s")
        
        # Batch processing with numpy arrays
        record_start = time.time()
        logger.info(f"Processing {len(grouped)} records with optimized vectorization...")
        
        # Pre-allocate lists for batch operations
        valid_records = []
        
        # Convert to numpy arrays for faster iteration
        uids = grouped["uid"].values
        pdbs = grouped["PDB"].values
        chains = grouped["CHAIN"].values
        keys = grouped["pdb_chain_key"].values
        go_ids = grouped["GO_ID"].values
        evidences = grouped["EVIDENCE"].values
        sp_primaries = grouped["SP_PRIMARY"].values
        
        # Single loop with minimal operations
        for i in tqdm(range(len(grouped)), desc="Building records", ncols=80):
            # Aggregate GO terms with evidence codes
            go_evid: Dict[str, set] = defaultdict(set)
            for go_id, evidence in zip(go_ids[i], evidences[i]):
                gid = str(go_id).strip()
                if gid:
                    ev = str(evidence).strip()
                    if ev:
                        go_evid[gid].add(ev)
                    else:
                        _ = go_evid[gid]
            
            if not go_evid:
                continue
            
            # Create GO annotations
            go_list = [
                GOAnnotation(term_id=g, aspect=None, evidence_code=sorted(list(evs)))
                for g, evs in go_evid.items()
            ]
            
            # Create record
            rec = ProteinRecord(
                uid=uids[i],
                sequence=None,
                labels=None,
                go_annotations=go_list,
                structures={
                    keys[i]: StructureInfo(
                        source="pdb",
                        structure_id=pdbs[i],
                        chain=chains[i]
                    )
                },
                preferred_structure_id=None,
                taxon_id=None,
                taxon_name=None,
                metadata={
                    "source": "sifts",
                    "sp_primary": sp_primaries[i],
                }
            )
            valid_records.append(rec)
        
        # Build dataset from valid records
        ds = ProteinDataset()
        for rec in valid_records:
            ds.add_record(rec)
        
        logger.info(f"record creation: {time.time() - record_start:.2f}s")
        logger.info(f"building dataset: {time.time() - build_start:.2f}s")
        logger.info(f"SIFTS PDB+CHAIN dataset built with {len(valid_records)} valid records")
        return ds


    def download(
        self,
        *,
        evidence_codes: Optional[List[str]] = None,
        require_sp_primary: bool = False,
        output_filename: str = "sifts_pdb_chain_go"
    ) -> Tuple[Path, "ProteinDataset"]:
        """
        High-level entry: ensure files, build dataset, save {csv,json}. Returns (base_path, dataset).
        """
        if evidence_codes is not None:
            logger.warning(
                "SIFTSDownloader.download evidence_codes is deprecated and ignored. "
                "Use create-dataset for filtered datasets."
            )
        self.ensure_downloaded()
        dataset = self.build_pdb_chain_go_dataset(
            evidence_codes=None,
            require_sp_primary=require_sp_primary
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)
        out_base = self.output_dir / output_filename
        dataset.save(out_base.with_suffix(".csv"), fmt="csv")
        dataset.save(out_base.with_suffix(".json"), fmt="json")
        logger.info(f"Saved PDB+CHAIN dataset to {out_base.with_suffix('.csv')} and .json")
        return out_base, dataset
    
    def sifts_mappings(self) -> Dict[str, List[Tuple[str, str]]]:
        """
        Mapping keyed by 'pdb:{pdb_id}:{chain}' → List[(GO_ID, EVIDENCE)].
        """
        import time
        import numpy as np
        
        if self._pdb_to_go_cache is not None:
            return self._pdb_to_go_cache
        
        start = time.time()
        go_df = self.combined_pdb_chain_go_table()
        
        # Filter valid rows
        valid_mask = (
            (go_df["PDB"] != "") & 
            (go_df["CHAIN"] != "") & 
            (go_df["GO_ID"] != "") & 
            (go_df["EVIDENCE"] != "")
        )
        go_df = go_df[valid_mask]
        
        # Use NumPy arrays**
        keys = ("pdb:" + go_df["PDB"] + ":" + go_df["CHAIN"]).values
        go_ids = go_df["GO_ID"].values
        evidences = go_df["EVIDENCE"].values
        
        # Build dict with defaultdict
        m: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        for i in range(len(keys)):
            m[keys[i]].append((go_ids[i], evidences[i]))
        
        self._pdb_to_go_cache = dict(m)
        logger.info(f"sifts_mappings_ultra_fast: {time.time() - start:.2f}s, {len(m)} keys")
        return self._pdb_to_go_cache
