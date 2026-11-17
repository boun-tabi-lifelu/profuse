"""
Hydra-based dataset creation module for profuse.

This module provides a unified interface for creating datasets using Hydra configuration.
It supports various dataset types including CAFA5, BLAST-KNN, and custom datasets.

Usage:
    # Create CAFA5 dataset
    python -m profuse.create_dataset dataset_creation=cafa5
    
    # Create BLAST-KNN dataset
    python -m profuse.create_dataset dataset_creation=blast_knn
    
    # Override specific parameters
    python -m profuse.create_dataset dataset_creation=cafa5 \
        processing.max_workers=16 \
        datasets[0].goa_version=2023-01-01
    
    # Multi-run for parameter sweeps
    python -m profuse.create_dataset dataset_creation=cafa5 \
        --multirun \
        filtering.evidence_codes="[EXP,IDA],[EXP,IDA,IPI]"
"""

import logging
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import hydra
from omegaconf import DictConfig, OmegaConf

from profuse.data.dataset import GOAnnotation, ProteinDataset
from profuse.data import downloaders as data_downloaders
from profuse.data.benchmarks import downloader as benchmark_downloader_module



logger = logging.getLogger(__name__)


@dataclass
class DatasetCreationRequest:
    """Serializable request for the shared dataset-creation workflow."""

    name: str
    output_dir: Path
    uniprot_version: Optional[str] = None
    go_version: Optional[str] = None
    goa_version: Optional[str] = None
    benchmark: Optional[str] = None
    propagate_go: bool = True
    sifts: bool = False
    seq_sources: List[str] = field(default_factory=list)
    support_threshold: Optional[int] = None
    test_targets: str = "annotated"
    evidence_codes: List[str] = field(default_factory=list)
    protein_ids_file: Optional[Path] = None
    structure_source: Optional[str] = None
    structure_strategy: Optional[str] = None
    extract_pdb_chains: bool = False
    structure_format: str = "pdb"
    max_workers: int = 8
    afdb_version: int = 4
    download_structures: bool = False
    go_strategy: str = "remove"
    output_format: str = "json"
    filter_cafa5: bool = False
    filter_terms_to_ontology: bool = True
    save_metadata: bool = True
    save_statistics: bool = True


@dataclass
class DatasetCreationResult:
    dataset: Optional[ProteinDataset]
    output_path: Path
    dataset_path: Optional[Path] = None
    metadata_path: Optional[Path] = None
    stats_path: Optional[Path] = None
    sequence_only: bool = True
    existing_dataset_path: Optional[Path] = None


def _load_existing_dataset(dataset_path: Path, fmt: str) -> ProteinDataset:
    return ProteinDataset.load_from_path(dataset_path, format=fmt)


def _count_annotations(dataset: ProteinDataset) -> int:
    return sum(len(record.go_annotations) for record in dataset.records.values())


def _apply_dataset_evidence_filter(
    dataset: ProteinDataset,
    *,
    evidence_codes: List[str],
    source_name: str,
) -> ProteinDataset:
    if not evidence_codes:
        return dataset

    before_records = len(dataset.records)
    before_annotations = _count_annotations(dataset)
    dataset.filter_by_evidence(evidence_codes, inplace=True)
    logger.info(
        "Applied %s evidence filter %s: kept %d/%d proteins and %d/%d annotations",
        source_name,
        evidence_codes,
        len(dataset.records),
        before_records,
        _count_annotations(dataset),
        before_annotations,
    )
    return dataset


def _read_ids_file(path: Path) -> list[str]:
    ids: list[str] = []
    if path.suffix.lower() == ".csv":
        import pandas as pd

        df = pd.read_csv(path)
        col = "uid" if "uid" in df.columns else None
        if not col:
            raise ValueError(f"{path} is CSV but has no 'uid' column.")
        ids = [str(x).strip() for x in df[col].dropna().tolist()]
    else:
        with path.open() as f:
            for line in f:
                value = line.strip()
                if not value or value.startswith("#"):
                    continue
                ids.append(value)
    return ids


def _apply_uniprot_dataset_filters(
    dataset: ProteinDataset,
    *,
    evidence_codes: List[str],
    protein_ids: Optional[List[str]] = None,
) -> ProteinDataset:
    dataset = _apply_dataset_evidence_filter(
        dataset,
        evidence_codes=evidence_codes,
        source_name="UniProt",
    )

    if protein_ids:
        unique_ids = sorted(set(protein_ids))
        before_records = len(dataset.records)
        dataset.filter_by_protein_ids(unique_ids, inplace=True)
        logger.info(
            "Applied UniProt protein ID filter: kept %d/%d proteins from %d requested IDs",
            len(dataset.records),
            before_records,
            len(unique_ids),
        )

    return dataset


def _apply_best_pdb_structure_strategy(dataset: ProteinDataset) -> ProteinDataset:
    before_records = len(dataset.records)
    dataset.filter_by_structure_source("pdb", inplace=True)
    if not dataset.records:
        logger.info("best_pdb strategy removed all records because no PDB structures were available")
        return dataset

    dataset.filter_best_structures(inplace=True)
    logger.info(
        "Applied best_pdb strategy: kept %d/%d proteins with a single preferred PDB structure",
        len(dataset.records),
        before_records,
    )
    return dataset


def _apply_dataset_structure_preferences(
    dataset: ProteinDataset,
    *,
    structure_source: Optional[str],
    structure_strategy: Optional[str],
) -> ProteinDataset:
    if structure_strategy == "best_pdb":
        if structure_source == "afdb":
            logger.warning(
                "Ignoring structure_strategy=best_pdb because structure_source=afdb has no PDB candidates."
            )
            dataset.filter_by_structure_source("afdb", inplace=True)
            return dataset
        return _apply_best_pdb_structure_strategy(dataset)

    if structure_source in {"pdb", "afdb"}:
        before_records = len(dataset.records)
        dataset.filter_by_structure_source(structure_source, inplace=True)
        logger.info(
            "Applied structure source filter %s: kept %d/%d proteins",
            structure_source,
            len(dataset.records),
            before_records,
        )
    return dataset


def _apply_pdb_go_mapping(
    dataset: ProteinDataset,
    *,
    pdb_go_mapping: Optional[Dict[str, List[Tuple[str, str]]]],
    evidence_codes: Optional[List[str]] = None,
) -> ProteinDataset:
    if not pdb_go_mapping:
        return dataset

    def _normalize_codes(raw_codes) -> set[str]:
        if raw_codes is None:
            return set()
        if isinstance(raw_codes, str):
            values = [raw_codes]
        else:
            values = list(raw_codes)
        return {
            str(code).strip().upper()
            for code in values
            if str(code).strip()
        }

    allowed_evidence_codes = {
        str(code).strip().upper()
        for code in (evidence_codes or [])
        if str(code).strip()
    }

    added_annotations = 0
    for record in dataset.records.values():
        existing_go: Dict[str, set[str]] = {}
        for ann in record.go_annotations:
            existing_go.setdefault(ann.term_id, set()).update(_normalize_codes(ann.evidence_code))

        new_go: Dict[str, set[str]] = {}
        for structure_key, structure in record.structures.items():
            if structure.source != "pdb":
                continue
            for go_id, evidence_code in pdb_go_mapping.get(structure_key, []):
                normalized_code = str(evidence_code).strip().upper()
                if allowed_evidence_codes and normalized_code not in allowed_evidence_codes:
                    continue
                if normalized_code in existing_go.get(go_id, set()):
                    continue
                new_go.setdefault(go_id, set()).add(normalized_code)
                added_annotations += 1

        for go_id, evidence_codes in new_go.items():
            if go_id in existing_go:
                for ann in record.go_annotations:
                    if ann.term_id == go_id:
                        merged = sorted(_normalize_codes(ann.evidence_code) | evidence_codes)
                        ann.evidence_code = merged
                        break
            else:
                record.go_annotations.append(
                    GOAnnotation(term_id=go_id, aspect=None, evidence_code=sorted(evidence_codes))
                )

    logger.info(
        "Applied PDB-GO mapping to current structures: added %d annotations to %d records",
        added_annotations,
        len(dataset.records),
    )
    return dataset


def _save_dataset_metadata(
    *,
    dataset: ProteinDataset,
    metadata_path: Path,
    request: DatasetCreationRequest,
    sequence_only: bool,
) -> None:
    metadata = {
        "total_proteins": len(dataset.records),
        "total_annotations": sum(len(rec.go_annotations) for rec in dataset.records.values()),
        "total_structures": sum(len(rec.structures) for rec in dataset.records.values()),
        "uniprot_version": request.uniprot_version,
        "go_version": request.go_version,
        "goa_version": request.goa_version,
        "benchmark": [name.strip().lower() for name in request.benchmark.split(",") if name.strip()] if request.benchmark else None,
        "evidence_codes": request.evidence_codes or None,
        "protein_ids_file": str(request.protein_ids_file) if request.protein_ids_file else None,
        "seq_sources": request.seq_sources or None,
        "support_threshold": request.support_threshold,
        "test_targets": request.test_targets,
        "structure_source": request.structure_source,
        "structure_strategy": request.structure_strategy,
        "extract_pdb_chains": request.extract_pdb_chains,
        "download_structures": request.download_structures,
        "structure_format": request.structure_format if request.download_structures else None,
        "afdb_version": request.afdb_version if request.download_structures else None,
        "propagate_go": request.propagate_go,
        "go_strategy": request.go_strategy,
        "filter_terms_to_ontology": request.filter_terms_to_ontology,
        "sifts_used": request.sifts,
        "sequence_only": sequence_only,
        "output_format": request.output_format,
    }
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)


def _save_dataset_statistics(
    *,
    dataset: ProteinDataset,
    stats_path: Path,
    sequence_only: bool,
) -> None:
    with open(stats_path, "w") as f:
        f.write("Dataset Statistics\n")
        f.write("==================\n\n")
        f.write(f"Total proteins: {len(dataset.records)}\n")
        f.write(
            f"Total GO annotations: {sum(len(rec.go_annotations) for rec in dataset.records.values())}\n"
        )
        f.write(
            f"Total structures: {sum(len(rec.structures) for rec in dataset.records.values())}\n"
        )

        if not sequence_only:
            pdb_count = sum(
                1
                for rec in dataset.records.values()
                for struct in rec.structures.values()
                if struct.source == "pdb"
            )
            afdb_count = sum(
                1
                for rec in dataset.records.values()
                for struct in rec.structures.values()
                if struct.source == "afdb"
            )
            f.write(f"PDB structures: {pdb_count}\n")
            f.write(f"AlphaFold structures: {afdb_count}\n")
        else:
            f.write("Sequence-only dataset (no structures)\n")

        aspects = {"MFO": 0, "BPO": 0, "CCO": 0}
        for rec in dataset.records.values():
            for ann in rec.go_annotations:
                if ann.aspect in aspects:
                    aspects[ann.aspect] += 1

        f.write(f"Molecular Function annotations: {aspects['MFO']}\n")
        f.write(f"Biological Process annotations: {aspects['BPO']}\n")
        f.write(f"Cellular Component annotations: {aspects['CCO']}\n")


def create_dataset_from_request(
    request: DatasetCreationRequest,
    *,
    announce: Optional[Callable[[str], None]] = None,
) -> DatasetCreationResult:
    """Shared implementation used by the CLI and Hydra dataset-creation paths."""
    from profuse.data.utils import _check_existing_filtered_dataset

    def _announce(message: str) -> None:
        if announce is not None:
            announce(message)

    root_path = Path(request.output_dir)
    output_path = root_path / "benchmarks" / request.name
    output_path.mkdir(parents=True, exist_ok=True)

    existing_dataset_path = _check_existing_filtered_dataset(
        root_path=root_path,
        use_sifts=request.sifts,
        uniprot_version=request.uniprot_version,
        go_version=request.go_version,
        goa_version=request.goa_version,
        benchmark=request.benchmark,
        evidence_codes=request.evidence_codes,
        seq_sources=request.seq_sources,
        support_threshold=request.support_threshold,
        test_targets=request.test_targets,
        structure_source=request.structure_source,
        structure_strategy=request.structure_strategy,
        extract_pdb_chains=request.extract_pdb_chains,
        download_structures=request.download_structures,
        propagate_go=request.propagate_go,
        go_strategy=request.go_strategy,
        filter_terms_to_ontology=request.filter_terms_to_ontology,
        output_format=request.output_format,
    )
    if existing_dataset_path:
        dataset_path = Path(existing_dataset_path)
        dataset = _load_existing_dataset(dataset_path, request.output_format)
        return DatasetCreationResult(
            dataset=dataset,
            output_path=output_path,
            dataset_path=dataset_path,
            sequence_only=request.structure_source is None and not request.extract_pdb_chains and not request.download_structures,
            existing_dataset_path=dataset_path,
        )

    sequence_only = request.structure_source is None and not request.extract_pdb_chains and not request.download_structures

    dataset = ProteinDataset()
    evidence_codes_list = [code.strip().upper() for code in request.evidence_codes if str(code).strip()]
    seq_sources_list = [src.strip().lower() for src in request.seq_sources if str(src).strip()]
    go_obo_path: Optional[Path] = None
    benchmark_go_obo_path: Optional[Path] = None
    pdb_go_mapping: Optional[Dict[str, List[Tuple[str, str]]]] = None

    # With a GOA version, protein_ids_file filters the GOA annotations (below) instead.
    if request.uniprot_version or (request.protein_ids_file and not request.goa_version):
        logger.info("Downloading and processing UniProt data")
        uniprot_dir = root_path / "raw" / "uniprot" / f"release_{request.uniprot_version}"
        uniprot_downloader = data_downloaders.UniProtDownloader(uniprot_dir)

        ids_from_file: list[str] = []
        if request.protein_ids_file:
            ids_from_file = _read_ids_file(request.protein_ids_file)

        dataset = uniprot_downloader.download(
            version=request.uniprot_version,
            output_filename=f"uniprot_{request.uniprot_version}",
            extract_pdb_chains=request.extract_pdb_chains,
        )[1]

        dataset = _apply_uniprot_dataset_filters(
            dataset,
            evidence_codes=evidence_codes_list,
            protein_ids=ids_from_file,
        )

        logger.info("Downloaded UniProt data to %s", uniprot_downloader.output_dir)
        logger.info("Loaded %d protein records from UniProt", len(dataset.records))

    if request.goa_version:
        logger.info("Downloading GOA data (version %s)", request.goa_version)
        goa_dir = root_path / "raw" / "goa" / f"release_{request.goa_version}"
        goa_downloader = data_downloaders.GOADownloader(goa_dir)
        goa_csv_path = goa_downloader.download(version=request.goa_version)
        logger.info("Downloaded GOA data to %s", goa_csv_path)

        # A full GOA release has hundreds of millions of lines: stream out the lines with the requested
        # evidence codes first, then parse only those (the exact filter below still applies).
        goa_parse_path = None
        if evidence_codes_list:
            goa_parse_path = goa_downloader._filter_by_evidence_codes_bash_streaming(
                goa_csv_path, evidence_codes_list, request.goa_version
            )
        goa_dataset: ProteinDataset = goa_downloader.parse_goa(
            goa_version=request.goa_version,
            path=goa_parse_path,
        )
        goa_dataset = _apply_dataset_evidence_filter(
            goa_dataset,
            evidence_codes=evidence_codes_list,
            source_name="GOA",
        )
        if request.protein_ids_file:
            ids_from_file = set(_read_ids_file(request.protein_ids_file))
            before = len(goa_dataset.records)
            goa_dataset.filter_by_protein_ids(ids_from_file, inplace=True)
            logger.info(
                "Kept %d/%d GOA proteins listed in %s",
                len(goa_dataset.records),
                before,
                request.protein_ids_file,
            )

        if "current-swissprot" in seq_sources_list:
            logger.info("Processing current-swissprot sequence source")
            current_fasta_dir = root_path / "raw" / "uniprot" / "current_fasta"
            fasta_path = current_fasta_dir / "uniprot_sprot.fasta"
            if not fasta_path.exists():
                logger.info("Current SwissProt FASTA not found, downloading")
                fasta_downloader = data_downloaders.UniProtCurrentFastaDownloader(current_fasta_dir)
                fasta_path = fasta_downloader.download_and_extract(keep_compressed=True)
                logger.info("Downloaded current SwissProt FASTA to %s", fasta_path)
            else:
                logger.info("Using existing current SwissProt FASTA: %s", fasta_path)

            dataset = goa_downloader.filter_current_swissprot(
                goa_dataset=goa_dataset,
                fasta_path=fasta_path,
                goa_version=request.goa_version,
            )
            logger.info(
                "Created dataset from current-swissprot with %d proteins and %d GO annotations",
                len(dataset.records),
                sum(len(r.go_annotations) for r in dataset.records.values()),
            )

        if "cafa5" in seq_sources_list:
            logger.info("Processing cafa5 sequence source")
            cafa5_dir = root_path / "benchmarks" / "cafa5"
            if not cafa5_dir.exists() or not any(cafa5_dir.iterdir()):
                logger.info("CAFA5 dataset not found, downloading")
                benchmark_downloader = benchmark_downloader_module.BenchmarkDownloader(cafa5_dir)
                cafa5_path = benchmark_downloader.download("cafa5")
                logger.info("Downloaded CAFA5 dataset to %s", cafa5_path)
            else:
                logger.info("Using existing CAFA5 dataset: %s", cafa5_dir)

            cafa5_fasta_path = cafa5_dir / "Train" / "train_sequences.fasta"
            cafa5_dataset = goa_downloader.filter_cafa5(
                goa_dataset=goa_dataset,
                cafa5_fasta_path=cafa5_fasta_path,
                goa_version=request.goa_version,
            )
            if dataset and len(dataset.records) > 0:
                logger.info(
                    "Merging CAFA5 dataset (%d proteins) with existing dataset (%d proteins)",
                    len(cafa5_dataset.records),
                    len(dataset.records),
                )
                for uid, record in cafa5_dataset.records.items():
                    if uid not in dataset.records:
                        dataset.add_record(record)
                logger.info(
                    "Merged dataset now has %d proteins and %d GO annotations",
                    len(dataset.records),
                    sum(len(r.go_annotations) for r in dataset.records.values()),
                )
            else:
                dataset = cafa5_dataset
                logger.info(
                    "Created dataset from cafa5 with %d proteins and %d GO annotations",
                    len(dataset.records),
                    sum(len(r.go_annotations) for r in dataset.records.values()),
                )

        # A sequence source that is a FASTA file path supplies sequences for the proteins it lists. FASTA
        # sources run after the named ones and only add proteins not covered yet.
        for source in request.seq_sources:
            source_path = Path(str(source).strip()).expanduser()
            if source_path.suffix.lower() not in {".fasta", ".fa", ".faa"}:
                continue
            if not source_path.exists():
                raise FileNotFoundError(f"Sequence source FASTA not found: {source_path}")
            from profuse.data.io.cafa import load_cafa_fasta

            fasta_sequences = {
                uid: record.sequence
                for uid, record in load_cafa_fasta(source_path).records.items()
                if record.sequence
            }
            added = 0
            for uid, record in goa_dataset.records.items():
                if uid in fasta_sequences and uid not in dataset.records:
                    record.sequence = fasta_sequences[uid]
                    dataset.add_record(record)
                    added += 1
            logger.info("Added %d GOA proteins with sequences from %s", added, source_path)

        if len(dataset.records) > 0:
            missing_proteins = None
            if request.filter_cafa5:
                from profuse.data.io.cafa import filter_to_cafa5_proteins

                cafa5_train_path = root_path / "benchmarks" / "cafa5" / "Train" / "train_sequences.fasta"
                cafa5_test_path = root_path / "benchmarks" / "cafa5" / "Test(Targets)" / "testsuperset.fasta"
                if not cafa5_train_path.exists() or not cafa5_test_path.exists():
                    logger.info("CAFA5 data not found, downloading")
                    benchmark_downloader = benchmark_downloader_module.BenchmarkDownloader(root_path / "benchmarks" / "cafa5")
                    cafa5_path = benchmark_downloader.download("cafa5")
                    logger.info("Downloaded CAFA5 dataset to %s", cafa5_path)

                logger.info("Filtering dataset to proteins present in the CAFA5 training set and test superset")
                before = len(dataset.records)
                filtering_set = filter_to_cafa5_proteins(cafa5_train_path, cafa5_test_path)
                logger.info("CAFA5 contains %d unique proteins", len(filtering_set))
                dataset.filter_by_protein_ids(filtering_set, inplace=True)
                after = len(dataset.records)
                logger.info("Filtered dataset: kept %d/%d records (%.1f%%)", after, before, after / before * 100)
                missing_proteins = goa_dataset.records.keys() - dataset.records.keys()
                logger.info("Initially missing proteins from GOA: %d", len(missing_proteins))
                missing_proteins = missing_proteins & filtering_set
                logger.info("Missing proteins after CAFA5 filtering: %d", len(missing_proteins))
            else:
                missing_proteins = goa_dataset.records.keys() - dataset.records.keys()
                logger.info(
                    "GOA dataset has %d proteins, current dataset has %d proteins, missing %d proteins from GOA",
                    len(goa_dataset.records),
                    len(dataset.records),
                    len(missing_proteins),
                )

            if missing_proteins:
                rest_downloader = data_downloaders.UniProtRestAPIDownloader()
                updated_records = rest_downloader.get_sequences_with_records(
                    protein_ids=missing_proteins,
                    goa_dataset=goa_dataset,
                    max_workers=request.max_workers,
                )
                for record in updated_records:
                    dataset.add_record(record)
                logger.info("Successfully added %d missing proteins with sequences from UniProt REST API", len(updated_records))

        if dataset and len(dataset.records) == 0:
            dataset = goa_dataset
            logger.info("No sequence-source specific dataset created, using GOA dataset with %d proteins", len(dataset.records))

    if request.sifts:
        logger.info("Downloading SIFTS mappings")
        from profuse.data.downloaders import SIFTSDownloader

        sifts_dir = root_path / "raw" / "sifts"
        sifts_downloader = SIFTSDownloader(sifts_dir)
        sifts_mappings_path, sifts_dataset = sifts_downloader.download(
            output_filename="sifts_pdb_chain_go",
        )
        pdb_go_mapping = sifts_downloader.sifts_mappings()
        logger.info("Created dataset with SIFTS mappings at %s", sifts_mappings_path)
        logger.info("SIFTS dataset contains %d PDB chain records", len(sifts_dataset.records))

    if request.go_version:
        logger.info("Downloading GO data")
        go_dir = root_path / "raw" / "go"
        go_downloader = data_downloaders.GODownloader(go_dir)
        go_obo_path = go_downloader.download(request.go_version)
        logger.info("Downloaded GO data to %s", go_obo_path)

    if request.benchmark:
        logger.info("Resolving benchmark dataset")
        from profuse.data.benchmarks.registry import benchmark_registry
        from profuse.data.dataset_manager import ProteinDatasetManager

        benchmark_list = [name.strip().lower() for name in request.benchmark.split(",") if name.strip()]
        if len(benchmark_list) != 1:
            raise ValueError("Only a single benchmark is supported for create-dataset.")
        benchmark_name = benchmark_list[0]
        if benchmark_name not in benchmark_registry.names():
            raise ValueError(f"Invalid benchmark: {benchmark_name}. Valid options: {', '.join(benchmark_registry.names())}")

        benchmark_dir = root_path / "benchmarks" / benchmark_name
        mgr = ProteinDatasetManager(
            source=benchmark_dir,
            dataset_name=benchmark_name,
            transform_labels=False,
            download_if_missing=True,
            test_targets=request.test_targets,
        )
        mgr.ensure_ready()
        benchmark_path = mgr.root if mgr.root is not None else benchmark_dir
        _announce(f"Using {benchmark_name} data from {benchmark_path}")

        local_go_obo_path = benchmark_path / "go.obo" if (benchmark_path / "go.obo").exists() else None
        if local_go_obo_path is None:
            local_go_obo_path = benchmark_path / "go-basic.obo" if (benchmark_path / "go-basic.obo").exists() else None
        if benchmark_go_obo_path is None and local_go_obo_path is not None:
            benchmark_go_obo_path = local_go_obo_path

        dataset = mgr.dataset

        if go_obo_path is None and benchmark_go_obo_path is not None:
            go_obo_path = benchmark_go_obo_path
        if go_obo_path is not None:
            logger.info("Found GO OBO file for benchmark at %s", go_obo_path)

        logger.info("Loaded %s dataset with %d proteins", benchmark_name, len(dataset.records))

    if dataset.records and (request.structure_source is not None or request.structure_strategy is not None):
        dataset = _apply_dataset_structure_preferences(
            dataset,
            structure_source=request.structure_source,
            structure_strategy=request.structure_strategy,
        )

    if pdb_go_mapping and dataset.records and any(rec.structures for rec in dataset.records.values()):
        dataset = _apply_pdb_go_mapping(
            dataset,
            pdb_go_mapping=pdb_go_mapping,
            evidence_codes=evidence_codes_list,
        )

    has_go_annotations = any(rec.go_annotations for rec in dataset.records.values())

    if go_obo_path and has_go_annotations:
        logger.info("Mapping GO terms to aspects")
        if not go_obo_path.exists():
            raise ValueError(f"GO OBO file not found at {go_obo_path}")
        from profuse.data.goontology import GOOntology

        load_obsolete = request.go_strategy is not None
        go_ontology = GOOntology()
        go_ontology.load(obo_file=go_obo_path, load_obsolete=load_obsolete)

        unique_before = len(dataset.get_go_terms())
        logger.info("Unique GO terms before mapping: %d", unique_before)

        if request.go_strategy and load_obsolete:
            logger.info("Handling obsolete GO terms (strategy: %s)", request.go_strategy)
            dataset, obsolete_stats = dataset.manage_obsolete_terms(
                go_ontology=go_ontology,
                strategy=request.go_strategy,
                inplace=True,
            )
            logger.info("Obsolete terms found: %d", obsolete_stats["obsolete_found"])

        if request.propagate_go:
            logger.info("Propagating GO annotations using the GO ontology")
            dataset, stats_prop = dataset.propagate_go_annotations(go_ontology, inplace=True)
            logger.info("Updated %d annotations with corrected aspects", stats_prop["aspect_updates"])
            dataset.filter_go_terms([], exclude_generic=True, inplace=True)
            logger.info("Excluded generic root GO terms (GO:0003674, GO:0008150, GO:0005575) after propagation")
        else:
            logger.info("Mapping GO annotations to aspects without propagation")
            dataset, stats_map = dataset.align_go_aspects(go_ontology, inplace=True)
            logger.info("Updated %d annotations with corrected aspects", stats_map["aspect_updates"])

        if request.filter_terms_to_ontology:
            dataset, ontology_stats = dataset.filter_go_terms_to_allowed(
                go_ontology.terms(),
                inplace=True,
            )
            logger.info(
                "Filtered labels to GO OBO terms: removed %d annotations across %d terms; "
                "dropped %d proteins without remaining labels",
                ontology_stats["removed_annotations"],
                ontology_stats["removed_terms"],
                ontology_stats["dropped_records"],
            )

        unique_final = len(dataset.get_go_terms())
        logger.info("Unique GO terms after aspect mapping: %d", unique_final)
        logger.info("Net change in unique terms: %d", unique_final - unique_before)

    if request.support_threshold is not None and has_go_annotations:
        logger.info("Pruning low-support GO terms (protein-level support >= %d)", request.support_threshold)
        dataset, stats_prune = dataset.prune_go_terms_by_support(
            min_support=request.support_threshold,
            inplace=True,
        )
        logger.info("Removed %d terms; kept %d terms", stats_prune["removed_terms"], stats_prune["kept_terms"])

        remaining_support = dataset.compute_go_support()
        violations = [
            (aspect, go_id, count)
            for aspect, counts in remaining_support.items()
            for go_id, count in counts.items()
            if count < request.support_threshold
        ]
        if violations:
            sample = ", ".join(
                f"{aspect}:{go_id}={count}"
                for aspect, go_id, count in violations[:5]
            )
            raise ValueError(
                "Support-threshold pruning verification failed; remaining GO terms were found "
                f"below {request.support_threshold}. Sample: {sample}"
            )
        _announce("  - Verified all remaining GO terms meet the support threshold.")

    if not sequence_only and dataset.records:
        logger.info("Applying dataset curation steps")
        logger.info("Eliminating redundant sequences")
        dataset.filter_redundant_sequences(threshold=0.95)
        if request.extract_pdb_chains:
            logger.info("Transferring annotations from UniProt")
            dataset.filter_annotations_from_uniprot()

    if request.download_structures and not sequence_only and dataset.records:
        logger.info("Downloading protein structures")
        dataset.download_structures(
            output_path=output_path,
            format=request.structure_format,
            max_workers=request.max_workers,
        )
        logger.info("Downloaded structures to %s", output_path)

    logger.info("Saving dataset")
    if request.output_format == "parquet":
        dataset_path = output_path / "dataset.parquet"
        dataset.save_parquet(dataset_path)
    elif request.output_format == "hdf5":
        dataset_path = output_path / "dataset.h5"
        dataset.save(dataset_path, fmt="hdf5")
    elif request.output_format == "lmdb":
        dataset_path = output_path / "dataset.lmdb"
        dataset.save(dataset_path, fmt="lmdb")
    else:
        dataset_path = output_path / "dataset.json"
        dataset.save(dataset_path, fmt="json")
    logger.info("Dataset file (%s): %s", request.output_format.upper(), dataset_path)

    metadata_path = output_path / "metadata.json"
    stats_path = output_path / "statistics.txt"

    if go_obo_path is not None and go_obo_path.exists():
        for target_name in ("go.obo", "go-basic.obo"):
            target_path = output_path / target_name
            try:
                if target_path.resolve() == go_obo_path.resolve():
                    continue
            except FileNotFoundError:
                pass
            shutil.copy2(go_obo_path, target_path)

    if request.save_metadata:
        _save_dataset_metadata(
            dataset=dataset,
            metadata_path=metadata_path,
            request=request,
            sequence_only=sequence_only,
        )
    else:
        metadata_path = None

    if request.save_statistics:
        _save_dataset_statistics(
            dataset=dataset,
            stats_path=stats_path,
            sequence_only=sequence_only,
        )
    else:
        stats_path = None

    logger.info(
        "Dataset creation complete: dataset=%s path=%s format=%s proteins=%d",
        request.name,
        dataset_path,
        request.output_format,
        len(dataset.records),
    )
    return DatasetCreationResult(
        dataset=dataset,
        output_path=output_path,
        dataset_path=dataset_path,
        metadata_path=metadata_path,
        stats_path=stats_path,
        sequence_only=sequence_only,
    )

class DatasetCreator:
    """Unified dataset creation from Hydra config."""
    
    def __init__(self, cfg: DictConfig):
        """
        Initialize dataset creator.
        
        Args:
            cfg: Hydra configuration object
        """
        self.cfg = cfg
        self.output_dir = Path(cfg.output.data_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
                
    def create_datasets(self) -> List[ProteinDataset]:
        """
        Create all datasets specified in config.
        
        Returns:
            List of created ProteinDataset objects
        """
        
        logger.info("="*80)
        logger.info(f"Creating dataset: {self.cfg.name}")
        logger.info(f"Description: {self.cfg.description}")
        logger.info(f"Type: {self.cfg.dataset_type}")
        logger.info("="*80)

        # Create individual datasets (downloads happen on-demand)
        datasets = []
        for i, dataset_cfg in enumerate(self.cfg.datasets):
            logger.info(f"\n{'='*60}")
            logger.info(f"Creating dataset {i+1}/{len(self.cfg.datasets)}: {dataset_cfg.name}")
            logger.info(f"{'='*60}")
            
            dataset = self._create_single_dataset(dataset_cfg)
            datasets.append(dataset)
        
        # Save statistics
        if self.cfg.get('output', {}).get('save_statistics', False):
            self._save_statistics(datasets)
        
        logger.info("\n" + "="*80)
        logger.info(f"Successfully created {len(datasets)} dataset(s)")
        logger.info("="*80)
        
        return datasets
        
    def _create_single_dataset(self, dataset_cfg: DictConfig) -> ProteinDataset:
        """
        Create a single dataset from config - replicates CLI create_dataset workflow.
        
        Args:
            dataset_cfg: Configuration for this specific dataset
            
        Returns:
            Created ProteinDataset
        """
        logger.info(dataset_cfg.name)

        sources_cfg = self.cfg.get("sources", {})
        filtering_cfg = self.cfg.get("filtering", {})
        go_versions = list(sources_cfg.get("go", {}).get("versions", []))

        request = DatasetCreationRequest(
            name=str(dataset_cfg.name),
            output_dir=self.output_dir,
            uniprot_version=str(dataset_cfg.get("uniprot_version")) if dataset_cfg.get("uniprot_version") else None,
            go_version=str(go_versions[0]) if go_versions else None,
            goa_version=str(dataset_cfg.get("goa_version")) if dataset_cfg.get("goa_version") else None,
            benchmark=str(dataset_cfg.get("benchmark")) if dataset_cfg.get("benchmark") else None,
            propagate_go=bool(self.cfg.get("go_processing", {}).get("propagate", True)),
            sifts=bool(sources_cfg.get("sifts", False)),
            seq_sources=[str(src) for src in sources_cfg.get("seq_sources", [])],
            support_threshold=(
                int(filtering_cfg.get("support_threshold"))
                if filtering_cfg.get("support_threshold") is not None
                else None
            ),
            test_targets=str(self.cfg.get("filtering", {}).get("test_targets", "annotated")),
            evidence_codes=[str(code) for code in filtering_cfg.get("evidence_codes", [])],
            protein_ids_file=Path(str(dataset_cfg.get("protein_ids_file"))) if dataset_cfg.get("protein_ids_file") else None,
            structure_source=str(dataset_cfg.get("structure_source")) if dataset_cfg.get("structure_source") else None,
            structure_strategy=str(dataset_cfg.get("structure_strategy")) if dataset_cfg.get("structure_strategy") else None,
            extract_pdb_chains=bool(dataset_cfg.get("extract_pdb_chains", False)),
            structure_format=str(dataset_cfg.get("structure_format", "pdb")),
            max_workers=int(self.cfg.get("processing", {}).get("max_workers", 8)),
            afdb_version=int(dataset_cfg.get("afdb_version", 4)),
            download_structures=bool(dataset_cfg.get("download_structures", False)),
            go_strategy=str(self.cfg.get("go_processing", {}).get("go_strategy", "remove")),
            output_format=str(self.cfg.get("output", {}).get("format", "json")),
            filter_cafa5=bool(dataset_cfg.get("filter_cafa5", False)),
            filter_terms_to_ontology=bool(self.cfg.get("go_processing", {}).get("filter_terms_to_ontology", True)),
            save_metadata=bool(self.cfg.get("output", {}).get("save_metadata", False)),
            save_statistics=bool(self.cfg.get("output", {}).get("save_statistics", False)),
        )
        result = create_dataset_from_request(request)
        if result.dataset is None:
            raise ValueError(f"Dataset creation returned no dataset for {dataset_cfg.name}")
        return result.dataset
    
    
    def _filter_sequences(self, dataset: ProteinDataset) -> ProteinDataset:
        """Filter by sequence properties."""
        
        if 'sequence' not in self.cfg.filtering:
            return dataset
        
        cfg = self.cfg.filtering.sequence
        min_len = cfg.get('min_length', 0)
        max_len = cfg.get('max_length', float('inf'))
        
        logger.info(f"Filtering sequences: {min_len} ≤ length ≤ {max_len}")
        
        before = len(dataset.records)
        filtered_records = {}
        
        for uid, record in dataset.records.items():
            if record.sequence:
                seq_len = len(record.sequence)
                if min_len <= seq_len <= max_len:
                    filtered_records[uid] = record
        
        dataset.records = filtered_records
        after = len(dataset.records)
        
        logger.info(f"  Filtered: {before} → {after} proteins ({before - after} removed)")
        
        return dataset
    
    def _ensure_sequence_completeness(self, dataset: ProteinDataset) -> ProteinDataset:
        """Ensure all proteins have sequences."""
        
        if not self.cfg.get('quality_control', {}).get('check_sequence_completeness', True):
            return dataset
        
        logger.info("Checking sequence completeness...")
        
        missing = [uid for uid, rec in dataset.records.items() if not rec.sequence]
        
        if missing:
            logger.warning(f"{len(missing)} proteins without sequences")
            logger.info("  Removing proteins without sequences...")
            
            dataset.records = {
                uid: rec for uid, rec in dataset.records.items()
                if rec.sequence
            }
            
            logger.info(f"Removed {len(missing)} proteins")
        else:
            logger.info("All proteins have sequences")
        
        return dataset
    
    def _remove_duplicates(self, dataset: ProteinDataset) -> ProteinDataset:
        """Remove duplicate annotations."""
        
        if not self.cfg.get('quality_control', {}).get('remove_duplicates', True):
            return dataset
        
        logger.info("Removing duplicate annotations...")
        
        total_removed = 0
        for record in dataset.records.values():
            before = len(record.go_annotations)
            
            # Deduplicate based on (term_id, aspect, evidence_codes)
            unique_annotations = []
            seen = set()
            
            for ann in record.go_annotations:
                # Convert evidence_code list to tuple for hashing
                ev_tuple = tuple(sorted(ann.evidence_code)) if ann.evidence_code else ()
                key = (ann.term_id, ann.aspect, ev_tuple)
                
                if key not in seen:
                    unique_annotations.append(ann)
                    seen.add(key)
            
            record.go_annotations = unique_annotations
            removed = before - len(unique_annotations)
            total_removed += removed
        
        if total_removed > 0:
            logger.info(f"Removed {total_removed} duplicate annotations")
        else:
            logger.info("No duplicates found")
        
        return dataset
    
    def _check_annotation_consistency(self, dataset: ProteinDataset) -> ProteinDataset:
        """Check and fix annotation consistency issues."""
        
        if not self.cfg.get('quality_control', {}).get('check_annotation_consistency', False):
            return dataset
        
        logger.info("Checking annotation consistency...")
        
        issues_found = 0
        
        for uid, record in dataset.records.items():
            # Remove annotations with invalid aspects
            valid_aspects = {'MFO', 'BPO', 'CCO'}
            original_count = len(record.go_annotations)
            
            record.go_annotations = [
                ann for ann in record.go_annotations
                if ann.aspect in valid_aspects
            ]
            
            removed = original_count - len(record.go_annotations)
            if removed > 0:
                issues_found += removed
        
        if issues_found > 0:
            logger.info(f"Fixed {issues_found} annotation consistency issues")
        else:
            logger.info("No annotation consistency issues found")
        
        return dataset
    
    def _validate_go_terms(self, dataset: ProteinDataset) -> ProteinDataset:
        """Validate GO terms against GO ontology."""
        
        if not self.cfg.get('quality_control', {}).get('validate_go_terms', False):
            return dataset
        
        logger.info("Validating GO terms...")
        
        # Download GO ontology if needed
        from profuse.data.utils import get_data_root
        data_root = get_data_root()
        
        # Try to find GO OBO file
        go_obo_path = data_root / "raw" / "go" / "go.obo"
        
        if not go_obo_path.exists():
            logger.info("  Downloading GO ontology...")
            try:
                # Check if GO version is specified in config
                go_version = self.cfg.sources.get('go', {}).get('version')
                if go_version:
                    self.go_downloader.download_and_extract(go_version)
                else:
                    logger.warning(f"No GO version specified in config")
                    logger.warning(f"Skipping GO term validation")
                    return dataset
            except Exception as e:
                logger.warning(f"Could not download GO: {e}")
                logger.warning(f"Skipping GO term validation")
                return dataset
        
        # Load GO terms
        logger.info("  Loading GO ontology...")
        valid_go_terms = set()
        
        try:
            with open(go_obo_path, 'r') as f:
                for line in f:
                    if line.startswith('id: GO:'):
                        go_id = line.strip().split('id: ')[1]
                        valid_go_terms.add(go_id)
        except Exception as e:
            logger.warning(f"Could not parse GO ontology: {e}")
            logger.warning(f"Skipping GO term validation")
            return dataset
        
        logger.info(f"Loaded {len(valid_go_terms)} valid GO terms")
        
        # Validate annotations
        invalid_count = 0
        removed_count = 0
        
        for uid, record in dataset.records.items():
            valid_annotations = []
            
            for ann in record.go_annotations:
                if ann.term_id in valid_go_terms:
                    valid_annotations.append(ann)
                else:
                    invalid_count += 1
                    removed_count += 1
            
            record.go_annotations = valid_annotations
        
        if invalid_count > 0:
            logger.warning(f"Found {invalid_count} invalid GO terms")
            logger.info(f"Removed {removed_count} invalid annotations")
        else:
            logger.info(f"All GO terms are valid")
        
        return dataset
    
    def _save_metadata(self, output_path: Path, dataset_cfg: DictConfig):
        """Save dataset metadata."""
        
        metadata_file = output_path / "metadata.json"
        
        import json
        
        # Get GO processing options
        go_processing = self.cfg.get('go_processing', {})
        
        metadata = {
            "name": dataset_cfg.name,
            "description": dataset_cfg.get('description', ''),
            
            # Filtering options
            "filtering": OmegaConf.to_container(self.cfg.filtering),
            "evidence_codes": list(self.cfg.filtering.get('evidence_codes', [])),
            "support_threshold": self.cfg.get('filtering', {}).get('support_threshold'),
            
            # GO processing options
            "propagate_go": go_processing.get('propagate', True),
            "go_strategy": go_processing.get('go_strategy', 'remove'),
            "filter_terms_to_ontology": go_processing.get('filter_terms_to_ontology', True),
            
            # Output options
            "output_format": self.cfg.get('output', {}).get('format', 'json'),
            
            # Quality control options
            "quality_control": OmegaConf.to_container(self.cfg.get('quality_control', {})),
            
            # Metadata
            "created_with": "profuse.create_dataset (Hydra)",
        }
        
        # Add optional fields if they exist
        if hasattr(dataset_cfg, 'goa_version') and dataset_cfg.goa_version:
            metadata["goa_version"] = dataset_cfg.goa_version
        
        if hasattr(dataset_cfg, 'uniprot_version') and dataset_cfg.uniprot_version:
            metadata["uniprot_version"] = dataset_cfg.uniprot_version
        
        # Add GO version if available
        go_versions = self.cfg.sources.get('go', {}).get('versions', [])
        if go_versions:
            metadata["go_version"] = go_versions[0]
        
        # Add sequence sources if available
        seq_sources = self.cfg.sources.get('seq_sources', [])
        if seq_sources:
            metadata["seq_sources"] = list(seq_sources)
        
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)
    
    def _save_statistics(self, datasets: List[ProteinDataset]):
        """Save dataset statistics."""
        
        stats_file = self.output_dir / self.cfg.name / "statistics.txt"
        stats_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(stats_file, 'w') as f:
            f.write(f"Dataset: {self.cfg.name}\n")
            f.write(f"Description: {self.cfg.description}\n")
            f.write(f"Type: {self.cfg.dataset_type}\n\n")
            
            for i, dataset in enumerate(datasets):
                if i >= len(self.cfg.datasets):
                    break
                    
                dataset_cfg = self.cfg.datasets[i]
                f.write(f"\n{'='*60}\n")
                f.write(f"Dataset {i+1}: {dataset_cfg.name}\n")
                f.write(f"{'='*60}\n")
                f.write(f"Total proteins: {len(dataset.records)}\n")
                
                # Count annotations by aspect
                aspect_counts = {'MFO': 0, 'BPO': 0, 'CCO': 0}
                for record in dataset.records.values():
                    for ann in record.go_annotations:
                        if ann.aspect in aspect_counts:
                            aspect_counts[ann.aspect] += 1
                
                f.write(f"MFO annotations: {aspect_counts['MFO']}\n")
                f.write(f"BPO annotations: {aspect_counts['BPO']}\n")
                f.write(f"CCO annotations: {aspect_counts['CCO']}\n")
        
        logger.info(f"\nStatistics saved to: {stats_file}")


@hydra.main(version_base="1.1", config_path="conf", config_name="create_dataset")
def main(cfg: DictConfig):
    """
    Main entry point for dataset creation.
    
    Args:
        cfg: Hydra configuration object
    """
    
    # Print config
    logger.info("\n" + "="*80)
    logger.info("DATASET CREATION CONFIGURATION")
    logger.info("="*80)
    logger.info(OmegaConf.to_yaml(cfg))
    logger.info("="*80 + "\n")
    
    # Create datasets
    creator = DatasetCreator(cfg.dataset_creation)
    datasets = creator.create_datasets()


if __name__ == "__main__":
    from profuse.utils.hydra_plugins import register_experiments_searchpath
    register_experiments_searchpath()
    main()