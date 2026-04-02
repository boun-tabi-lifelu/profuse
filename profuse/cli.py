from __future__ import annotations
from email.policy import default
import click
import logging
import shutil
from typing import Dict, List, Optional, Tuple, Sequence
from pathlib import Path


logger = logging.getLogger(__name__)

_PROFUSE_LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
_PROFUSE_LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"


def _configure_profuse_logging(level: int = logging.INFO) -> None:
    """Configure CLI logging to match the rest of ProFuSE with timestamps."""
    root_logger = logging.getLogger()
    formatter = logging.Formatter(
        _PROFUSE_LOG_FORMAT,
        datefmt=_PROFUSE_LOG_DATEFMT,
    )

    if not root_logger.handlers:
        logging.basicConfig(
            level=level,
            format=_PROFUSE_LOG_FORMAT,
            datefmt=_PROFUSE_LOG_DATEFMT,
        )
        return

    for handler in root_logger.handlers:
        handler.setFormatter(formatter)

    if root_logger.level == logging.NOTSET or root_logger.level > level:
        root_logger.setLevel(level)


def _default_eval_output_root(predictions: str) -> Path:
    pred_path = Path(predictions)
    return pred_path if pred_path.is_dir() else pred_path.parent


def _bundled_ia_candidates(root: Path) -> List[Path]:
    """Return standard bundled IA candidate paths under a dataset root."""
    return [root / "IA.txt", root / "IA_computed.txt"]


def _load_dataset_for_ia(
    *,
    dataset_ref: Path | str,
    go_obo_path: Path,
    download_if_missing: bool = False,
):
    """Load a dataset through ProteinDatasetManager for IA resolution/computation."""
    from profuse.data.dataset_manager import ProteinDatasetManager

    ref_path = Path(dataset_ref).expanduser()
    mgr_kwargs = {
        "transform_labels": False,
        "go_obo_path": str(go_obo_path),
        "download_if_missing": download_if_missing,
    }
    if ref_path.exists():
        mgr_kwargs["source"] = str(ref_path)
    else:
        mgr_kwargs["dataset_name"] = str(dataset_ref)
    mgr = ProteinDatasetManager(**mgr_kwargs)
    mgr.ensure_ready()
    return mgr


def _compute_ia_from_dataset_records(
    *,
    records,
    go_obo_path: Path,
    valid_rel: Sequence[str],
    allow_orphans: bool,
    output_path: Path,
) -> Path:
    """Compute IA from already loaded ProteinRecord objects and persist it."""
    from profuse.data.dataset import ProteinDataset
    from profuse.data.goontology import GOOntology, IACalculator

    dataset = ProteinDataset(records={record.uid: record for record in records})
    ontology = GOOntology(valid_rel=tuple(valid_rel), allow_orphans=allow_orphans).load(
        obo_file=go_obo_path
    )
    calculator = IACalculator(ontology=ontology)
    ia_map = calculator.compute_ia(dataset, propagate=True)
    calculator.save_ia_file(ia_map, output_path)
    logger.info("Computed IA for %d terms -> %s", len(ia_map), output_path)
    return output_path


def _annotation_dataset_from_file(annotation_file: Path, go_obo_path: Path, valid_rel: Sequence[str], allow_orphans: bool):
    """Build a minimal ProteinDataset from a GT annotation file for IA fallback."""
    from profuse.data.dataset import GOAnnotation, ProteinDataset, ProteinRecord
    from profuse.data.goontology import GOOntology

    ontology = GOOntology(valid_rel=tuple(valid_rel), allow_orphans=allow_orphans).load(
        obo_file=go_obo_path
    )

    records: Dict[str, ProteinRecord] = {}
    skipped_rows = 0
    with annotation_file.open("r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            parts = line.split(",") if "," in line else line.split()
            if len(parts) < 2:
                skipped_rows += 1
                continue

            pid, term_in = parts[0], parts[1]
            if not pid or not term_in.startswith("GO:"):
                skipped_rows += 1
                continue

            primary = ontology.primary_id(term_in)
            aspect = ontology.aspect_of(primary)
            if aspect is None:
                skipped_rows += 1
                continue

            record = records.setdefault(pid, ProteinRecord(uid=pid))
            record.go_annotations.append(GOAnnotation(term_id=primary, aspect=aspect))

    if skipped_rows:
        logger.info(
            "Skipped %d non-annotation rows while building IA fallback dataset from %s",
            skipped_rows,
            annotation_file,
        )

    return ProteinDataset(records=records)


def _resolve_evaluation_ia_file(
    *,
    ground_truth: str,
    go_obo_path: Path,
    ia_file: Optional[str],
    valid_rel: Sequence[str],
    allow_orphans: bool,
    output_root: Path,
) -> Optional[Path]:
    """
    Resolve IA for `profuse evaluate`.

    Preference order:
    1) explicit `--ia-file`
    2) bundled `IA.txt` or `IA_computed.txt` beside the GT source
    3) compute IA and persist `IA_computed.txt` under the evaluation output root
    """
    if ia_file:
        resolved = Path(ia_file).expanduser()
        logger.info("Using explicit IA file: %s", resolved)
        return resolved

    gt_path = Path(ground_truth).expanduser()
    if gt_path.exists():
        search_root = gt_path if gt_path.is_dir() else gt_path.parent
        bundled = next((candidate for candidate in _bundled_ia_candidates(search_root) if candidate.exists()), None)
        if bundled is not None:
            logger.info("Using bundled IA file discovered beside ground truth: %s", bundled)
            return bundled

    output_root.mkdir(parents=True, exist_ok=True)
    computed_ia_path = output_root / "IA_computed.txt"

    try:
        if gt_path.suffix.lower() in {".tsv", ".csv"}:
            logger.warning(
                "No IA file provided for annotation-file evaluation. Computing IA from %s directly; "
                "for benchmark-style weighted metrics, prefer an IA file computed from training annotations.",
                gt_path,
            )
            dataset = _annotation_dataset_from_file(
                annotation_file=gt_path,
                go_obo_path=go_obo_path,
                valid_rel=valid_rel,
                allow_orphans=allow_orphans,
            )
            if not dataset.records:
                raise ValueError(f"No valid GO annotations found in {gt_path}")
            return _compute_ia_from_dataset_records(
                records=dataset.records.values(),
                go_obo_path=go_obo_path,
                valid_rel=valid_rel,
                allow_orphans=allow_orphans,
                output_path=computed_ia_path,
            )

        mgr = _load_dataset_for_ia(dataset_ref=gt_path, go_obo_path=go_obo_path, download_if_missing=False)
        train_records = mgr.get_split_records("train")
        if train_records:
            logger.info(
                "No IA file provided; computing IA from train split exposed by ground truth dataset (%d records)",
                len(train_records),
            )
            records = train_records
        else:
            logger.warning(
                "Ground truth dataset %s does not expose a train split. Computing IA from all loaded records instead.",
                gt_path,
            )
            records = list(mgr.dataset.records.values())
        if not records:
            raise ValueError(f"No records available to compute IA from {gt_path}")
        return _compute_ia_from_dataset_records(
            records=records,
            go_obo_path=go_obo_path,
            valid_rel=valid_rel,
            allow_orphans=allow_orphans,
            output_path=computed_ia_path,
        )
    except Exception as exc:
        logger.warning("IA fallback computation failed for %s: %s", ground_truth, exc)
        logger.warning("Continuing without IA; weighted metrics will be skipped.")
        return None


@click.group(invoke_without_command=True)
@click.pass_context
def cli(ctx):
    """ProFuSE: A Benchmarking Library for Structure-based Protein Function Prediction"""
    if ctx.invoked_subcommand is None:
        click.echo("ProFuSE v1.0 - Use 'profuse --help' for commands")
        ctx.exit()


def _ensure_split_backend_available(split_type: str) -> None:
    required_tools = {
        "sequence_similarity": ("cd-hit", "cd-hit-2d"),
        "structural_similarity": ("foldseek",),
        "temporal_similarity_stratified": ("mmseqs", "foldseek"),
    }.get(split_type, ())

    missing = [tool for tool in required_tools if shutil.which(tool) is None]
    if missing:
        raise click.ClickException(
            f"{split_type} requires external tool(s) on PATH: {', '.join(missing)}. "
            "Install them and rerun the split."
        )


@cli.command()
@click.option('--uniprot-version', help='UniProt release version (e.g., 2023_01)')
@click.option('--go-version', help='GO release version (e.g., 2024-11-03)')
@click.option('--goa-version', help='GOA release version (e.g., 2024-01-01)')
@click.option('--sifts', is_flag=True, help='Download SIFTS mappings for UniProt to PDB structures')
@click.option('--current-fasta', is_flag=True, help='Download current UniProt FASTA dataset')
@click.option('--dataset-file', help='Path to existing protein dataset file (JSON or pickle)')
@click.option('--benchmark', help='Download a benchmark dataset (e.g., cafa5 or blast_knn)')
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path, file_okay=False),
    default=lambda: _get_data_root() / "raw",
    show_default="data/raw (or $PROFUSE_DATA_DIR/raw if set)",
    help="Where raw downloads will be stored.",
)
@click.option('--structure-format', default='pdb', type=click.Choice(['pdb', 'mmcif', 'cif', 'bcif']), help='Structure format for PDB downloads')
@click.option('--max-workers', default=8, type=int, help='Number of parallel workers for structure downloads')
@click.option('--evidence-codes', help='GO evidence codes to filter (comma-separated, e.g., EXP,IDA,IPI)')
@click.option('--afdb-version', default=4, type=int, help='AlphaFold DB version')
@click.option('--dataset-name',help='Name for the dataset (used to store filtered annotations for profuse create_dataset)')
@click.option('--structure-source', type=click.Choice(['pdb', 'afdb']), default=None,help='If set, keep only structures from this source; omit for sequence-only.')
@click.option('--structure-strategy', type=click.Choice(['best_pdb']), default=None,
              help='Strategy for selecting structures (default: best_pdb).')  
@click.pass_context
def download_dataset(ctx, uniprot_version: Optional[str], go_version: Optional[str], goa_version: Optional[str], sifts: Optional[bool],
                     dataset_file: Optional[str], output_dir: str, current_fasta: bool, benchmark: Optional[str],
                     structure_format: str, max_workers: int, afdb_version: int, evidence_codes: Optional[str], 
                     dataset_name: Optional[str], structure_source: Optional[str], structure_strategy: Optional[str]):
    """
    This command downloads data from UniProt, GO, and structures (PDB/AlphaFold) from existing datasets.
    It uses the ProteinDataset schema for interoperability.

    You can selectively download:
    - UniProt data (SwissProt .dat files)
    - GO ontology terms (to be used for annotation aspect inference)
    - Protein structures for an existing dataset (PDB or AlphaFold)

    Parameters:
        --uniprot-version TEXT
            UniProt release version, e.g., '2024_04'.
            Downloads SwissProt `.dat` files containing protein sequence and annotation data.

        --go-version TEXT
            Gene Ontology release version, e.g., '2024-11-03'.
            Downloads ontology structure and term definitions used to classify protein function.

        --goa-version TEXT
            Gene Ontology Annotation release version, e.g., '2023-12-04'.
            Downloads GOA files that provide functional annotations for proteins.

        --sifts 
            If set, downloads SIFTS mappings for UniProt to PDB structures.

        --current-fasta
            If set, downloads the current UniProt FASTA dataset.
            Useful for obtaining the latest sequences.

        --benchmark TEXT
            Download benchmark dataset(s). Comma-separated list (e.g., cafa5,blast_knn).
            Available benchmarks: cafa5, blast_knn.

        --dataset-file TEXT
            Path to an existing protein dataset (JSON or pickle format) containing protein records.
            Structures will be downloaded for the proteins in this dataset if provided.

        --output-dir PATH
            Directory to store downloaded data. Defaults to `data/raw` or `$PROFUSE_DATA_DIR/raw` if set.

        --dataset-name TEXT
            Name for the dataset (used to store filtered annotations for profuse create_dataset).

        --structure-format [pdb|mmcif|cif|bcif]
            Format to use when downloading PDB structures. Defaults to 'pdb'.

        --max-workers INTEGER
            Number of parallel workers for downloading structures. Default: 8.

        --afdb-version INTEGER
            Version of AlphaFold DB to use (currently fixed at v4 for most applications).

        --structure-source [pdb|afdb]
            If set, keep only structures from the chosen source when filtering datasets.
            Omit for mixed sources or sequence-only mode.

        --structure-strategy [best_pdb]
            Strategy for selecting structures when multiple are available (default: best_pdb).
            Currently only 'best_pdb' is supported, which selects the best quality PDB structure.

        --evidence-codes TEXT
            GO evidence codes to filter (comma-separated, e.g., 'EXP,IDA,IPI').
            Only annotations with these evidence codes will be retained.

    Examples:
        - Download UniProt data
        profuse download-dataset --uniprot-version 2024_04

        - Download GO data
        profuse download-dataset --go-version 2024-11-03

        - Download GOA data
        profuse download-dataset --goa-version 2023-12-04

        - Download current UniProt FASTA dataset
        profuse download-dataset --current-fasta

        - Download CAFA5 dataset
        profuse download-dataset --benchmark cafa5

        - Download BlastKNN dataset
        profuse download-dataset --benchmark blast_knn

        - Download multiple benchmark datasets
        profuse download-dataset --benchmark cafa5,blast_knn

        - Download structures from existing dataset
        profuse download-dataset --dataset-file data/benchmarks/datasets/dataset.json

        - Download UniProt data, filter by evidence codes, store the filtered annotations in the dataset for future use
        profuse download-dataset --uniprot-version 2024_04 --evidence-codes "EXP,IDA" --dataset-name my_dataset

        - Download everything
        profuse download-dataset --uniprot-version 2024_04 --go-version 2024-11-03 --dataset-file data/benchmarks/datasets/dataset.json
    """
    if not any([uniprot_version, go_version, dataset_file, goa_version, current_fasta, benchmark]):
        click.echo(ctx.get_help())
        ctx.exit()

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    evidence_codes_list = None
    # Step 1: - Download required data
    if uniprot_version:
        click.echo(f"Step 1: Downloading UniProt data (version {uniprot_version})...")

        from profuse.data.downloaders import UniProtDownloader

        uniprot_dir = output_path / "uniprot" / f"release_{uniprot_version}"
        uniprot_downloader = UniProtDownloader(uniprot_dir)

        
        if evidence_codes:
            evidence_codes_list = [code.strip().upper() for code in evidence_codes.split(",")]

        if structure_source is None or structure_strategy is None:
            uniprot_json_path = uniprot_downloader.download(
                dataset_name=dataset_name,
                version=uniprot_version,
                output_filename=f"uniprot_{uniprot_version}",
                evidence_codes=evidence_codes_list
            )[0]
            click.echo(f"Downloaded UniProt data to {uniprot_json_path}")
        elif sifts:
            from profuse.data.downloaders import SIFTSDownloader
            sifts_dir = output_path / "sifts"
            pdb_go_mapping = SIFTSDownloader(sifts_dir).sifts_mappings()
            uniprot_json_path = uniprot_downloader.download(
                dataset_name=dataset_name,
                version=uniprot_version,
                output_filename=f"uniprot_{uniprot_version}",
                evidence_codes=evidence_codes_list,
                structure_source=structure_source,
                structure_strategy=structure_strategy,
                pdb_go_mapping=pdb_go_mapping
            )[0]
            click.echo(f"Downloaded UniProt data to {uniprot_json_path}")
    if sifts: 
        click.echo(f"Step 1: Downloading SIFTS mappings...")
        
        from profuse.data.downloaders import SIFTSDownloader
        sifts_dir = output_path / "sifts"
        sifts_downloader = SIFTSDownloader(sifts_dir)
        
        sifts_mappings_path, sifts_dataset = sifts_downloader.download(
            evidence_codes=evidence_codes_list,
            output_filename="sifts_pdb_chain_go"
        )
        click.echo(f"Created dataset with SIFTS mappings at {sifts_mappings_path}")
        click.echo(f"  - SIFTS dataset contains {len(sifts_dataset.records)} PDB chain records")
    
    if goa_version:
        click.echo(f"Step 1: Downloading GOA data (version {goa_version})...")

        from profuse.data.downloaders import GOADownloader

        goa_dir = output_path / "goa" / f"release_{goa_version}"
        goa_downloader = GOADownloader(goa_dir)

        evidence_codes_list = None
        if evidence_codes:
            evidence_codes_list = [code.strip().upper() for code in evidence_codes.split(",")]

        goa_csv_path = goa_downloader.download(
            version=goa_version, evidence_codes=evidence_codes_list
        )
        click.echo(f"Downloaded GOA data to {goa_csv_path}")

    if current_fasta:
        click.echo("Step 1: Downloading current UniProt FASTA dataset...")

        from profuse.data.downloaders import UniProtCurrentFastaDownloader
        uniprot_dir = output_path / "uniprot" / "current_fasta"
        uniprot_downloader = UniProtCurrentFastaDownloader(uniprot_dir)

        fasta_path = uniprot_downloader.download_and_extract()
        click.echo(f"Downloaded current UniProt FASTA data to {fasta_path}")

    # Parse benchmark datasets
    benchmark_list = []
    if benchmark:
        # Split by comma and clean up whitespace
        benchmark_list = [name.strip().lower() for name in benchmark.split(',')]
        
        # Validate benchmark names using registry
        from profuse.data.benchmarks.registry import benchmark_registry
        valid_benchmarks = benchmark_registry.names()
        for bench_name in benchmark_list:
            if bench_name not in valid_benchmarks:
                raise click.BadParameter(f"Invalid benchmark: {bench_name}. Valid options: {', '.join(valid_benchmarks)}")

        from profuse.data.benchmarks.downloader import BenchmarkDownloader

        # Download benchmark datasets
        for benchmark_name in benchmark_list:
            click.echo(f"Step 1: Downloading {benchmark_name} dataset...")

            benchmark_dir = output_path.parent / "benchmarks"
            benchmark_downloader = BenchmarkDownloader(benchmark_dir / benchmark_name)

            benchmark_path = benchmark_downloader.download(benchmark_name)
            click.echo(f"Downloaded {benchmark_name} data to {benchmark_path}")

    # Step 2: Download GO data
    if go_version:
        click.echo(f"Step 2: Downloading GO data (version {go_version})...")

        from profuse.data.downloaders import GODownloader

        go_dir = output_path / "go"
        go_downloader = GODownloader(go_dir)

        go_csv_path = go_downloader.download_and_extract(go_version)
        click.echo(f"Downloaded GO data to {go_csv_path}")

    # Step 3: Download structures from existing dataset
    if dataset_file:
        click.echo(f"Step 3: Loading dataset from {dataset_file}...")

        from profuse.data.dataset import ProteinDataset
        import pickle

        dataset_path = Path(dataset_file)
        if not dataset_path.exists():
            raise click.UsageError(f"Dataset file not found: {dataset_file}")

        # Load dataset
        dataset = ProteinDataset()
        if dataset_path.suffix == ".json":
            dataset.load(dataset_path)
        elif dataset_path.suffix == ".pkl":
            with open(dataset_path, "rb") as f:
                dataset = pickle.load(f)
        else:
            raise click.UsageError(
                f"Unsupported dataset format: {dataset_path.suffix}. Use .json or .pkl"
            )

        click.echo(f"Loaded dataset with {len(dataset.records)} proteins")

        dataset.download_structures(
            output_path=output_path, format=structure_format, max_workers=max_workers
        )
        click.echo(f"Downloaded structures to {output_path}")

    click.echo("Download completed successfully!")


@cli.command()
@click.option('--uniprot-version', help='UniProt release version (e.g., 2023_01)')
@click.option('--go-version', help='GO release version (e.g., 2024-11-03)')
@click.option('--goa-version', help='GOA release version (e.g., 2024-01-01)')
@click.option('--benchmark', help='Download benchmark dataset(s). Comma-separated list (e.g., cafa5,blast_knn)')
@click.option('--disable-propagation', is_flag=True, help='Disable GO annotation propagation (propagation is enabled by default)')
@click.option('--sifts', is_flag=True, help='Download SIFTS mappings for UniProt to PDB structures')
@click.option('--seq-sources', help='Comma-separated sequence sources to include for goa annotations filtering (e.g., swissprot,cafa5)')
@click.option('--evidence-codes', help='GO evidence codes to filter (comma-separated, e.g., EXP,IDA,IPI)')
@click.option('--support-threshold', type=int, help='Minimum protein-level support for GO terms to be retained')
@click.option(
    '--test-targets',
    type=click.Choice(['annotated', 'superset']),
    default='annotated',
    show_default=True,
    help='For CAFA benchmark datasets, keep only annotated test targets or the full test superset.',
)
@click.option('--protein-ids-file',
              type=click.Path(path_type=Path, exists=True, dir_okay=False, readable=True),
              help='Path to a file containing UniProt accessions. '
                   'Text: one ID per line (comments starting with # are ignored). '
                   'CSV: must contain a "uid" column.'
              )
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path, file_okay=False),
    default=lambda: _get_data_root(),
    show_default="data/ (or $PROFUSE_DATA_DIR/ if set)",
    help="Where files will be stored.",
)
@click.option('--structure-source', type=click.Choice(['pdb', 'afdb']), default=None,
            help='If set, keep only structures from this source; omit for sequence-only.')
@click.option('--structure-strategy', type=click.Choice(['best_pdb']), default=None,
              help='Strategy for selecting structures (default: best_pdb).')   
@click.option('--extract-pdb-chains', is_flag=True,
            help='Extract chain-level sequences for PDB entries (ignored unless structures are used).')
@click.option('--download-structures', is_flag=True,
            help='Download PDB/AFDB structures referenced by the dataset.')
@click.option('--structure-format', default='pdb', type=click.Choice(['pdb', 'mmcif', 'cif', 'bcif']),
            help='Structure format for PDB downloads')
@click.option('--max-workers', default=8, help='Number of parallel workers for structure downloads')
@click.option('--afdb-version', default=4, help='AlphaFold DB version')
@click.option('--output-format', 
              type=click.Choice(['json', 'parquet', 'hdf5', 'lmdb']), 
              default='json',
              show_default=True,
              help='Output format for the dataset file')
@click.option('--name', required=True, help='Name for the output dataset (used as folder)')
@click.option('--go-strategy', 
              type=click.Choice(['remove', 'replace', 'keep']), 
              default='remove',
              help='Strategy for handling obsolete GO terms: remove (default), replace with replaced_by term, or keep as-is')
@click.option('--filter-cafa5', is_flag=True, default=False,
              help='If set, filters GOA annotations to only include proteins present in the CAFA5 training set and test super set.')
@click.pass_context
def create_dataset(ctx, uniprot_version: Optional[str], go_version: Optional[str], 
                   goa_version: Optional[str], benchmark: Optional[str], disable_propagation: Optional[bool], sifts: Optional[bool], 
                   seq_sources: Optional[str], support_threshold: Optional[int], test_targets: str,
                   evidence_codes: Optional[str], protein_ids_file: Optional[Path],
                   output_dir: Path, name: str, structure_source: Optional[str], 
                   structure_strategy: Optional[str], extract_pdb_chains: bool, 
                   structure_format: str, max_workers: int, afdb_version: int,  
                   download_structures: bool, go_strategy: str, output_format: str, filter_cafa5: bool):
    """
    This command creates datasets by downloading and processing data from UniProt, GO, PDB, and AlphaFold DB.
    It uses ProteinDataset schema for interoperability and provides a unified workflow from raw data to curated set.
    Sequence-only datasets can be created by skipping structure-related steps. (default behavior)

    Parameters:
        --name TEXT (required)
            Output dataset name. A folder with this name will be created under <output-dir>/benchmarks/ (./data/benchmarks/<name>/).

        --output-dir PATH
            Base directory to store all files. Defaults to 'data/' or '$PROFUSE_DATA_DIR/' if set.

        --uniprot-version TEXT
            UniProt release version (e.g., '2024_04'). If provided, UniProt data will be downloaded and parsed.

        --go-version TEXT
            Gene Ontology release date (e.g., '2024-11-03'). If provided, GO ontology CSV will be downloaded and
            used to map GO terms to aspects (MFO/BPO/CCO).

        --goa-version TEXT
            Gene Ontology Annotation release version, e.g., '2023-12-04'.
            Downloads GOA files that provide functional annotations for proteins.
        
        --benchmark TEXT
            If set, resolves a single benchmark dataset (e.g., 'cafa5' or 'blast_knn') and uses its protein set for filtering.

        --disable-propagation
            If set, disables GO annotation propagation. By default, GO annotations are propagated using the GO ontology.
        
        --sifts
            If set, downloads SIFTS mappings for UniProt to PDB structures.

        --seq-sources TEXT
            Comma-separated sequence sources to include for GOA annotations filtering (e.g., 'current-swissprot,cafa5').
            Only provides annotations from these sources will be retained.

        --evidence-codes TEXT
            Comma-separated GO evidence codes to include (e.g., 'EXP,IDA,IPI'). Applies during UniProt parsing.

        --support-threshold INTEGER
            Minimum protein-level support for GO terms to be retained. Terms with support below this threshold will be pruned.

        --test-targets [annotated|superset]
            For CAFA benchmark datasets, controls whether the test split keeps only proteins
            with released labels or the full inference superset. For CAFA5/6, `annotated`
            currently remains train-only until test annotations are released. Default: annotated.

        --protein-ids-file PATH
            File with accessions for large sets.
            - TXT: one accession per line (lines starting with '#' are ignored).
            - CSV: include a 'uid' column.

        --structure-source [pdb|afdb]
            If set, keep only structures from the chosen source. Omit for mixed or sequence-only datasets.

        --extract-pdb-chains
            If set, extract chain-level sequences for PDB entries during UniProt parsing.
            NOTE: This is only meaningful with PDB data.

        --download-structures
            If set (and not sequence-only), download structures referenced by the dataset to <output-dir>/benchmarks/<name>/.

        --structure-format [pdb|mmcif|cif|bcif]
            Structure format for PDB downloads. Default: 'pdb'.

        --max-workers INTEGER
            Parallel workers for structure downloads. Default: 8.

        --afdb-version INTEGER
            AlphaFold DB version hint (currently not passed through to download_structures; reserved for future use).

        --go-strategy [remove|replace|keep]
            Strategy for handling obsolete GO terms (default: remove):
            - remove: Remove obsolete terms from annotations (default)
            - replace: Replace with replaced_by term if available, else remove
            - keep: Keep obsolete terms as-is (aspect will be None)

        --output-format [json|parquet|hdf5|lmdb]
            Output format for the dataset file. Default: 'json'.
            - json: Human-readable nested JSON format
            - parquet: Efficient columnar format for large datasets
            - hdf5: Single-file binary format with fast sequential IO
            - lmdb: Key-value store optimized for scalable random reads
        
        --filter-cafa5
            If set, filters GOA annotations to only include proteins present in the CAFA5 training set and test super set.

    Examples:
        - Sequence-only dataset with experimental evidence codes (JSON format)
        profuse create-dataset --name exp_seq_only --uniprot-version 2024_04 --go-version 2024-11-03 --evidence-codes EXP,IDA,IPI

        - Sequence-only dataset saved as Parquet
        profuse create-dataset --name exp_seq_only --uniprot-version 2024_04 --go-version 2024-11-03 --evidence-codes EXP,IDA,IPI --output-format parquet

        - PDB-only structure dataset (downloads structures, JSON format)
        profuse create-dataset --name pdb_only --uniprot-version 2024_04 --structure-source pdb --download-structures

        - AlphaFold-only structure dataset (downloads structures, Parquet format)
        profuse create-dataset --name afdb_only --uniprot-version 2024_04 --structure-source afdb --download-structures --output-format parquet

        - Full dataset with GO mapping, structure download, chain extraction (Parquet format)
        profuse create-dataset --name full_set --uniprot-version 2024_04 --go-version 2024-11-03 --evidence-codes EXP,IDA,IPI --download-structures --extract-pdb-chains --output-format parquet

        - Create a dataset from current SwissProt with specific evidence codes (JSON format)
        profuse create-dataset --name swissprot_exp --goa-version 2016-06-08 --evidence-codes EXP,IDA --seq-sources current-swissprot
    """

    if not any([uniprot_version, goa_version, benchmark, evidence_codes, protein_ids_file, structure_source, extract_pdb_chains, download_structures]):
        click.echo(ctx.get_help())
        ctx.exit()

    root_path = Path(output_dir)
    output_path = root_path / "benchmarks" / name

    output_path.mkdir(parents=True, exist_ok=True)

    # Propagation is enabled by default unless --disable-propagation is set
    propagate_go = not disable_propagation

    from profuse.data.utils import _check_existing_filtered_dataset
    existing_dataset_path = _check_existing_filtered_dataset(
        root_path=root_path,
        use_sifts=sifts,
        uniprot_version=uniprot_version,
        go_version=go_version,
        goa_version=goa_version,
        benchmark=benchmark,
        evidence_codes=evidence_codes,
        seq_sources=seq_sources,
        support_threshold=support_threshold,
        test_targets=test_targets,
        structure_source=structure_source,
        structure_strategy=structure_strategy,
        extract_pdb_chains=extract_pdb_chains,
        download_structures=download_structures,
        propagate_go=propagate_go,
        go_strategy=go_strategy,    
        output_format=output_format
    )

    if existing_dataset_path:
        click.echo(f"Found existing dataset: {existing_dataset_path}")
        return existing_dataset_path

    click.echo(f"Creating dataset in {output_path}")

    sequence_only = structure_source is None and not extract_pdb_chains and not download_structures

    from profuse.data.dataset import ProteinDataset

    # Initialize dataset
    dataset = ProteinDataset()
    evidence_codes_list = None
    seq_sources_list: List[str] = []
    go_obo_path: Optional[Path] = None
    benchmark_go_obo_path: Optional[Path] = None
    if uniprot_version or protein_ids_file:
        click.echo("Step 1: Downloading and processing UniProt data...")

        from profuse.data.downloaders import UniProtDownloader

        uniprot_dir = root_path / "raw" / "uniprot" / f"release_{uniprot_version}"
        uniprot_downloader = UniProtDownloader(uniprot_dir)

        # Parse evidence codes
    
        if evidence_codes:
            evidence_codes_list = [code.strip() for code in evidence_codes.split(",")]

        def _read_ids_file(p: Path) -> list[str]:
            ids: list[str] = []
            if p.suffix.lower() == ".csv":
                import pandas as pd

                df = pd.read_csv(p)
                col = "uid" if "uid" in df.columns else None
                if not col:
                    raise click.UsageError(f"{p} is CSV but has no 'uid' column.")
                ids = [str(x).strip() for x in df[col].dropna().tolist()]
            else:
                with p.open() as f:
                    for line in f:
                        s = line.strip()
                        if not s or s.startswith("#"):
                            continue
                        ids.append(s)
            return ids

        # Parse protein IDs
        ids_from_file: list[str] = []
        if protein_ids_file:
            ids_from_file = _read_ids_file(protein_ids_file)

        if sifts:
            click.echo(f"Downloading SIFTS mappings for UniProt to PDB structures...")

            from profuse.data.downloaders import SIFTSDownloader
            sifts_dir = root_path / "raw" / "sifts"
            pdb_go_mapping = SIFTSDownloader(sifts_dir).sifts_mappings()
        else:
            pdb_go_mapping = None
        
        # Download UniProt data with structure filtering
        dataset = uniprot_downloader.download(
            version=uniprot_version,
            evidence_codes=evidence_codes_list,
            dataset_name=name,
            output_filename=f"uniprot_{uniprot_version}",
            extract_pdb_chains=extract_pdb_chains,
            structure_source=structure_source,
            structure_strategy=structure_strategy,
            pdb_go_mapping=pdb_go_mapping
        )[1]

        # If protein IDs are specified, filter the dataset
        if ids_from_file:
            before = len(dataset.records)
            dataset.filter_by_protein_ids(list(set(ids_from_file)), inplace=True)
            click.echo(f"  - Filtered by protein IDs: kept {len(dataset.records)}/{before} records")


        click.echo(f"Downloaded UniProt data to {uniprot_downloader.output_dir}")
        click.echo(f"Loaded {len(dataset.records.items())} protein records from UniProt")

    if goa_version:
        click.echo(f"Step 1: Downloading GOA data (version {goa_version})...")
        
        from profuse.data.downloaders import GOADownloader
        goa_dir = root_path / "raw" / "goa" / f"release_{goa_version}"
        goa_downloader = GOADownloader(goa_dir)
        
        evidence_codes_list = None
        if evidence_codes:
            evidence_codes_list = [code.strip().upper() for code in evidence_codes.split(',')]


        goa_csv_path = goa_downloader.download(version=goa_version, evidence_codes=evidence_codes_list)
        click.echo(f"Downloaded GOA data to {goa_csv_path}")
        
        goa_dataset: ProteinDataset = goa_downloader.parse_goa(goa_version=goa_version, evidence_codes=evidence_codes_list)
        
        if seq_sources:
            seq_sources_list = [src.strip().lower() for src in seq_sources.split(',')]

        if "current-swissprot" in seq_sources_list:
            click.echo("Processing current-swissprot sequence source...")
            
            # Check if current-swissprot FASTA is downloaded, if not download it
            current_fasta_dir = root_path / "raw" / "uniprot" / "current_fasta"
            fasta_path = current_fasta_dir / "uniprot_sprot.fasta"
            
            if not fasta_path.exists():
                click.echo("Current SwissProt FASTA not found, downloading...")
                from profuse.data.downloaders import UniProtCurrentFastaDownloader
                fasta_downloader = UniProtCurrentFastaDownloader(current_fasta_dir)
                fasta_path = fasta_downloader.download_and_extract(keep_compressed=True)
                click.echo(f"Downloaded current SwissProt FASTA to {fasta_path}")
            else:
                click.echo(f"Using existing current SwissProt FASTA: {fasta_path}")
            
            # Parse the FASTA and filter GOA annotations to create dataset
            current_swissprot_dataset = goa_downloader.filter_current_swissprot(
                goa_dataset=goa_dataset,
                fasta_path=fasta_path,
                goa_version=goa_version,
                evidence_codes=evidence_codes_list
            )
        
            dataset = current_swissprot_dataset
            click.echo(f"Created dataset from current-swissprot with {len(dataset.records)} proteins and {sum(len(r.go_annotations) for r in dataset.records.values())} GO annotations")

        if "cafa5" in seq_sources_list:
            click.echo("Processing cafa5 sequence source...")

            # Check if CAFA5 dataset is downloaded, if not download it
            cafa5_dir = root_path / "benchmarks" / "cafa5"
            
            # Check if CAFA5 data exists
            if not cafa5_dir.exists() or not any(cafa5_dir.iterdir()):
                click.echo("CAFA5 dataset not found, downloading...")
                from profuse.data.benchmarks.downloader import BenchmarkDownloader
                benchmark_dir = root_path / "benchmarks"
                benchmark_downloader = BenchmarkDownloader(benchmark_dir / "cafa5")
                cafa5_path = benchmark_downloader.download("cafa5")
                click.echo(f"Downloaded CAFA5 dataset to {cafa5_path}")
            else:
                click.echo(f"Using existing CAFA5 dataset: {cafa5_dir}")
            
            # Parse the CAFA5 FASTA and filter GOA annotations to create dataset
            cafa5_fasta_path = cafa5_dir / "Train" / "train_sequences.fasta"
            cafa5_dataset = goa_downloader.filter_cafa5(
                goa_dataset=goa_dataset,
                cafa5_fasta_path=cafa5_fasta_path,
                goa_version=goa_version,
                evidence_codes=evidence_codes_list
            )
            
            # Merge with existing dataset if there is one
            if dataset and len(dataset.records) > 0:
                click.echo(f"Merging CAFA5 dataset ({len(cafa5_dataset.records)} proteins) with existing dataset ({len(dataset.records)} proteins)...")
                # Manual merge: add all records from cafa5_dataset to dataset
                for uid, record in cafa5_dataset.records.items():
                    if uid in dataset.records:
                        continue
                    else:
                        dataset.add_record(record)
                click.echo(f"Merged dataset now has {len(dataset.records)} proteins and {sum(len(r.go_annotations) for r in dataset.records.values())} GO annotations")
            else:
                dataset = cafa5_dataset
                click.echo(f"Created dataset from cafa5 with {len(dataset.records)} proteins and {sum(len(r.go_annotations) for r in dataset.records.values())} GO annotations")

        if len(dataset.records) > 0:
            missing_proteins = None
            
            if filter_cafa5:
                from profuse.data.io.cafa import filter_to_cafa5_proteins
                
                # Check if CAFA5 data exists
                cafa5_train_path = root_path / "benchmarks" / "cafa5" / "Train" / "train_sequences.fasta"
                cafa5_test_path = root_path / "benchmarks" / "cafa5" / "Test(Targets)" / "testsuperset.fasta"
                
                if not cafa5_train_path.exists() or not cafa5_test_path.exists():
                    click.echo("CAFA5 data not found, downloading...")
                    from profuse.data.benchmarks.downloader import BenchmarkDownloader
                    benchmark_dir = root_path / "benchmarks"
                    benchmark_downloader = BenchmarkDownloader(benchmark_dir / "cafa5")
                    cafa5_path = benchmark_downloader.download("cafa5")
                    click.echo(f"Downloaded CAFA5 dataset to {cafa5_path}")
                
                click.echo("Filtering dataset to only include proteins present in the CAFA5 training set and test super set...")
                before = len(dataset.records)
                filtering_set = filter_to_cafa5_proteins(
                    cafa5_train_path,
                    cafa5_test_path
                )
                click.echo(f"  - CAFA5 contains {len(filtering_set)} unique proteins")
                dataset.filter_by_protein_ids(filtering_set, inplace=True)
                after = len(dataset.records)
                click.echo(f"  - Filtered dataset: kept {after}/{before} records ({after/before*100:.1f}%)")

                missing_proteins = goa_dataset.records.keys() - dataset.records.keys()
                click.echo(f"  - Initially missing proteins from GOA: {len(missing_proteins)}")
                missing_proteins = missing_proteins & filtering_set
                click.echo(f"  - Missing proteins after CAFA5 filtering: {len(missing_proteins)}")

            if not filter_cafa5:
                missing_proteins = goa_dataset.records.keys() - dataset.records.keys()
                click.echo(f"  - GOA dataset has {len(goa_dataset.records)} proteins, current dataset has {len(dataset.records)} proteins, missing {len(missing_proteins)} proteins from GOA")
        
            if missing_proteins:
                from profuse.data.downloaders import UniProtRestAPIDownloader
                rest_downloader = UniProtRestAPIDownloader()
                updated_records = rest_downloader.get_sequences_with_records(
                    protein_ids=missing_proteins,
                    goa_dataset=goa_dataset,
                    max_workers=max_workers
                )
                
                # Add all successful downloads to the dataset
                for record in updated_records:
                    dataset.add_record(record)
                
                click.echo(f"  - Successfully added {len(updated_records)} missing proteins with sequences from UniProt REST API")
                click.echo(f"  - After adding missing proteins, dataset now has {len(dataset.records)} proteins and {sum(len(r.go_annotations) for r in dataset.records.values())} GO annotations")
                click.echo(f"  - Now missing proteins: {len(goa_dataset.records.keys() - dataset.records.keys())}")


        # If no dataset was created from sequence sources, use the GOA dataset
        if dataset and len(dataset.records) == 0:
            dataset = goa_dataset
            click.echo(f"No sequence-source specific dataset created, using GOA dataset with {len(dataset.records)} proteins")

    if sifts: 
        click.echo(f"Step 1: Downloading SIFTS mappings...")
        
        from profuse.data.downloaders import SIFTSDownloader
        sifts_dir = root_path / "raw" / "sifts"
        sifts_downloader = SIFTSDownloader(sifts_dir)
        click.echo(f"SIFTS downloader initialized at {sifts_dir}")
        sifts_mappings_path, sifts_dataset = sifts_downloader.download(
            evidence_codes=evidence_codes_list,
            output_filename="sifts_pdb_chain_go"
        )
        click.echo(f"Created dataset with SIFTS mappings at {sifts_mappings_path}")
        click.echo(f"  - SIFTS dataset contains {len(sifts_dataset.records)} PDB chain records")
   
    if go_version:
        click.echo("Step 2: Downloading GO data...")

        from profuse.data.downloaders import GODownloader

        go_dir = root_path / "raw" / "go"
        go_downloader = GODownloader(go_dir)

        go_obo_path = go_downloader.download(go_version)
        click.echo(f"Downloaded GO data to {go_obo_path}")

    if benchmark: 
        click.echo("Step 1: Resolving benchmark dataset...")

        from profuse.data.benchmarks.registry import benchmark_registry
        from profuse.data.dataset_manager import ProteinDatasetManager

        benchmark_list = [name.strip().lower() for name in benchmark.split(',') if name.strip()]
        if len(benchmark_list) != 1:
            raise click.BadParameter(
                "Only a single benchmark is supported for create-dataset."
            )

        benchmark_name = benchmark_list[0]
        if benchmark_name not in benchmark_registry.names():
            raise click.BadParameter(f"Invalid benchmark: {benchmark_name}. Valid options: {', '.join(benchmark_registry.names())}")

        click.echo(f"Resolving {benchmark_name} dataset...")
        benchmark_dir = root_path / "benchmarks" / benchmark_name
        mgr = ProteinDatasetManager(
            source=benchmark_dir,
            dataset_name=benchmark_name,
            transform_labels=False,
            download_if_missing=True,
            test_targets=test_targets,
        )
        mgr.ensure_ready()
        benchmark_path = mgr.root if mgr.root is not None else benchmark_dir
        click.echo(f"Using {benchmark_name} data from {benchmark_path}")

        local_go_obo_path = benchmark_path / "go.obo" if (benchmark_path / "go.obo").exists() else None
        if local_go_obo_path is None:
            local_go_obo_path = benchmark_path / "go-basic.obo" if (benchmark_path / "go-basic.obo").exists() else None
        if benchmark_go_obo_path is None and local_go_obo_path is not None:
            benchmark_go_obo_path = local_go_obo_path

        dataset = mgr.dataset

        if go_obo_path is None and benchmark_go_obo_path is not None:
            go_obo_path = benchmark_go_obo_path
        if go_obo_path is not None:
            click.echo(f"Found GO OBO file for benchmark at {go_obo_path}")

        click.echo(f"Loaded {benchmark_name} dataset with {len(dataset.records)} proteins")

    if go_obo_path and dataset.records:
        click.echo("Step 2.5: Mapping GO terms to aspects...")

        if go_obo_path:
            if not go_obo_path.exists():
                raise click.UsageError(f"GO OBO file not found at {go_obo_path}")
            from profuse.data.goontology import GOOntology

            # Determine if we need obsolete term tracking based on strategy
            load_obsolete = go_strategy is not None

            # Load ontology with appropriate obsolete tracking setting
            go_ontology = GOOntology()
            go_ontology.load(obo_file=go_obo_path, load_obsolete=load_obsolete)

            # Track unique GO terms before and after
            unique_before = len(dataset.get_go_terms())
            click.echo(f"  - Unique GO terms before: {unique_before}")

            # Handle obsolete terms if strategy is provided
            if go_strategy and load_obsolete:
                
                # Handle obsolete terms first
                click.echo(f"  - Handling obsolete GO terms (strategy: {go_strategy})...")
                dataset, obsolete_stats = dataset.manage_obsolete_terms(
                    go_ontology=go_ontology,
                    strategy=go_strategy,
                    inplace=True
                )
                click.echo(f"  - Obsolete terms found: {obsolete_stats['obsolete_found']}")
                
                if go_strategy == "remove":
                    click.echo(f"  - Obsolete terms removed (total annotations): {obsolete_stats['obsolete_removed']}")
                elif go_strategy == "replace":
                    click.echo(f"  - Obsolete terms replaced: {obsolete_stats['obsolete_replaced']}")
                    click.echo(f"  - Obsolete terms removed (no replacement): {obsolete_stats['obsolete_removed']}")
                elif go_strategy == "keep":
                    click.echo(f"  - Obsolete terms kept: {obsolete_stats['obsolete_kept']}")

                click.echo(f"  - Duplicates merged: {obsolete_stats['duplicates_merged']}")

            if propagate_go:
                click.echo("  - Propagating GO annotations using the GO ontology...")
                dataset, stats_prop = dataset.propagate_go_annotations(go_ontology, inplace=True)
                click.echo(f"  - Updated {stats_prop['aspect_updates']} annotations with corrected aspects")
                click.echo(f"  - Propagated {sum(len(r.go_annotations) for r in dataset.records.values())} new GO annotations")
            else:
                click.echo("  - Mapping GO annotations to aspects without propagation...")
                dataset, stats_map = dataset.align_go_aspects(go_ontology, inplace=True)
                click.echo(f"  - Updated {stats_map['aspect_updates']} annotations with corrected aspects")

            unique_final = len(dataset.get_go_terms())
            click.echo(f"  - Unique GO terms after aspect mapping: {unique_final}")
            click.echo(f"  - Net change in unique terms: {unique_final - unique_before}")

        else:
            click.echo(f"  - Warning: GO file not found at {go_obo_path}, skipping GO aspect mapping.")

    if support_threshold is not None and dataset.records:
        click.echo(f"Step 2.6: Pruning low-support GO terms (protein-level support ≥ {support_threshold})...")
        dataset, stats_prune = dataset.prune_go_terms_by_support(
            min_support=support_threshold,
            inplace=True,
        )
        click.echo(f"  - Removed {stats_prune['removed_terms']} terms; kept {stats_prune['kept_terms']} terms")

        remaining_support = dataset.compute_go_support()
        violations = [
            (aspect, go_id, count)
            for aspect, counts in remaining_support.items()
            for go_id, count in counts.items()
            if count < support_threshold
        ]
        if violations:
            sample = ", ".join(
                f"{aspect}:{go_id}={count}"
                for aspect, go_id, count in violations[:5]
            )
            raise click.ClickException(
                "Support-threshold pruning verification failed; remaining GO terms were found "
                f"below {support_threshold}. Sample: {sample}"
            )
        click.echo("  - Verified all remaining GO terms meet the support threshold.")


    if not sequence_only and dataset.records:
        click.echo("Step 3: Applying dataset curation steps...")

        # Select best structure for each protein (if structures exist)
        if any(rec.structures for rec in dataset.records.values()):
            click.echo("  - Selecting best structures...")
            dataset.filter_best_structures()

        # Eliminate redundancy in the dataset
        click.echo("  - Eliminating redundant sequences...")
        dataset.filter_redundant_sequences(threshold=0.95)

        # Transfer annotations from UniProt if PDB chains are extracted
        if extract_pdb_chains:
            click.echo("  - Transferring annotations from UniProt...")
            dataset.filter_annotations_from_uniprot()

    if download_structures and not sequence_only and dataset.records:
        click.echo("Step 4: Downloading protein structures...")
        dataset.download_structures(
            output_path=output_path, format=structure_format, max_workers=max_workers
        )
        click.echo(f"Downloaded structures to {output_path}")

    click.echo("Step 5: Saving dataset...")
    import json

    # Save dataset in the requested format
    if output_format == 'parquet':
        dataset_path = output_path / "dataset.parquet"
        dataset.save_parquet(dataset_path)
        click.echo(f"  - Dataset file (Parquet): {dataset_path}")
    elif output_format == "hdf5":
        dataset_path = output_path / "dataset.h5"
        dataset.save(dataset_path, fmt="hdf5")
        click.echo(f"  - Dataset file (HDF5): {dataset_path}")
    elif output_format == "lmdb":
        dataset_path = output_path / "dataset.lmdb"
        dataset.save(dataset_path, fmt="lmdb")
        click.echo(f"  - Dataset file (LMDB): {dataset_path}")
    else:  # json
        dataset_path = output_path / "dataset.json"
        dataset.save(dataset_path, fmt="json")
        click.echo(f"  - Dataset file (JSON): {dataset_path}")

    metadata_path = output_path / "metadata.json"

    if go_obo_path is not None and go_obo_path.exists():
        for target_name in ("go.obo", "go-basic.obo"):
            target_path = output_path / target_name
            try:
                if target_path.resolve() == go_obo_path.resolve():
                    continue
            except FileNotFoundError:
                pass
            shutil.copy2(go_obo_path, target_path)

    # Comprehensive metadata including all CLI options
    metadata = {
        "total_proteins": len(dataset.records),
        "total_annotations": sum(len(rec.go_annotations) for rec in dataset.records.values()),
        "total_structures": sum(len(rec.structures) for rec in dataset.records.values()),
        
        # Data source versions
        "uniprot_version": uniprot_version,
        "go_version": go_version,
        "goa_version": goa_version,
        "benchmark": [name.strip().lower() for name in benchmark.split(",") if name.strip()] if benchmark else None,
        
        # Filtering options
        "evidence_codes": evidence_codes_list,
        "protein_ids_file": str(protein_ids_file) if protein_ids_file else None,
        "seq_sources": seq_sources_list if seq_sources else None,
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
        
        # SIFTS usage
        "sifts_used": sifts,
        
        # Dataset characteristics
        "sequence_only": sequence_only,
        "output_format": output_format,  # Added output format to metadata
    }

    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    # Save summary statistics
    stats_path = output_path / "statistics.txt"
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
            # Count by structure source
            pdb_count = sum(1 for rec in dataset.records.values()
                           for struct in rec.structures.values() if struct.source == "pdb")
            afdb_count = sum(1 for rec in dataset.records.values()
                            for struct in rec.structures.values() if struct.source == "afdb")
            f.write(f"PDB structures: {pdb_count}\n")
            f.write(f"AlphaFold structures: {afdb_count}\n")
        else:
            f.write("Sequence-only dataset (no structures)\n")

        # Count by GO aspect
        aspects = {"MFO": 0, "BPO": 0, "CCO": 0}
        for rec in dataset.records.values():
            for ann in rec.go_annotations:
                if ann.aspect in aspects:
                    aspects[ann.aspect] += 1

        f.write(f"Molecular Function annotations: {aspects['MFO']}\n")
        f.write(f"Biological Process annotations: {aspects['BPO']}\n")
        f.write(f"Cellular Component annotations: {aspects['CCO']}\n")

    click.echo(f"Dataset created successfully!")
    click.echo(f"  - Dataset file: {dataset_path}")
    click.echo(f"  - Format: {output_format.upper()}")
    click.echo(f"  - Metadata: {metadata_path}")
    click.echo(f"  - Statistics: {stats_path}")
    click.echo(f"  - Total proteins: {len(dataset.records)}")
    if sequence_only:
        click.echo(f"  - Mode: Sequence-only dataset")
    elif structure_source:
        click.echo(f"  - Mode: {structure_source.upper()} structure dataset")
    else:
        click.echo(f"  - Mode: Mixed structure dataset")


@cli.command()
@click.argument("split_type")
@click.option(
    "--dataset", required=True, help="Dataset name, dataset should be under ./data/benchmarks"
)
@click.option(
    "--dataset-2",
    "dataset2",
    help="Second-release dataset name (required for temporal split)",
)
@click.option('--dataset-3', "dataset3",
              help="Third-release dataset name (reserved for 3-way temporal split)",
)
@click.option(
    "--dataset-similarity",
    "dataset_similarity",
    help="Reference dataset used for subset-only sequence/structural similarity splits.",
)
@click.option(
    "--dataset-partition",
    type=click.Choice(["train", "val", "test"]),
    help="Optional partition to select from --dataset when it already contains split metadata.",
)
@click.option(
    "--dataset-similarity-partition",
    type=click.Choice(["train", "val", "test"]),
    help="Optional partition to select from --dataset-similarity, or from --dataset when the reference dataset is omitted.",
)
@click.option(
    "--preserve-test/--no-preserve-test",
    default=False,
    help="For random and similarity splits on already-partitioned datasets, keep the existing test partition unchanged and split only the existing train partition into new train/val partitions.",
)
@click.option('--output',  "output_path",  help='Output split path')
@click.option('--test-ratio', default=0.1, type=float, help='Test ratio')
@click.option('--val-ratio', default=0.1, type=float, help='Validation ratio')
@click.option('--seed', default=42, type=int, help='Random seed')
@click.option('--thresholds', default="0.4,0.5,0.7,0.95", type=str,
               help='Similarity thresholds for sequence/structure splits (protein CD-HIT supports 0.4–1.0)')
@click.option('--species', help='Species for species split')
@click.option('--test-species', help='Test species for species split')
@click.option('--structures-dir', type=click.Path(path_type=Path, exists=True, file_okay=False, readable=True),
              help='Directory with structures (required for structural similarity split)')
@click.option(
    '--foldseek-metric',
    type=click.Choice(['pident', 'tm_score']),
    default='pident',
    show_default=True,
    help='Structural similarity metric for Foldseek: pident (sequence identity) or tm_score (TM-score).',
)
def create_split(
    split_type: str,
    dataset: str,
    output_path: Optional[str],
    test_ratio: float,
    val_ratio: float,
    seed: int,
    species: Optional[str],
    test_species: Optional[str],
    thresholds: str,
    dataset2: Optional[str] = None,
    dataset3: Optional[str] = None,
    dataset_similarity: Optional[str] = None,
    dataset_partition: Optional[str] = None,
    dataset_similarity_partition: Optional[str] = None,
    preserve_test: bool = False,
    structures_dir: Optional[str] = None,
    foldseek_metric: str = 'pident'
) -> None:
    """
    Create dataset splits based on specified criteria.

    Parameters:
        split_type (argument)
            One of:
            - random                 : random train/val/test split
            - sequence_similarity    : split using sequence identity thresholds (e.g., 0.3, 0.4, 0.7, 0.95)
            - structural_similarity  : split using structure similarity thresholds (requires Foldseek and structures)
            - temporal               : split by time using two dataset releases (needs --dataset-2)
            - species                : split by species (needs --species, optional --test-species)

        --dataset TEXT (required)
            Name of the dataset folder under <data_root>/benchmarks/ that contains dataset.json.

        --dataset-2 TEXT
            Name of the second dataset folder under <data_root>/benchmarks/ (required for temporal split).

        --dataset-similarity TEXT
            Reference dataset used to compute similarity against for subset-only
            sequence_similarity or structural_similarity runs.

        --dataset-partition [train|val|test]
            Optional partition of --dataset when the source dataset already contains split metadata.

        --dataset-similarity-partition [train|val|test]
            Optional partition of --dataset-similarity, or of --dataset when
            --dataset-similarity is omitted.

        --preserve-test / --no-preserve-test
            For random splits on datasets that already expose split metadata,
            keep the existing test partition unchanged and split the current
            train partition into new train/val partitions.

        --output PATH
            Output directory for the split. Defaults to <data_root>/benchmarks/<dataset>/<split_type>_split.

        --test-ratio FLOAT
            Fraction of samples for the test set. Default: 0.1.

        --val-ratio FLOAT
            Fraction of samples for the validation set. Default: 0.1.

        --seed INTEGER
            Random seed. Default: 42.

        --thresholds COMMA_SEPARATED_STRING
            Similarity thresholds for the sequence or structure similarity splits.
            You can pass multiple comma-separated values, e.g.:
            --thresholds 0.4,0.5,0.6
            Default: 0.4,0.5,0.7,0.95
            0.4 is the minimum for protein CD-HIT, and 1.0 is the maximum.

        --species TEXT
            Species name (or taxon) for the species split (train/val source).

        --test-species TEXT
            Species name (or taxon) for the species split (test target).

        Notes:
            - structural_similarity: requires Foldseek installed and accessible (and structures present).
            - temporal: requires --dataset-2, which should be another dataset folder with its own dataset.json.

    Examples:
        - Random split (uses defaults: 10% test, 10% val)
        profuse create-split random --dataset exp_seq_only
        # NOT IMPLEMENTED

        - Random split that preserves the existing test partition
        profuse create-split random --dataset cafa3_s50 --preserve-test --output data/benchmarks/cafa3_s50_random

        - Sequence-similarity split with custom thresholds
        profuse create-split sequence_similarity --dataset exp_seq_only --thresholds 0.6,0.5,0.9

        - Sequence subsets for an existing benchmark test split against train
        profuse create-split sequence_similarity --dataset cafa3 --dataset-partition test --dataset-similarity-partition train

        - Structural-similarity split (requires structures + Foldseek)
        profuse create-split structural_similarity --dataset pdb_only --thresholds 0.6,0.5,0.9
        # NOT IMPLEMENTED

        - Temporal split between two releases
        profuse create-split temporal --dataset exp_seq_only --dataset-2 exp_seq_only_next

        - Species split (train on one species, test on another)
        profuse create-split species --dataset exp_seq_only --species "..." --test-species "..."
        If --test-species is omitted, all non-source species are used as test.
    """


    from profuse.data.split import (
        RunnerConfig,
        run_split_from_paths,
        RandomSplit,
        SpeciesSplit,
        TemporalSplit,
        ThreeWayTemporalSplit,
        SequenceSimilaritySplit,
        StructuralSimilaritySplit,
        TemporalSimilarityStratifiedSplit,
    )
    from profuse.models.baselines.foldseek import FoldseekBaseline
    from pathlib import Path

    def _resolve_cli_dataset_ref(ref: Optional[str]) -> Optional[str]:
        if not ref:
            return None
        expanded = Path(ref).expanduser()
        if expanded.exists():
            return str(expanded)
        if benchmark_registry.has(ref):
            return ref
        if any(token in ref for token in ("/", "~")) or ref.endswith((".json", ".parquet", ".h5", ".hdf5", ".lmdb")):
            return str(expanded)
        return str(_get_data_root() / "benchmarks" / ref)

    root_path = _get_data_root() / "benchmarks" / dataset
    if output_path is None:
        output_dir = root_path / f"{split_type}_split"
    else:
        output_dir = Path(output_path)

    processed_thresholds = [float(t.strip()) for t in thresholds.split(",") if t.strip()]
    if not processed_thresholds:
        raise click.BadParameter("No thresholds provided.", param_hint="--thresholds")

    if split_type in ("sequence_similarity",):
        for t in processed_thresholds:
            normalized = t / 100.0 if t > 1.0 else t
            if normalized < 0.4 or normalized > 1.0:
                raise click.BadParameter(
                    "For proteins, thresholds must be in [0.4, 1.0] or [40, 100].",
                    param_hint="--thresholds",
                )

    from profuse.data.benchmarks.registry import benchmark_registry

    resolved_dataset = _resolve_cli_dataset_ref(dataset)
    resolved_dataset2 = _resolve_cli_dataset_ref(dataset2)
    resolved_dataset3 = _resolve_cli_dataset_ref(dataset3)
    resolved_similarity_dataset = _resolve_cli_dataset_ref(dataset_similarity)
    if resolved_similarity_dataset is None and dataset_similarity_partition:
        resolved_similarity_dataset = resolved_dataset

    effective_dataset_partition = dataset_partition
    effective_test_ratio = test_ratio
    if preserve_test:
        if split_type not in {"random", "sequence_similarity", "structural_similarity"}:
            raise click.BadParameter(
                "--preserve-test is currently only supported for random, sequence_similarity, and structural_similarity splits.",
                param_hint="--preserve-test",
            )
        if dataset_partition not in (None, "train"):
            raise click.BadParameter(
                "--preserve-test requires --dataset-partition train (or omitting --dataset-partition).",
                param_hint="--dataset-partition",
            )
        if dataset_similarity or dataset_similarity_partition:
            raise click.BadParameter(
                "--preserve-test cannot be combined with --dataset-similarity or "
                "--dataset-similarity-partition because the preserved test split is "
                "automatically subsetted against the generated train split.",
                param_hint="--preserve-test",
            )
        effective_dataset_partition = "train"
        effective_test_ratio = 0.0
        resolved_similarity_dataset = None
        dataset_similarity_partition = None

    # Build runner config (loads datasets, writes artifacts)
    runner_cfg = RunnerConfig(
        dataset=resolved_dataset,
        dataset_t1=resolved_dataset2,
        dataset_t2=resolved_dataset3,
        dataset_similarity=resolved_similarity_dataset,
        dataset_partition=effective_dataset_partition,
        dataset_similarity_partition=dataset_similarity_partition,
        preserve_test=preserve_test,
        output_path=str(output_dir),
        structures_dir=str(structures_dir) if structures_dir is not None else None,
        protein_ids=True,
        annotations=True,
        annotation_format="cafa5",
        sequences=True,
        go_obo_path=None,                # or expose a CLI flag for this
        support_threshold=None,           # or expose a CLI flag for this
    )
    # Strategy selection
    if split_type == "random":
        strategy = RandomSplit(test_ratio=effective_test_ratio, val_ratio=val_ratio, seed=seed)

    elif split_type == "species":
        if not species:
            raise click.BadParameter("You must supply --species for species split.", param_hint="--species")
        strategy = SpeciesSplit(
            species=species,
            test_species=test_species,
            test_ratio=test_ratio,
            val_ratio=val_ratio,
            seed=seed,
        )

    elif split_type == "sequence_similarity":
        strategy = SequenceSimilaritySplit(
            thresholds=processed_thresholds,
            test_ratio=effective_test_ratio,
            val_ratio=val_ratio,
            seed=seed,
        )

    elif split_type == "structural_similarity":
        if structures_dir is None:
            raise click.BadParameter("You must supply --structures-dir for structural_similarity.", param_hint="--structures-dir")

        # auto-detect common structure file suffix in provided structures_dir
        structures_path = Path(structures_dir)
        preferred_exts = [".cif", ".mmcif", ".pdb", ".bcif"]
        detected_suffix = None
        for ext in preferred_exts:
            try:
                if any(structures_path.rglob(f"*{ext}")):
                    detected_suffix = ext
                    break
            except Exception:
                # ignore permission / IO issues during detection
                pass
        if detected_suffix is None:
            detected_suffix = ".cif"  # fallback
            click.echo(f"Warning: could not detect structure file extension in {structures_dir}, defaulting to {detected_suffix}")
        else:
            click.echo(f"Detected structure file extension: {detected_suffix}")

        # You can wire this from your config system; here we construct a baseline minimally.
        foldseek = FoldseekBaseline(
            work_dir=str(output_dir / "foldseek_work"),
            similarity_metric=foldseek_metric,
        )
        strategy = StructuralSimilaritySplit(
            thresholds=processed_thresholds,
            foldseek=foldseek,
            query_suffix=detected_suffix,
            test_ratio=effective_test_ratio,
            val_ratio=val_ratio,
            seed=seed,
        )

    elif split_type == "temporal":
        if dataset2 is None:
            raise click.BadParameter("You must supply --dataset-2 for temporal.", param_hint="--dataset-2")

        if dataset3 is not None:
            strategy = ThreeWayTemporalSplit(seed=seed, val_ratio=val_ratio, test_ratio=0.0)
        else:
            strategy = TemporalSplit(val_ratio=val_ratio, seed=seed, test_ratio=0.0)

    elif split_type == "temporal_similarity_stratified":
        # Example: temporal split + similarity buckets
        if dataset2 is None:
            raise click.BadParameter("You must supply --dataset-2 for temporal_similarity_stratified.", param_hint="--dataset-2")
        if structures_dir is None:
            raise click.BadParameter("You must supply --structures-dir for temporal_similarity_stratified.", param_hint="--structures-dir")

        strategy = TemporalSimilarityStratifiedSplit(
            seq_thr=50.0,
            struct_thr=0.5,
            val_ratio=val_ratio,
            seed=seed,
            num_workers=8,
            query_suffix=".cif",
            work_dir=str(output_dir / "split_work"),
            foldseek_kwargs={"similarity_metric": foldseek_metric},
        )

    else:
        raise click.BadParameter(
            f"Unknown split_type: {split_type}. "
            "Expected one of: random, species, sequence_similarity, structural_similarity, temporal, temporal_similarity_stratified."
        )

    _ensure_split_backend_available(split_type)

    # Run & save
    run_split_from_paths(strategy, runner_cfg)
    click.echo(f"Split saved to: {output_dir}")

@cli.command()
@click.argument("baseline_type", type=click.Choice(["naive", "blast", "diamond", "mmseqs2"]))
@click.option(
    "--dataset",
    "dataset_path",
    required=True,
    help="Path to dataset (JSON/pickle/CAFA5 directory or benchmark root)",
)
@click.option(
    "--dataset-format",
    type=click.Choice(["cafa5", "pdbch", "json"]),
    help="Dataset format when using ProteinDatasetManager. "
         "If omitted, will be inferred from --dataset (dir→cafa5, .json→json). "
         "Ignored for pickle input.",
)
@click.option(
    "--dataset-name",
    help="Optional benchmark dataset name (for BenchmarkDownloader / registry loaders). "
         "If given and --dataset does not exist, can be auto-downloaded with "
         "--download-if-missing.",
)
@click.option(
    "--download-if-missing/--no-download-if-missing",
    default=False,
    show_default=True,
    help="Download benchmark dataset if not present locally (requires --dataset-name).",
)
@click.option(
    "--report-stats/--no-report-stats",
    default=True,
    show_default=True,
    help="Whether to log dataset statistics after loading.",
)
@click.option(
    "--output",
    "-o",
    "output_path",
    required=True,
    help="Output directory for trained model artifacts and predictions",
)
@click.option(
    "--aspect",
    type=click.Choice(["MFO", "BPO", "CCO"]),
    default="MFO",
    show_default=True,
    help="GO aspect to predict (Molecular Function, Biological Process, or Cellular Component)",
)
@click.option(
    "--scoring-scheme",
    type=click.Choice(["best_hit", "s1_bitscore", "s2_bitscore_identity"]),
    default="best_hit",
    help="GO term transfer method",
)
@click.option("--k", default=5, type=int, help="Number of top hits to consider")
@click.option("--e-value", default=1e-3, type=float, help="E-value threshold (for BLAST/DIAMOND)")
@click.option(
    "--sensitivity",
    type=click.Choice(
        [
            "fast",
            "mid-sensitive",
            "sensitive",
            "more-sensitive",
            "very-sensitive",
            "ultra-sensitive",
        ]
    ),
    default="sensitive",
    help="Sensitivity mode (for DIAMOND/MMSeqs2)",
)
@click.option("--blast-exe", default="blastp", help="BLAST executable name")
@click.option("--diamond-exe", default="diamond", help="DIAMOND executable name")
@click.option("--mmseqs-exe", default="mmseqs", help="MMSeqs2 executable name")
@click.option("--random-seed", default=42, type=int, help="Random seed for reproducibility")
def train_baseline(
    baseline_type: str,
    dataset_path: str,
    dataset_format: str,
    dataset_name: str,
    download_if_missing: bool,
    report_stats: bool,
    output_path: str,
    aspect: str,
    scoring_scheme: str,
    k: int,
    e_value: float,
    sensitivity: str,
    blast_exe: str,
    diamond_exe: str,
    mmseqs_exe: str,
    random_seed: int,
):
    """
    Train and evaluate baseline protein function prediction models.

    Uses ProteinDatasetManager for CAFA5/PDBch/JSON datasets, and falls back to
    manual loading for pickle datasets.

    - If the dataset has 'split' metadata (train/val/test), that is used.
    - Otherwise, a train/test split (10%) is created from the loaded data.

    The command trains one of the baselines (naive, blast, diamond, mmseqs2)
    and generates GO-term predictions with scores for proteins from the test split,
    saving them to CSV.

    Parameters:
        baseline_type (argument)
            One of: naive, blast, diamond, mmseqs2

        --dataset TEXT (required)
            Path to dataset file (JSON/pickle) or directory (CAFA5/PDBch format)

        --dataset-format [cafa5|pdbch|json]
            Dataset format. If omitted, inferred from path (dir→cafa5, .json→json)

        --dataset-name TEXT
            Optional benchmark dataset name for auto-download with --download-if-missing

        --download-if-missing / --no-download-if-missing
            Download benchmark dataset if not present locally (default: False)

        --report-stats / --no-report-stats
            Whether to log dataset statistics after loading (default: True)

        --output / -o TEXT (required)
            Output directory for trained model artifacts and predictions

        --aspect [MFO|BPO|CCO]
            GO aspect to predict (default: MFO)

        --scoring-scheme [best_hit|s1_bitscore|s2_bitscore_identity]
            GO term transfer method (default: best_hit)

        --k INTEGER
            Number of top hits to consider (default: 5)

        --e-value FLOAT
            E-value threshold for BLAST/DIAMOND (default: 0.001)

        --sensitivity [fast|mid-sensitive|sensitive|more-sensitive|very-sensitive|ultra-sensitive]
            Sensitivity mode for DIAMOND/MMSeqs2 (default: sensitive)

        --blast-exe TEXT
            BLAST executable name (default: blastp)

        --diamond-exe TEXT
            DIAMOND executable name (default: diamond)

        --mmseqs-exe TEXT
            MMSeqs2 executable name (default: mmseqs)

        --random-seed INTEGER
            Random seed for reproducibility (default: 42)

    Examples:
        # Train naive baseline for Molecular Function prediction on CAFA5 dataset
        profuse train-baseline naive --dataset data/cafa5 --output results/naive/ --aspect MFO

        # Train BLAST baseline for Biological Process with custom parameters
        profuse train-baseline blast --dataset data/cafa5/dataset.json --output results/blast/ --aspect BPO --k 10 --e-value 1e-5

        # Train DIAMOND baseline for Cellular Component with high sensitivity
        profuse train-baseline diamond --dataset data/cafa5 --output results/diamond/ --aspect CCO --sensitivity very-sensitive
    """
    from pathlib import Path
    from profuse.data.dataset import ProteinDataset
    from profuse.data.dataset_manager import ProteinDatasetManager
    from profuse.models.baselines.factory import BaselineConfig
    from profuse.models.baselines.factory import create_baseline
    from sklearn.model_selection import train_test_split
    import pandas as pd
    from tqdm import tqdm

    # Convert output_path to Path object early
    output_path = Path(output_path)

    mgr = ProteinDatasetManager(
            source=str(dataset_path),
            format=dataset_format,
            aspect=aspect,
            dataset_name=dataset_name,
            download_if_missing=download_if_missing,
            transform_labels=False,   
            num_classes=None,
            report_stats=True,
        )
    mgr.ensure_ready()


    click.echo("Dataset loaded and ready.")

    train_dataset = ProteinDataset.from_records(mgr.get_split_records("train"))
    val_dataset = ProteinDataset.from_records(mgr.get_split_records("val"))
    test_dataset = ProteinDataset.from_records(mgr.get_split_records("test"))

    # Fallback logic for missing splits
    if test_dataset.get_total_proteins() == 0 and val_dataset.get_total_proteins() > 0:
        click.echo(
            "No test dataset available; using validation dataset for evaluation "
        )
        # Use current val as test; build a new val from combined train data
        test_dataset = val_dataset
    elif val_dataset.get_total_proteins() == 0:
        click.echo(
            "No validation dataset available; using train dataset for evaluation "
            "and applying random_split for a new test split."
        )
        # TODO: consider integrating splitting strategies.
        # Extract records list from the dataset
        all_records = list(train_dataset.records.values())
        train_records, test_records = train_test_split(
            all_records,
            test_size=0.1,
            random_state=random_seed,
        )
        train_dataset = ProteinDataset.from_records(train_records)
        test_dataset = ProteinDataset.from_records(test_records)

    click.echo(f"Train dataset size: {len(train_dataset.records)}")
    click.echo(f"Test dataset size: {len(test_dataset.records)}")

    baseline_cfg = BaselineConfig(
        baseline_type=baseline_type,
        scoring_scheme=scoring_scheme,
        k=k,
        max_predictions=-1,            # default; can be exposed as a CLI option later
        e_value=e_value,
        coverage_threshold=None,         # default; can be exposed too
        sensitivity=sensitivity,
        blast_exe=blast_exe,
        diamond_exe=diamond_exe,
        mmseqs_exe=mmseqs_exe,
        work_dir=str(output_path / "baseline_artifacts"),
        db_basename="database",
    )

    click.echo(f"Baseline config: {baseline_cfg.to_dict()}")
    model = create_baseline(baseline_cfg)

    click.echo(f"\nTraining {baseline_type} baseline...")
    model.train(train_dataset)
    click.echo("Training completed!")

    click.echo(
        f"Generating predictions for {len(test_dataset.records)} test proteins..."
    )

    predictions = model.evaluate_dataset(
        dataset=test_dataset,
        with_scores=True,
        num_workers=8,  # or 0/1 for sequential
    )

    df = pd.DataFrame(predictions, columns=["protein_id", "go_term_id", "score"])


    output_path.mkdir(parents=True, exist_ok=True)

    output_file = output_path / f"{baseline_cfg.baseline_type}_predictions.csv"
    df.to_csv(output_file, index=False)

    click.echo(
        f"Predictions saved to {output_file} (total {len(predictions)} rows for {len(test_dataset.records)} test proteins)"
    )

@cli.group()
def evaluate():
    """Evaluate protein function prediction models using external ground truth files.
    
    This command group provides evaluation functionality for protein function predictions.
    Use 'profuse evaluate' to evaluate against local ground truth files with explicit
    ontology and IA file specifications.
    
    For registered benchmark datasets, use 'profuse benchmark run' instead, which
    automatically handles bundled ontology and IA files.
    """
    pass



@cli.command()
@click.argument("ground_truth")
@click.argument("predictions", type=click.Path(exists=True))
@click.option("--go-obo", help="Path to custom GO OBO file (overrides --version)")
@click.option("--go-obo-version", help="GO OBO version (e.g., 2023-07-01)")
@click.option("--ia-file", help="Path to the Information Accretion (IA) file")
@click.option("--valid-rel", default="is_a, part_of", help="Valid relations for propagation (default: is_a, part_of)")
@click.option("--allow-orphans", type=bool, default=True, help="Allow orphan terms (default: True)")
@click.option("--max-terms", type=int, help="Maximum number of terms to evaluate")
@click.option("--propagate-mode", type=str, default="fill", help="Propagation mode (default: fill)")
@click.option("--th-step", type=float, default=0.001, help="Threshold step for CAFA metrics (default: 0.001)")
@click.option("--norm", type=str, default="cafa", help="Normalization method for CAFA metrics (default: cafa)")
@click.option("--n-cpu", type=int, default=0, help="Number of CPU cores to use (default: 0)")
@click.option("--exclude-generic", type=bool, default=False, help="Exclude generic terms (default: False)")
@click.option("--exclude-terms", type=str, help="Comma-separated list of GO terms to exclude from evaluation")
@click.option("--filter-by-predictions", type=bool, default=False, help="Filter ground truth to only proteins present in predictions (reduces memory but may bias metrics)")
@click.option("--threshold-split", type=click.Choice(["val", "test"]), default=None, help="Optional secondary split used to choose best taus with the same prediction file. Main evaluation stays on the primary split; rows at secondary-split taus are saved as metrics_best_tau_<split>.csv.")
@click.option("--save-dir", help="Path to save evaluation results")
@click.option("--term-filters", type=str, help="Create term-slice evaluations by property range. Format: 'property:min-max;property:min-max'. Supported properties: ic (Information Content; mapped to IA internally), depth, frequency. Example: 'ic:0-5;ic:5-max' or 'depth:0-3;depth:3-max'.")
@click.option("--plot", is_flag=True, help="Generate visualization plots after evaluation")
def evaluate(ground_truth: str, predictions: str, go_obo: str, go_obo_version: str, ia_file: str, valid_rel: str, allow_orphans: bool, max_terms: int, propagate_mode: str, th_step: float, norm: str, n_cpu: int, exclude_generic: bool, exclude_terms: str, filter_by_predictions: bool, threshold_split: Optional[str], save_dir: Optional[str], term_filters: Optional[str], plot: bool):

    """
    Evaluate protein function prediction models using external ground truth files.

    This command runs evaluations against local data. `profuse evaluate` requires
    explicit ontology input. Weighted metrics will use `--ia-file` when provided;
    otherwise ProFuSE will first look for bundled `IA.txt` / `IA_computed.txt`
    beside the ground truth and fall back to computing `IA_computed.txt`.

    GROUND_TRUTH: Path to ground truth file or dataset
        Supported formats:
        - TSV/CSV file: protein_id<TAB>go_term_id (one annotation per line)
        - dataset.json: ProteinDataset JSON file with go_annotations
        - Registered benchmark name: e.g., 'cafa5' (ground truth extracted from dataset)

    PREDICTIONS: Path to prediction file or directory containing prediction files
        Format: protein_id<TAB>go_term_id<TAB>confidence_score (one per line)

    Key options:
        --go-obo / --go-obo-version:
            Select ontology source explicitly.
        --ia-file:
            Optional IA file for weighted metrics. If omitted, ProFuSE will try a
            bundled IA file beside the ground truth and otherwise compute one.
        --threshold-split [val|test]:
            Run an additional pass on that split to determine best taus, then
            save main-split rows at those taus in `metrics_best_tau_<split>.csv`.
            Note: requires PID overlap between predictions and the threshold split.
        --term-filters:
            Build additional term-sliced evaluations.
            Format: 'property:min-max;property:min-max'
            Supported properties: `ic` (Information Content; mapped to IA internally),
            `depth`, `frequency`.
            Example: "ic:0-5;ic:5-max" or "depth:0-3;depth:3-max"
        --filter-by-predictions:
            Restrict GT proteins to those seen in predictions (lower memory, potential bias).
        --save-dir:
            Output directory for metrics and optional plots.

    Examples:
        # Basic evaluation with TSV ground truth file
        profuse evaluate ground_truth.tsv predictions.tsv

        # Evaluation with dataset.json as ground truth
        profuse evaluate data/benchmarks/cafa5/dataset.json predictions.tsv

        # Evaluation with custom GO OBO file
        profuse evaluate ground_truth.tsv predictions.tsv --go-obo custom-go.obo

        # Evaluation with GO version (auto-downloads if needed)
        profuse evaluate ground_truth.tsv predictions.tsv --go-obo-version 2024-01-01

        # `profuse evaluate` requires explicit GO input. Weighted metrics will prefer
        # --ia-file, then bundled IA beside the ground truth, then a computed fallback.

        # Evaluation with multiple prediction files in directory
        profuse evaluate ground_truth.tsv prediction_dir/ --save-dir results/

        # Custom evaluation parameters
        profuse evaluate ground_truth.tsv predictions.tsv \\
            --valid-rel "is_a,part_of,regulates" \\
            --propagate-mode max \\
            --th-step 0.01 \\
            --exclude-generic
            
        # Evaluation with term filtering by IC ranges
        profuse evaluate ground_truth.tsv predictions.tsv \\
            --term-filters "ic:0-5;ic:5-max" --save-dir results/
            
        # Evaluation with term filtering by depth ranges
        profuse evaluate ground_truth.tsv predictions.tsv \\
            --term-filters "depth:0-3;depth:3-max"
            
        # Evaluation with term filtering by frequency ranges  
        profuse evaluate ground_truth.tsv predictions.tsv \\
            --term-filters "frequency:0-100;frequency:100-max"
    """

    from profuse.evaluation import Evaluator, EvaluationValidator
    from profuse.evaluation.downloader import EvaluationDownloader

    _configure_profuse_logging()
    output_root = Path(save_dir) if save_dir else _default_eval_output_root(predictions)
    logger.info("Starting evaluation")
    logger.info(
        "Evaluation request: ground_truth=%s predictions=%s output=%s threshold_split=%s plot=%s",
        ground_truth,
        predictions,
        output_root,
        threshold_split or "none",
        plot,
    )

    # Validate parameters first
    EvaluationValidator.validate_evaluate_param(
        ground_truth=ground_truth,
        ia_file=ia_file,
        go_obo=go_obo,
        go_obo_version=go_obo_version,
        valid_rel=valid_rel,
        propagate_mode=propagate_mode,
        norm=norm,
        output_file=save_dir)

    # Validate and parse valid relations. Due to needing return implemented seperately
    valid_rel = EvaluationValidator.validate_relations(valid_rel)

    # Handle GO OBO file download if version is specified but no file provided

    resolved_go_obo = EvaluationDownloader.download_go_obo(
        go_obo=go_obo,
        go_obo_version=go_obo_version
    )
    resolved_ia_file = _resolve_evaluation_ia_file(
        ground_truth=ground_truth,
        go_obo_path=Path(resolved_go_obo),
        ia_file=ia_file,
        valid_rel=valid_rel,
        allow_orphans=allow_orphans,
        output_root=output_root,
    )
    logger.info(
        "Resolved evaluation resources: go_obo=%s ia_file=%s valid_rel=%s",
        resolved_go_obo,
        resolved_ia_file or "none",
        ",".join(valid_rel),
    )

    try:
        eval = Evaluator(
            obo_file=resolved_go_obo,
            predictions=predictions,
            ground_truth=ground_truth,
            ia_file=resolved_ia_file,
            valid_rel=valid_rel,
            allow_orphans=allow_orphans,
            max_terms=max_terms,
            propagate_mode=propagate_mode,
            th_step=th_step, norm=norm,
            n_cpu=n_cpu,
            exclude_generic=exclude_generic,
            threshold_split=threshold_split,
            exclude_terms=exclude_terms.split(",") if exclude_terms else None,
            filter_by_predictions=filter_by_predictions)

        results = eval.evaluate(save_dir=save_dir, term_filters=term_filters, plot=plot)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    logger.info(
        "Evaluation complete: prediction_files=%d output=%s",
        len(results),
        output_root,
    )


@cli.group()
def benchmark():
    """Benchmark and evaluate models on registered datasets.
    
    This command group provides functionality for working with registered benchmark datasets.
    Registered benchmarks include bundled GO ontology and IA files for consistent evaluation.
    
    Commands:
        - run: Evaluate predictions on a registered benchmark dataset
        - list: List all available registered benchmark datasets
        - show: Display detailed information about a specific benchmark
    
    For evaluation with external ground truth files (not registered benchmarks),
    use 'profuse evaluate' instead.
    """
    pass

@benchmark.command()
@click.argument("name")
@click.argument("predictions", type=click.Path(exists=True))
@click.option("--go-obo", help="Path to custom GO OBO file (overrides --version)")
@click.option("--go-obo-version", help="GO OBO version (e.g., 2023-07-01)")
@click.option("--ia-file", help="Path to the Information Accretion (IA) file")
@click.option("--split", type=click.Choice(['train', 'test', 'val']), default='test', help="Dataset split to use (default: test)")
@click.option("--valid-rel", default="is_a, part_of", help="Valid relations for propagation (default: is_a, part_of)")
@click.option("--allow-orphans", type=bool, default=True, help="Allow orphan terms (default: True)")
@click.option("--max-terms", type=int, help="Maximum number of terms to evaluate")
@click.option("--propagate-mode", type=str, default="fill", help="Propagation mode (default: fill)")
@click.option("--th-step", type=float, default=0.001, help="Threshold step for CAFA metrics (default: 0.001)")
@click.option("--norm", type=str, default="cafa", help="Normalization method for CAFA metrics (default: cafa)")
@click.option("--n-cpu", type=int, default=0, help="Number of CPU cores to use (default: 0)")
@click.option("--exclude-generic", type=bool, default=True, help="Exclude generic terms (default: False)")
@click.option("--exclude-terms", type=str, help="Comma-separated list of GO terms to exclude from evaluation")
@click.option("--filter-by-predictions", type=bool, default=False, help="Filter ground truth to only proteins present in predictions (reduces memory but may bias metrics)")
@click.option("--threshold-split", type=click.Choice(["val", "test"]), default=None, help="Optional secondary split used to choose best taus with the same prediction file. Main evaluation stays on --split; rows at secondary-split taus are saved as metrics_best_tau_<split>.csv.")
@click.option("--save-dir", help="Path to save evaluation results")
@click.option("--term-filters", type=str, help="Create term-slice evaluations by property range. Format: 'property:min-max;property:min-max'. Supported properties: ic (Information Content; mapped to IA internally), depth, frequency. Example: 'ic:0-5;ic:5-max' or 'depth:0-3;depth:3-max'.")
@click.option("--plot", is_flag=True, help="Generate visualization plots after evaluation")
def run(name: str, predictions: str, go_obo: str, go_obo_version: str, ia_file: str, split: str, valid_rel: str, allow_orphans: bool, max_terms: int, propagate_mode: str, th_step: float, norm: str, n_cpu: int, exclude_generic: bool, exclude_terms: str, filter_by_predictions: bool, threshold_split: Optional[str], save_dir: Optional[str], term_filters: Optional[str], plot: bool):
    """
    Run evaluation for a benchmark dataset.

    This command evaluates predictions for a specified registered benchmark dataset using the Profuse evaluation framework.
    The dataset will be automatically downloaded if not available locally, and the appropriate loader will be used
    based on the dataset registration.

    Parameters:
        NAME (argument, required)
            Either:
            - Name of a registered benchmark dataset (e.g., cafa5, blast_knn), or
            - Path to a local benchmark directory.

        PREDICTIONS (argument, required)
            Path to prediction file or directory containing prediction files

        --go-obo TEXT
            Path to custom GO OBO file (overrides benchmark's bundled file)
            OPTIONAL: When omitted, benchmark's bundled go-basic.obo is used if available

        --go-obo-version TEXT
            GO OBO version to download (e.g., '2024-01-01')
            Downloads and uses specified OBO version, overriding bundled file

        --ia-file TEXT
            Path to Information Accretion (IA) file for weighted metrics
            OPTIONAL: When omitted, benchmark's bundled IA.txt is used if available
            If no bundled IA file exists, it will be computed from training data

        --split [train|test|val]
            Dataset split to use for evaluation (default: test)

        --valid-rel TEXT
            Valid GO relations for propagation (default: 'is_a, part_of')

        --allow-orphans BOOL
            Allow orphan GO terms without parents (default: True)

        --max-terms INTEGER
            Maximum number of GO terms to include in evaluation

        --propagate-mode TEXT
            Propagation mode for GO terms (default: 'fill')

        --th-step FLOAT
            Threshold step for computing CAFA metrics (default: 0.001)

        --norm TEXT
            Normalization method for CAFA metrics (default: 'cafa')

        --n-cpu INTEGER
            Number of CPU cores for parallel processing (default: 0 = auto)

        --exclude-generic BOOL
            Exclude generic GO terms from evaluation (default: False)

        --exclude-terms TEXT
            Comma-separated list of GO terms to exclude from evaluation

        --filter-by-predictions BOOL
            Filter ground truth to only proteins present in predictions (default: False)
            Note: Reduces memory but may bias metrics

        --threshold-split [val|test]
            Optional secondary split to pick best taus using the same prediction file
            (for example, choose taus on val and apply them to --split=test outputs).
            Main split metrics are still computed normally; threshold-selected rows are
            exported to `metrics_best_tau_<split>.csv`.
            Note: requires PID overlap between predictions and the threshold split.

        --save-dir TEXT
            Directory path to save evaluation results and plots

        --term-filters TEXT
            Filter terms by property ranges (ic, depth, or frequency)
            Format: 'property:min-max' separated by semicolons
            Use 'max' for open upper bound (infinity)
            Examples: 'ic:0-5;ic:5-max' or 'depth:0-3;depth:3-max'
            Each chunk creates a separate slice; this is not a cartesian product.

        --plot
            Generate visualization plots after evaluation

    Examples:
        # Run a registered benchmark; if present, the benchmark's bundled `go-basic.obo` and `IA.txt` will be used by default.
        profuse benchmark run cafa5 predictions.tsv --save-dir results/
        
        # Run with IC filtering to evaluate easy vs hard terms separately
        profuse benchmark run cafa5 predictions.tsv --save-dir results/ \\
            --term-filters "ic:0-5;ic:5-max"
            
        # Run with depth filtering
        profuse benchmark run cafa5 predictions.tsv --save-dir results/ \\
            --term-filters "depth:0-3;depth:3-6;depth:6-max"
            
        # Run with frequency filtering  
        profuse benchmark run cafa5 predictions.tsv --save-dir results/ \\
            --term-filters "frequency:0-100;frequency:100-max"
    """
    from profuse.evaluation import Evaluator, EvaluationValidator

    _configure_profuse_logging()
    output_root = Path(save_dir) if save_dir else _default_eval_output_root(predictions)
    logger.info("Starting benchmark evaluation")
    logger.info(
        "Benchmark request: benchmark=%s split=%s predictions=%s output=%s threshold_split=%s plot=%s",
        name,
        split,
        predictions,
        output_root,
        threshold_split or "none",
        plot,
    )

    EvaluationValidator.validate_benchmark_param(
        ia_file=ia_file,
        go_obo=go_obo,
        go_obo_version=go_obo_version,
        valid_rel=valid_rel,
        propagate_mode=propagate_mode,
        norm=norm,
        output_file=save_dir
    )

   
    # Validate and parse valid relations
    valid_rel = EvaluationValidator.validate_relations(valid_rel)

    benchmark_root, name, split, resolved_go_obo, ia_file = _resolve_benchmark_resources(
        name=name,
        split=split,
        go_obo=go_obo,
        go_obo_version=go_obo_version,
        ia_file=ia_file,
        valid_rel=valid_rel,
        allow_orphans=allow_orphans,
    )
    logger.info(
        "Resolved benchmark resources: benchmark=%s root=%s split=%s go_obo=%s ia_file=%s",
        name,
        benchmark_root,
        split,
        resolved_go_obo,
        ia_file or "none",
    )

    # Construct evaluator (core can accept Path objects; paths only at CLI boundary)
    try:
        evaluator = Evaluator(
            obo_file=resolved_go_obo,
            predictions=predictions,
            ground_truth=name,
            ia_file=ia_file,
            valid_rel=valid_rel,
            allow_orphans=allow_orphans,
            max_terms=max_terms,
            propagate_mode=propagate_mode,
            th_step=th_step,
            norm=norm,
            n_cpu=n_cpu,
            exclude_generic=exclude_generic,
            exclude_terms=exclude_terms.split(",") if exclude_terms else None,
            filter_by_predictions=filter_by_predictions,
            threshold_split=threshold_split,
            split=split,
        )

        results = evaluator.evaluate(save_dir=save_dir, term_filters=term_filters, plot=plot)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    logger.info(
        "Benchmark evaluation complete: benchmark=%s split=%s prediction_files=%d output=%s",
        name,
        split,
        len(results),
        output_root,
    )

    # Optional: print top-level metrics if structure has them

    # if single file, results is dict[pred_file]->metrics
    # if multi file, results dict[pred_file]->metrics


@benchmark.command()
def list():
    """List all available registered benchmark datasets.
    
    Displays a list of benchmark datasets that are registered in the ProFuSE system.
    Registered benchmarks include metadata about format, download URLs, and can be
    automatically downloaded using the 'profuse benchmark run' command.
    
    To see detailed information about a specific benchmark, use:
        profuse benchmark show <benchmark_name>
    
    Example:
        # Show all available benchmark datasets
        profuse benchmark list
    """
    from profuse.data.benchmarks.registry import benchmark_registry

    if not benchmark_registry._reg:  # Check if registry is empty
        click.echo("No benchmark datasets are currently registered.")
        return

    benchmark_names = [name for name in benchmark_registry.names()]
    click.echo("Available benchmarks:")
    for name in sorted(benchmark_names):
        click.echo(f"  - {name}")



@benchmark.command()
@click.argument("name")
@click.option("--refresh", is_flag=True, help="Force recalculation of statistics (ignore cache)")
@click.option("--propagate", is_flag=True, help="Apply GO term propagation and show propagated statistics")
@click.option("--go-obo", help="Path to GO OBO file for propagation (default: uses bundled file)")
@click.option("--go-obo-version", help="GO OBO version to download (e.g., 2024-01-01)")
def show(name, refresh: bool, propagate: bool, go_obo: str, go_obo_version: str):
    """Show detailed metadata and statistics for a specific benchmark dataset.
    
    Displays comprehensive information about a registered benchmark including:
    - Basic metadata (description, format, URL, expected size)
    - Dataset statistics (proteins, annotations, splits)
    - Structure information (proteins with structures vs sequence-only)
    - File system information (actual size, directory structure)
    - GO term diversity per aspect
    
    Statistics are cached for efficient retrieval. Use --refresh to force recalculation.
    
    Parameters:
        NAME (argument, required)
            Name of the registered benchmark dataset to display
        
        --refresh
            Force recalculation of statistics, ignoring cached values
        
        --propagate
            Apply GO term propagation and show both original and propagated statistics
        
        --go-obo TEXT
            Path to GO OBO file for propagation (default: uses bundled file)
        
        --go-obo-version TEXT
            GO OBO version to download (e.g., '2024-01-01')
    
    Examples:
        # Show cached statistics for CAFA5
        profuse benchmark show cafa5
        
        # Recalculate and show fresh statistics
        profuse benchmark show cafa5 --refresh
        
        # Show statistics with GO propagation
        profuse benchmark show cafa5 --propagate
    """
    from profuse.data.benchmarks.registry import benchmark_registry
    from profuse.data.benchmarks.downloader import BenchmarkDownloader
    from profuse.data.benchmarks.stats_cache import BenchmarkStatsCache, compute_benchmark_stats
    from profuse.evaluation.downloader import EvaluationDownloader
    from datetime import datetime

    if not benchmark_registry._reg:
        click.echo("No benchmark datasets are currently registered.")
        return

    try:
        benchmark_spec = benchmark_registry.get(name)
    except ValueError:
        click.echo(f"Benchmark '{name}' not found or benchmarks not yet registered.")
        return

    # Display basic metadata
    click.echo("=" * 80)
    click.echo(f"Benchmark: {name}")
    click.echo("=" * 80)
    click.echo(f"\nBasic Information:")
    click.echo(f"  Description: {benchmark_spec.description}")
    click.echo(f"  Format: {benchmark_spec.format}")
    click.echo(f"  Download URL: {benchmark_spec.url}")
    if benchmark_spec.expected_size:
        size_mb = benchmark_spec.expected_size / (1024 * 1024)
        click.echo(f"  Expected Size: ~{size_mb:.1f} MB")

    benchmarks_dir = _get_data_root() / "benchmarks"
    dataset_dir = benchmarks_dir / name
    
    # Check if statistics are already cached
    stats_cache = BenchmarkStatsCache(benchmarks_dir)
    stats = None
    
    if not refresh:
        stats = stats_cache.get(name)
        if stats:
            calc_time = datetime.fromisoformat(stats.calculation_timestamp)
            click.echo(f"\nStatus: Statistics cached")
            click.echo(f"   Last calculated: {calc_time.strftime('%Y-%m-%d %H:%M:%S')}")
            if dataset_dir.exists():
                click.echo(f"   Local Path: {dataset_dir}")
    
    # If no cached stats or refresh requested, download and compute
    if stats is None or refresh:
        # Download dataset if not present
        is_downloaded = dataset_dir.exists() and any(dataset_dir.iterdir())
        
        if not is_downloaded:
            click.echo(f"\nBenchmark not downloaded locally, downloading now...")
            try:
                benchmark_downloader = BenchmarkDownloader(dataset_dir)
                dataset_path = benchmark_downloader.download(name)
                click.echo(f"   Downloaded to: {dataset_dir}")
            except Exception as e:
                click.echo(f"   Error downloading benchmark: {e}")
                return
        else:
            click.echo(f"\nStatus: Benchmark downloaded locally")
            click.echo(f"   Local Path: {dataset_dir}")
        
        # Compute statistics
        if refresh:
            click.echo(f"\nRecalculating statistics...")
        else:
            click.echo(f"\nComputing statistics (first time)...")
        
        try:
            stats = compute_benchmark_stats(
                benchmark_name=name,
                dataset_dir=dataset_dir,
                dataset_format=benchmark_spec.format,
                loader_fn=benchmark_spec.loader_fn
            )
            stats_cache.set(name, stats)
            click.echo(f"   Statistics computed and cached")
        except Exception as e:
            click.echo(f"   Error computing statistics: {e}")
            click.echo(f"   Showing file system information only")
            # Show basic file system info even if dataset loading fails
            from profuse.data.benchmarks.stats_cache import get_directory_size, get_file_tree
            size_bytes = get_directory_size(dataset_dir)
            size_mb = size_bytes / (1024 * 1024)
            file_tree = get_file_tree(dataset_dir, max_depth=3)
            
            click.echo(f"\nFile System:")
            click.echo(f"  Actual Size: {size_mb:.1f} MB ({size_bytes:,} bytes)")
            click.echo(f"\nDirectory Structure:")
            click.echo(f"  {dataset_dir.name}/")
            for line in file_tree:
                click.echo(f"  {line}")
            return

    # Display comprehensive statistics
    click.echo(f"\nDataset Statistics (Original):")
    click.echo(f"  Total Proteins: {stats.total_proteins:,}")
    click.echo(f"  Total Annotations: {stats.total_annotations:,}")
    if stats.total_proteins > 0:
        click.echo(f"  Avg Annotations/Protein: {stats.avg_annotations_per_protein:.2f}")
    
    # Annotations by aspect
    if stats.annotations_by_aspect:
        click.echo(f"\n  Annotations by Aspect:")
        for aspect in ['MFO', 'BPO', 'CCO']:
            if aspect in stats.annotations_by_aspect:
                count = stats.annotations_by_aspect[aspect]
                unique = stats.unique_terms_by_aspect.get(aspect, 0)
                click.echo(f"    {aspect}: {count:,} annotations, {unique:,} unique terms")
    
    # Apply GO propagation if requested
    if propagate:
        click.echo(f"\n{'=' * 80}")
        click.echo("Applying GO Propagation...")
        click.echo(f"{'=' * 80}")
        
        # Resolve GO OBO file
        resolved_go_obo = EvaluationDownloader.download_go_obo(
            go_obo=go_obo,
            go_obo_version=go_obo_version
        )
        
        # If no GO OBO provided, check for bundled file
        if resolved_go_obo is None:
            bundled_obo = dataset_dir / "go-basic.obo"
            if bundled_obo.exists():
                resolved_go_obo = str(bundled_obo)
                click.echo(f"Using bundled GO OBO: {bundled_obo}")
            else:
                click.echo("Error: No GO OBO file found. Provide --go-obo or --go-obo-version")
                click.echo("Skipping propagation analysis.")
                resolved_go_obo = None
        
        if resolved_go_obo:
            try:
                from profuse.data.dataset_manager import ProteinDatasetManager
                from profuse.data.goontology import GOOntology
                
                # Store original stats before propagation
                original_annotation_count = stats.total_annotations
                original_annotations_by_aspect = stats.annotations_by_aspect.copy()
                
                # Use ProteinDatasetManager to load dataset with GO propagation
                click.echo(f"Loading dataset with GO propagation using DatasetManager...")
                mgr = ProteinDatasetManager(
                    source=dataset_dir,
                    dataset_name=name,
                    transform_labels=False,  # Don't transform labels, we just need statistics
                    go_obo_path=resolved_go_obo,
                    download_if_missing=False
                )
                mgr.ensure_ready()
                dataset = mgr.dataset
                
                # Compute propagated statistics using helper function
                from profuse.data.benchmarks.stats_cache import compute_propagated_stats, format_aspect_distribution
                
                prop_stats = compute_propagated_stats(dataset)
                
                # Display propagated statistics
                click.echo(f"\nDataset Statistics (After Propagation):")
                click.echo(f"  Total Proteins: {stats.total_proteins:,}")
                click.echo(f"  Total Annotations: {prop_stats.total_annotations:,}")
                if stats.total_proteins > 0:
                    click.echo(f"  Avg Annotations/Protein: {prop_stats.avg_annotations_per_protein:.2f}")
                
                click.echo(f"\n  Annotations by Aspect:")
                for aspect in ['MFO', 'BPO', 'CCO']:
                    count = prop_stats.annotations_by_aspect[aspect]
                    unique = prop_stats.unique_terms_by_aspect[aspect]
                    prots = prop_stats.proteins_by_aspect[aspect]
                    click.echo(f"    {aspect}: {count:,} annotations, {unique:,} unique terms, {prots:,} proteins")
                
                # Show comparison
                click.echo(f"\n  Propagation Impact:")
                increase = prop_stats.total_annotations - original_annotation_count
                increase_pct = (increase / original_annotation_count * 100) if original_annotation_count > 0 else 0
                click.echo(f"    Total increase: +{increase:,} annotations ({increase_pct:.1f}%)")
                
                for aspect in ['MFO', 'BPO', 'CCO']:
                    if aspect in original_annotations_by_aspect:
                        orig = original_annotations_by_aspect[aspect]
                        prop = prop_stats.annotations_by_aspect[aspect]
                        inc = prop - orig
                        inc_pct = (inc / orig * 100) if orig > 0 else 0
                        click.echo(f"    {aspect} increase: +{inc:,} annotations ({inc_pct:.1f}%)")
                
                # Split information using pre-computed split stats
                if prop_stats.split_stats:
                    click.echo(f"\n  Split Distribution:")
                    for split_name in ['train', 'val', 'test']:
                        if split_name in prop_stats.split_stats:
                            split = prop_stats.split_stats[split_name]
                            click.echo(f"  {split.name.capitalize()}:")
                            click.echo(f"    Proteins: {split.protein_count:,}")
                            click.echo(f"    Annotations: {split.annotation_count:,}")
                            click.echo(f"    Avg Annotations/Protein: {split.avg_annotations_per_protein:.2f}")
                            
                            # Format and display aspect breakdown
                            aspect_dist = format_aspect_distribution(
                                split.proteins_by_aspect,
                                split.annotations_by_aspect,
                                aspect_order=['MFO', 'BPO', 'CCO']
                            )
                            if aspect_dist:
                                click.echo(f"    By Aspect: {aspect_dist}")
                
                # Update stats with propagated values and save to cache
                click.echo(f"\n  Saving propagated statistics to cache...")
                stats.total_annotations = prop_stats.total_annotations
                stats.avg_annotations_per_protein = prop_stats.avg_annotations_per_protein
                stats.annotations_by_aspect = prop_stats.annotations_by_aspect
                stats.unique_terms_by_aspect = prop_stats.unique_terms_by_aspect
                stats.proteins_by_aspect = prop_stats.proteins_by_aspect
                
                # Save updated stats to cache
                stats_cache.set(name, stats)
                click.echo(f"  - Propagated statistics saved to cache")
                
            except Exception as e:
                click.echo(f"Error during propagation: {e}")
                import traceback
                traceback.print_exc()
    
    # Structure information
    if stats.proteins_with_structures > 0 or stats.proteins_sequence_only > 0:
        click.echo(f"\nStructure Information:")
        click.echo(f"  Proteins with Structures: {stats.proteins_with_structures:,} ({stats.structure_percentage:.1f}%)")
        click.echo(f"  Sequence-only Proteins: {stats.proteins_sequence_only:,}")
    
    # Split information
    if stats.splits and not propagate:
        from profuse.data.benchmarks.stats_cache import format_aspect_distribution
        
        click.echo(f"\nSplit Distribution:")
        for split_name in ['train', 'val', 'test']:
            if split_name in stats.splits:
                split = stats.splits[split_name]
                click.echo(f"  {split_name.capitalize()}:")
                click.echo(f"    Proteins: {split.protein_count:,}")
                click.echo(f"    Annotations: {split.annotation_count:,}")
                if split.protein_count > 0:
                    click.echo(f"    Avg Annotations/Protein: {split.avg_annotations_per_protein:.2f}")
                
                # Display aspect breakdown using helper function
                if split.proteins_by_aspect and split.annotations_by_aspect:
                    aspect_dist = format_aspect_distribution(
                        split.proteins_by_aspect,
                        split.annotations_by_aspect,
                        aspect_order=['MFO', 'BPO', 'CCO']
                    )
                    if aspect_dist:
                        click.echo(f"    By Aspect: {aspect_dist}")
                elif split.annotations_by_aspect:
                    # Fallback to old format if only annotations are available
                    aspects_str = ", ".join([f"{k}: {v:,}" for k, v in split.annotations_by_aspect.items()])
                    click.echo(f"    By Aspect: {aspects_str}")
    
    # File system information
    click.echo(f"\nFile System:")
    click.echo(f"  Actual Size: {stats.actual_size_mb:.1f} MB ({stats.actual_size_bytes:,} bytes)")
    
    if stats.key_files:
        click.echo(f"\nKey Files:")
        for key_file in sorted(stats.key_files):
            click.echo(f"    {key_file}")
    
    click.echo(f"\nDirectory Structure:")
    click.echo(f"  {dataset_dir.name}/")
    for line in stats.file_structure:
        click.echo(f"  {line}")
    
    click.echo("\n" + "=" * 80)


@cli.command()
@click.option('--aspects', required=True, help='Comma-separated GO aspects to collect (e.g., MFO,BPO,CCO)')
@click.option('--predictions-dir', required=True, type=click.Path(exists=True, path_type=Path), help='Directory containing prediction files')
@click.option('--baseline-type', required=True, help='Baseline type to collect (e.g., mmseqs2, diamond, blast)')
@click.option('--output', default='submission.csv', help='Output filename (default: submission.csv)')
@click.option('--output-dir', type=click.Path(path_type=Path), default=None, help='Directory to save submission file (default: current directory)')
def collect_predictions(aspects: str, predictions_dir: Path, baseline_type: str, output: str, output_dir: Optional[Path]):
    """
    Collect prediction files for multiple GO aspects and combine into a single submission file.
    
    Searches for prediction files matching the pattern:
    predictions_{aspect}_{baseline_type}.csv or predictions_{aspect}_{baseline_type}_{counter}.csv
    
    If multiple files exist for the same aspect+baseline, selects the newest (highest counter).
    Combines all predictions into a single CSV file with no header.

    Parameters:
        --aspects TEXT (required)
            Comma-separated GO aspects to collect (e.g., MFO,BPO,CCO)
        --predictions-dir PATH (required)
            Directory containing prediction files
        --baseline-type TEXT (required)
            Baseline type to collect (e.g., mmseqs2, diamond, blast)
        --output TEXT
            Output filename (default: submission.csv)
        --output-dir PATH
            Directory to save submission file (default: current directory)
    
    Example:
        profuse collect-predictions --aspects MFO,BPO,CCO --predictions-dir models/cafa5/ --baseline-type mmseqs2
    """
    import pandas as pd
    import re
    from pathlib import Path
    
    # Parse aspects
    aspect_list = [a.strip().upper() for a in aspects.split(',')]
    
    # Validate aspects
    valid_aspects = {'MFO', 'BPO', 'CCO'}
    for aspect in aspect_list:
        if aspect not in valid_aspects:
            click.echo(f"Error: Invalid aspect '{aspect}'. Must be one of: MFO, BPO, CCO", err=True)
            return
    
    click.echo(f"Collecting predictions for aspects: {', '.join(aspect_list)}")
    click.echo(f"Baseline type: {baseline_type}")
    click.echo(f"Searching in: {predictions_dir}")
    
    collected_dfs = []
    
    for aspect in aspect_list:
        # Pattern to match: predictions_{aspect}_{baseline_type}.csv or predictions_{aspect}_{baseline_type}_{counter}.csv
        pattern = f"predictions_{aspect}_{baseline_type}"
        
        # Find all matching files
        matching_files = []
        for file_path in predictions_dir.rglob(f"{pattern}*.csv"):
            # Extract counter if present
            filename = file_path.stem  # filename without extension
            if filename == pattern:
                # Base file without counter
                matching_files.append((file_path, 0))
            else:
                # Try to extract counter
                match = re.match(rf"{re.escape(pattern)}_(\d+)", filename)
                if match:
                    counter = int(match.group(1))
                    matching_files.append((file_path, counter))
        
        if not matching_files:
            click.echo(f"Warning: No prediction files found for aspect {aspect}", err=True)
            continue
        
        # Select file with highest counter
        selected_file, counter = max(matching_files, key=lambda x: x[1])
        click.echo(f"   {aspect}: Selected {selected_file.name} (counter: {counter})")
        
        # Read the prediction file
        try:
            df = pd.read_csv(selected_file)
            if len(df) == 0:
                click.echo(f"Warning: {selected_file.name} is empty", err=True)
            else:
                collected_dfs.append(df)
                click.echo(f"  - Loaded {len(df)} predictions")
        except Exception as e:
            click.echo(f"Error reading {selected_file}: {e}", err=True)
            continue
    
    if not collected_dfs:
        click.echo("Error: No prediction files were successfully loaded", err=True)
        return
    
    # Combine all dataframes
    combined_df = pd.concat(collected_dfs, ignore_index=True)
    click.echo(f"\nTotal predictions collected: {len(combined_df)}")
    
    # Determine output path
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / output
    else:
        output_path = Path(output)
    
    # Save without header
    combined_df.to_csv(output_path, index=False, header=False)
    
    click.echo(f"   Submission file saved to: {output_path}")
    click.echo(f"  - Format: {len(combined_df)} rows, {len(combined_df.columns)} columns (no header)")


def _get_data_root():
    """Lazy import helper for get_data_root"""
    from profuse.data.utils import get_data_root

    return get_data_root()

def _resolve_benchmark_resources(
    *,
    name: str,
    split: str,
    go_obo: Optional[str],
    go_obo_version: Optional[str],
    ia_file: Optional[str],
    valid_rel: Sequence[str],
    allow_orphans: bool,
) -> Tuple[Path, str, str, Path, Optional[Path]]:
    """
    Resolve benchmark dataset + GO + IA inputs.
    - Prefers explicit CLI inputs.
    - Falls back to benchmark-bundled files.
    - If IA is missing, computes IA from train split (as a local artifact).
    """
    from profuse.evaluation.downloader import EvaluationDownloader
    from profuse.data.benchmarks.downloader import BenchmarkDownloader
    from profuse.data.benchmarks.registry import benchmark_registry

    requested = Path(name).expanduser()
    is_local_dir = requested.exists() and requested.is_dir()

    if is_local_dir:
        benchmark_root = requested.resolve()
        dataset_ref = str(benchmark_root)
    else:
        benchmarks_dir = _get_data_root() / "benchmarks"

        try:
            # validate benchmark exists (registered benchmark mode)
            _ = benchmark_registry.get(name)
        except ValueError as registry_error:
            # Support local benchmark variants that exist on disk but are not part of the
            # built-in registry, e.g. sequence-similarity subsets such as "cafa3_s50".
            candidate_names = []
            for candidate in (name, name.replace("_", "-"), name.replace("-", "_")):
                if candidate not in candidate_names:
                    candidate_names.append(candidate)

            local_benchmark = next(
                (
                    (benchmarks_dir / candidate).resolve()
                    for candidate in candidate_names
                    if (benchmarks_dir / candidate).exists() and (benchmarks_dir / candidate).is_dir()
                ),
                None,
            )
            if local_benchmark is None:
                raise registry_error

            benchmark_root = local_benchmark
            dataset_ref = str(benchmark_root)
            click.echo(f"✓ Using local benchmark directory: {benchmark_root}")
        else:
            benchmark_root = benchmarks_dir / name
            benchmark_root.mkdir(parents=True, exist_ok=True)

            # ensure dataset is present
            downloader = BenchmarkDownloader(benchmark_root)
            _ = downloader.download(name)  # returns some dataset path; benchmark_root is what we need
            dataset_ref = name

    # GO OBO: explicit path > download by version > bundled file
    resolved_go_obo = EvaluationDownloader.download_go_obo(go_obo=go_obo, go_obo_version=go_obo_version)
    if resolved_go_obo is None:
        bundled_candidates = [
            benchmark_root / "go.obo",
            benchmark_root / "go-basic.obo",
        ]
        bundled = next((p for p in bundled_candidates if p.exists()), None)
        if bundled is None:
            raise click.BadParameter(
                "No GO OBO provided and no bundled go.obo/go-basic.obo found in the benchmark. "
                "Provide --go-obo or --go-obo-version."
            )
        resolved_go_obo = str(bundled)
        logger.info("Using bundled GO OBO: %s", bundled)

    go_obo_path = Path(resolved_go_obo)

    # IA: explicit path > bundled IA.txt or IA_computed.txt > compute from train
    ia_path: Optional[Path] = Path(ia_file) if ia_file else None
    if ia_path is None:
        # Check for both IA.txt and IA_computed.txt
        bundled_ia = benchmark_root / "IA.txt"
        computed_ia = benchmark_root / "IA_computed.txt"
        
        if bundled_ia.exists():
            ia_path = bundled_ia
            logger.info("Using bundled IA file: %s", ia_path)
        elif computed_ia.exists():
            ia_path = computed_ia
            logger.info("Using cached computed IA file: %s", ia_path)
        else:
            # compute IA from train split
            logger.info("No IA file found. Computing IA from benchmark train split.")
            try:
                mgr = _load_dataset_for_ia(
                    dataset_ref=benchmark_root if is_local_dir else name,
                    go_obo_path=go_obo_path,
                    download_if_missing=not is_local_dir,
                )
                train_records = mgr.get_split_records("train")
                if not train_records:
                    raise ValueError(
                        f"Benchmark '{name}' does not expose a train split, so IA fallback could not be computed."
                    )

                ia_path = _compute_ia_from_dataset_records(
                    records=train_records,
                    go_obo_path=go_obo_path,
                    valid_rel=valid_rel,
                    allow_orphans=allow_orphans,
                    output_path=benchmark_root / "IA_computed.txt",
                )
            except Exception as e:
                logger.warning("IA computation failed for benchmark %s: %s", name, e)
                logger.warning("Continuing without IA; weighted metrics may be unavailable.")
                ia_path = None

    return benchmark_root, dataset_ref, split, go_obo_path, ia_path




if __name__ == "__main__":
    cli()
