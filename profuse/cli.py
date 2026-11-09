from __future__ import annotations
import builtins
import click
import logging
import shutil
from typing import Optional, Tuple, Sequence, List
from pathlib import Path

from profuse.evaluation.resource_resolution import (
    compute_ia_from_dataset_records,
    load_dataset_for_ia,
    resolve_evaluation_ia_file,
)

logger = logging.getLogger(__name__)

_PROFUSE_LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
_PROFUSE_LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"
_BASELINE_SCORING_ALIASES = {
    "s1_bitscore": "bitscore",
    "s2_bitscore_identity": "bitscore_identity",
}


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


@click.group(invoke_without_command=True)
@click.pass_context
def cli(ctx):
    """ProFuSE: A Benchmarking Library for Structure-based Protein Function Prediction"""
    if ctx.invoked_subcommand is None:
        click.echo("ProFuSE v1.0 - Use 'profuse --help' for commands")
        ctx.exit()


def _ensure_split_backend_available(split_type: str, sequence_backend: str = "mmseqs") -> None:
    if split_type == "sequence_similarity":
        required_tools = ("mmseqs",) if sequence_backend == "mmseqs" else ("cd-hit", "cd-hit-2d")
    else:
        required_tools = {
            "structural_similarity": ("foldseek",),
            "temporal_similarity_stratified": ("mmseqs", "foldseek"),
            "similarity_stratified": ("mmseqs", "foldseek"),
        }.get(split_type, ())

    missing = [tool for tool in required_tools if shutil.which(tool) is None]
    if missing:
        raise click.ClickException(
            f"{split_type} requires external tool(s) on PATH: {', '.join(missing)}. "
            "Install them and rerun the split."
        )


def _warn_deprecated_download_dataset_name(
    ctx: click.Context, param: click.Parameter, value: Optional[str]
) -> Optional[str]:
    if value:
        click.echo(
            "Warning: download-dataset --dataset-name is deprecated and ignored. "
            "Use create-dataset --name for curated datasets.",
            err=True,
        )
    return value


def _warn_deprecated_download_evidence_codes(
    ctx: click.Context, param: click.Parameter, value: Optional[str]
) -> Optional[str]:
    if value:
        click.echo(
            "Warning: download-dataset --evidence-codes is deprecated and ignored. "
            "Use create-dataset --evidence-codes for curated datasets.",
            err=True,
        )
    return value


@cli.group()
def embeddings():
    """Manage precomputed embedding artifacts."""
    pass


@cli.group()
def models():
    """Manage trained model artifacts."""
    pass


@models.command("push")
@click.option(
    "--model-dir",
    required=True,
    type=click.Path(path_type=Path, exists=True, file_okay=False, readable=True),
    help="Local model directory. Supports save_pretrained output or a checkpoint directory with config.yaml.",
)
@click.option("--repo-id", required=True, help="Hugging Face model repo id, e.g. org/name.")
@click.option(
    "--model-filename",
    default=None,
    help="Checkpoint filename inside --model-dir. Auto-detected for checkpoint directories.",
)
@click.option(
    "--private/--public",
    default=True,
    show_default=True,
    help="Create/update the Hugging Face model as private or public.",
)
@click.option(
    "--token",
    envvar="HF_TOKEN",
    help="Hugging Face token. Defaults to HF_TOKEN or existing huggingface-cli login.",
)
@click.option(
    "--commit-message",
    default="Upload ProFuSE model",
    show_default=True,
    help="Commit message for the Hub upload.",
)
@click.option(
    "--map-location",
    default="cpu",
    show_default=True,
    help="Torch map_location used when loading checkpoint directories.",
)
@click.option(
    "--strict/--non-strict",
    default=True,
    show_default=True,
    help="Use strict state-dict loading for checkpoint directories.",
)
def push_model(
    model_dir: Path,
    repo_id: str,
    model_filename: Optional[str],
    private: bool,
    token: Optional[str],
    commit_message: str,
    map_location: str,
    strict: bool,
):
    """Push one local ProFuSE model to a Hugging Face model repo."""
    from profuse.models.hub import push_local_model_to_hub

    try:
        push_local_model_to_hub(
            model_dir=model_dir,
            repo_id=repo_id,
            model_filename=model_filename,
            private=private,
            token=token,
            commit_message=commit_message,
            map_location=map_location,
            strict=strict,
        )
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc

    click.echo(f"Pushed model: https://huggingface.co/{repo_id}")


def _load_embedding_push_manifest(local_dir: Path, manifest_filename: str) -> dict:
    manifest_path = local_dir / manifest_filename
    if not manifest_path.is_file():
        return {}
    try:
        import json

        with manifest_path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
    except Exception as exc:
        raise click.ClickException(f"Could not read embedding manifest {manifest_path}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise click.ClickException(f"Embedding manifest must be a JSON object: {manifest_path}")
    return manifest


def _discover_embedding_shards(local_dir: Path, manifest: dict) -> List[str]:
    shard_paths = manifest.get("shards", [])
    if shard_paths:
        if not isinstance(shard_paths, builtins.list):
            raise click.ClickException("Embedding manifest field 'shards' must be a list.")
        shards = [str(path) for path in shard_paths]
    else:
        shards = sorted(
            (path.name for path in local_dir.glob("shard_*.pt")),
            key=lambda name: int(name.split("_", 1)[1].split(".", 1)[0]),
        )

    for shard in shards:
        if not (local_dir / shard).is_file():
            raise click.ClickException(f"Embedding shard not found: {local_dir / shard}")
    return shards


def _push_embedding_archive(
    *,
    local_dir: Path,
    repo_id: str,
    archive_format: str,
    parquet_filename: str,
    manifest_filename: str,
    private: bool,
    token: Optional[str],
) -> None:
    manifest = _load_embedding_push_manifest(local_dir, manifest_filename)
    parquet_path = local_dir / parquet_filename
    if archive_format == "auto":
        archive_format = "parquet" if parquet_path.is_file() else "manifest"

    if archive_format == "parquet" and not parquet_path.is_file():
        raise click.ClickException(f"Parquet file not found: {parquet_path}")
    if archive_format == "manifest" and not manifest:
        raise click.ClickException(f"Manifest file not found: {local_dir / manifest_filename}")

    shard_paths = _discover_embedding_shards(local_dir, manifest)
    level = str(manifest.get("level", "protein" if archive_format == "parquet" else ""))
    model_name = str(manifest.get("model_name", ""))
    effective_parquet_path = parquet_path if archive_format == "parquet" else None
    upload_archive_files = archive_format == "manifest"

    from omegaconf import OmegaConf
    from profuse.features.embedding_archive import push_local_embedding_archive_to_hub

    cfg = OmegaConf.create(
        {
            "hf_repo_id": repo_id,
            "hf_repo_type": "dataset",
            "hf_private": private,
            "hf_token": token,
        }
    )
    push_local_embedding_archive_to_hub(
        output_dir=local_dir,
        shard_paths=shard_paths,
        model_name=model_name,
        level=level,
        embed_cfg=cfg,
        parquet_path=effective_parquet_path,
        upload_archive_files=upload_archive_files,
    )
    click.echo(f"Pushed embedding archive: https://huggingface.co/datasets/{repo_id}")


@embeddings.command("push")
@click.option(
    "--local-dir",
    required=True,
    type=click.Path(path_type=Path, exists=True, file_okay=False, readable=True),
    help="Local embedding archive directory.",
)
@click.option("--repo-id", required=True, help="Hugging Face dataset repo id, e.g. org/name.")
@click.option(
    "--format",
    "archive_format",
    default="auto",
    show_default=True,
    type=click.Choice(["auto", "parquet", "manifest"]),
    help="Archive representation to push. Auto prefers parquet when present.",
)
@click.option(
    "--parquet-filename",
    default="embeddings.parquet",
    show_default=True,
    help="Parquet filename inside --local-dir.",
)
@click.option(
    "--manifest-filename",
    default="manifest.json",
    show_default=True,
    help="Manifest filename inside --local-dir.",
)
@click.option(
    "--private/--public",
    default=False,
    show_default=True,
    help="Create/update the Hugging Face dataset as private or public.",
)
@click.option(
    "--token",
    envvar="HF_TOKEN",
    help="Hugging Face token. Defaults to HF_TOKEN or existing huggingface-cli login.",
)
def push_embeddings(
    local_dir: Path,
    repo_id: str,
    archive_format: str,
    parquet_filename: str,
    manifest_filename: str,
    private: bool,
    token: Optional[str],
):
    """Push one local embedding archive to a Hugging Face dataset repo."""
    _push_embedding_archive(
        local_dir=local_dir,
        repo_id=repo_id,
        archive_format=archive_format,
        parquet_filename=parquet_filename,
        manifest_filename=manifest_filename,
        private=private,
        token=token,
    )


@embeddings.command("push-parquet")
@click.option(
    "--local-dir",
    required=True,
    type=click.Path(path_type=Path, exists=True, file_okay=False, readable=True),
    help="Local embedding archive directory containing embeddings.parquet.",
)
@click.option("--repo-id", required=True, help="Hugging Face dataset repo id, e.g. org/name.")
@click.option(
    "--parquet-filename",
    default="embeddings.parquet",
    show_default=True,
    help="Parquet filename inside --local-dir.",
)
@click.option(
    "--private/--public",
    default=False,
    show_default=True,
    help="Create/update the Hugging Face dataset as private or public.",
)
@click.option(
    "--token",
    envvar="HF_TOKEN",
    help="Hugging Face token. Defaults to HF_TOKEN or existing huggingface-cli login.",
)
@click.option(
    "--commit-message",
    default=None,
    help="Optional commit message for the Hub upload.",
)
def push_parquet_embeddings(
    local_dir: Path,
    repo_id: str,
    parquet_filename: str,
    private: bool,
    token: Optional[str],
    commit_message: Optional[str],
):
    """Push one local embeddings.parquet file to a Hugging Face dataset repo."""
    if commit_message:
        click.echo(
            "Warning: --commit-message is accepted for compatibility but ignored by the shared embedding push helper.",
            err=True,
        )
    _push_embedding_archive(
        local_dir=local_dir,
        repo_id=repo_id,
        archive_format="parquet",
        parquet_filename=parquet_filename,
        manifest_filename="manifest.json",
        private=private,
        token=token,
    )



@cli.command()
@click.option('--uniprot-version', help='UniProt release version (e.g., 2023_01)')
@click.option('--go-version', help='GO release version (e.g., 2024-11-03)')
@click.option('--goa-version', help='GOA release version (e.g., 2024-01-01)')
@click.option('--sifts', is_flag=True, help='Download SIFTS mappings for UniProt to PDB structures')
@click.option('--current-fasta', is_flag=True, help='Download current UniProt FASTA dataset')
@click.option(
    '--dataset-file',
    help='Path to an existing protein dataset file or directory (JSON, Parquet, HDF5, LMDB, or legacy pickle).',
)
@click.option('--benchmark', help='Download a benchmark dataset (e.g., cafa5 or blast_knn)')
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path, file_okay=False),
    default=lambda: _get_data_root() / "raw",
    show_default="data/raw (or $PROFUSE_DATA_DIR/raw if set)",
    help="Where raw downloads will be stored.",
)
@click.option('--structure-format', default='cif', type=click.Choice(['pdb', 'mmcif', 'cif', 'bcif']), help='Structure file format for downloads (default: cif, recommended for Foldseek)')
@click.option('--max-workers', default=8, type=int, help='Number of parallel workers for structure downloads')
@click.option(
    '--evidence-codes',
    hidden=True,
    expose_value=False,
    callback=_warn_deprecated_download_evidence_codes,
    help='Deprecated no-op for backward compatibility. Ignored by download-dataset.',
)
@click.option('--afdb-version', default=6, type=int, help='AlphaFold DB version')
@click.option(
    '--dataset-name',
    hidden=True,
    expose_value=False,
    callback=_warn_deprecated_download_dataset_name,
    help='Deprecated no-op for backward compatibility. Ignored by download-dataset.',
)
@click.option('--structure-source', type=click.Choice(['pdb', 'afdb']), default=None,
              help='Structure source to download: pdb or afdb.  Required with --download-structures.')
@click.option('--download-structures', is_flag=True, default=False,
              help='Download structures for the proteins in --dataset-file.  Use --structure-source to choose pdb or afdb (default: afdb when omitted and --structure-source is set).')
@click.option('--structure-strategy', type=click.Choice(['best_pdb']), default=None,
              help='Strategy for selecting structures (default: best_pdb).')
@click.pass_context
def download_dataset(ctx, uniprot_version: Optional[str], go_version: Optional[str], goa_version: Optional[str], sifts: Optional[bool],
                     dataset_file: Optional[str], output_dir: str, current_fasta: bool, benchmark: Optional[str],
                     structure_format: str, max_workers: int, afdb_version: int,
                     structure_source: Optional[str], download_structures: bool, structure_strategy: Optional[str]):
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
            Path to an existing protein dataset file or dataset directory.
            Supported dataset inputs: JSON, Parquet, HDF5, LMDB, or legacy pickle.
            Combine with --download-structures to fetch structure files.

        --download-structures
            Trigger structure downloads for the proteins in --dataset-file.
            Requires --dataset-file.  Use --structure-source to select pdb or
            afdb; use --structure-format and --max-workers to configure the
            download.

        --output-dir PATH
            Directory to store downloaded data. Defaults to `data/raw` or `$PROFUSE_DATA_DIR/raw` if set.

        --structure-format [pdb|mmcif|cif|bcif]
            Format for downloaded structure files (default: cif).
            Use cif or mmcif when preparing structures for Foldseek.

        --max-workers INTEGER
            Number of parallel workers for downloading structures. Default: 8.

        --afdb-version INTEGER
            AlphaFold DB model version to download (default: 6).

        --structure-source [pdb|afdb]
            Structure source to download.  Use 'afdb' to fetch AlphaFold DB
            models for every protein in the dataset.  Works even when records
            carry no pre-populated structure entries (e.g. profuse-cafa5).

        --structure-strategy [best_pdb]
            Strategy for selecting structures when multiple are available (default: best_pdb).
            Currently only 'best_pdb' is supported, which selects the best quality PDB structure.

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

        - Download structures from an existing dataset file
        profuse download-dataset --dataset-file data/benchmarks/datasets/dataset.json

        - Download structures from a dataset directory
        profuse download-dataset --dataset-file data/benchmarks/datasets/

        - Download AFDB CIF structures for a sequence-only benchmark (e.g. profuse-cafa5)
        profuse download-dataset --dataset-file data/benchmarks/profuse-cafa5 --download-structures --structure-source afdb --structure-format cif --afdb-version 6 --max-workers 16 --output-dir data/benchmarks/profuse-cafa5-structures

        - Download everything
        profuse download-dataset --uniprot-version 2024_04 --go-version 2024-11-03 --dataset-file data/benchmarks/datasets/dataset.json
    """
    if not any([uniprot_version, go_version, dataset_file, goa_version, current_fasta, benchmark, download_structures]):
        click.echo(ctx.get_help())
        ctx.exit()

    _configure_profuse_logging()
    logger.info(
        "Starting download-dataset: output_dir=%s uniprot_version=%s go_version=%s goa_version=%s current_fasta=%s benchmark=%s dataset_file=%s",
        output_dir,
        uniprot_version or "none",
        go_version or "none",
        goa_version or "none",
        current_fasta,
        benchmark or "none",
        dataset_file or "none",
    )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    # Step 1: - Download required data
    if uniprot_version:
        logger.info("Downloading UniProt data (version %s)", uniprot_version)

        from profuse.data.downloaders import UniProtDownloader

        uniprot_dir = output_path / "uniprot" / f"release_{uniprot_version}"
        uniprot_downloader = UniProtDownloader(uniprot_dir)

        if structure_source is None or structure_strategy is None:
            uniprot_json_path = uniprot_downloader.download(
                version=uniprot_version,
                output_filename=f"uniprot_{uniprot_version}",
            )[0]
            click.echo(f"Downloaded UniProt data to {uniprot_json_path}")
        elif sifts:
            from profuse.data.downloaders import SIFTSDownloader
            sifts_dir = output_path / "sifts"
            pdb_go_mapping = SIFTSDownloader(sifts_dir).sifts_mappings()
            uniprot_json_path = uniprot_downloader.download(
                version=uniprot_version,
                output_filename=f"uniprot_{uniprot_version}",
                structure_source=structure_source,
                structure_strategy=structure_strategy,
                pdb_go_mapping=pdb_go_mapping
            )[0]
            click.echo(f"Downloaded UniProt data to {uniprot_json_path}")
    if sifts: 
        logger.info("Downloading SIFTS mappings")
        
        from profuse.data.downloaders import SIFTSDownloader
        sifts_dir = output_path / "sifts"
        sifts_downloader = SIFTSDownloader(sifts_dir)
        
        sifts_mappings_path, sifts_dataset = sifts_downloader.download(
            output_filename="sifts_pdb_chain_go"
        )
        click.echo(f"Created dataset with SIFTS mappings at {sifts_mappings_path}")
        click.echo(f"  - SIFTS dataset contains {len(sifts_dataset.records)} PDB chain records")
    
    if goa_version:
        logger.info("Downloading GOA data (version %s)", goa_version)

        from profuse.data.downloaders import GOADownloader

        goa_dir = output_path / "goa" / f"release_{goa_version}"
        goa_downloader = GOADownloader(goa_dir)

        goa_csv_path = goa_downloader.download(
            version=goa_version
        )
        click.echo(f"Downloaded GOA data to {goa_csv_path}")

    if current_fasta:
        logger.info("Downloading current UniProt FASTA dataset")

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
            logger.info("Downloading benchmark dataset %s", benchmark_name)

            benchmark_dir = output_path.parent / "benchmarks"
            benchmark_downloader = BenchmarkDownloader(benchmark_dir / benchmark_name)

            benchmark_path = benchmark_downloader.download(benchmark_name)
            click.echo(f"Downloaded {benchmark_name} data to {benchmark_path}")

    # Step 2: Download GO data
    if go_version:
        logger.info("Downloading GO data (version %s)", go_version)

        from profuse.data.downloaders import GODownloader

        go_dir = output_path / "go"
        go_downloader = GODownloader(go_dir)

        go_csv_path = go_downloader.download_and_extract(go_version)
        click.echo(f"Downloaded GO data to {go_csv_path}")

    # Step 3: Download structures from existing dataset
    if dataset_file and download_structures:
        logger.info("Loading dataset from %s", dataset_file)

        from profuse.data.split import _load_dataset_with_manager
        try:
            dataset = _load_dataset_with_manager(dataset_file, download_if_missing=True)
        except Exception as exc:
            raise click.UsageError(f"Failed to load dataset from {dataset_file}: {exc}") from exc
        logger.info("Loaded dataset with %d proteins", len(dataset.records))

        structures_path = dataset.download_structures(
            output_path=output_path,
            format=structure_format,
            max_workers=max_workers,
            structure_source=structure_source,
            afdb_version=afdb_version,
        )
        click.echo(f"Downloaded structures to {structures_path}")
    elif dataset_file and not download_structures:
        logger.debug("--dataset-file provided without --download-structures; skipping structure download.")

    logger.info("download-dataset completed successfully")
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
@click.option('--afdb-version', default=6, help='AlphaFold DB version')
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
@click.option('--keep-terms-outside-ontology', is_flag=True, default=False,
              help='Keep GO annotations absent from the loaded OBO. By default, these are removed so label maps match OBO-derived GO embeddings.')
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
                   download_structures: bool, go_strategy: str, output_format: str,
                   keep_terms_outside_ontology: bool, filter_cafa5: bool):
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

        --keep-terms-outside-ontology
            Keep annotations whose GO IDs are not present in the loaded OBO.
            By default, these annotations are removed so dataset label maps match
            OBO-derived GO embedding archives.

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
    from profuse.create_dataset import DatasetCreationRequest, create_dataset_from_request

    if not any([uniprot_version, goa_version, benchmark, evidence_codes, protein_ids_file, structure_source, extract_pdb_chains, download_structures]):
        click.echo(ctx.get_help())
        ctx.exit()

    _configure_profuse_logging()
    logger.info(
        "Starting create-dataset: name=%s output_dir=%s uniprot_version=%s go_version=%s goa_version=%s benchmark=%s structure_source=%s download_structures=%s output_format=%s",
        name,
        output_dir,
        uniprot_version or "none",
        go_version or "none",
        goa_version or "none",
        benchmark or "none",
        structure_source or "sequence_only",
        download_structures,
        output_format,
    )

    request = DatasetCreationRequest(
        name=name,
        output_dir=Path(output_dir),
        uniprot_version=uniprot_version,
        go_version=go_version,
        goa_version=goa_version,
        benchmark=benchmark,
        propagate_go=not disable_propagation,
        sifts=bool(sifts),
        seq_sources=[src.strip().lower() for src in seq_sources.split(",") if src.strip()] if seq_sources else [],
        support_threshold=support_threshold,
        test_targets=test_targets,
        evidence_codes=[code.strip().upper() for code in evidence_codes.split(",") if code.strip()] if evidence_codes else [],
        protein_ids_file=protein_ids_file,
        structure_source=structure_source,
        structure_strategy=structure_strategy,
        extract_pdb_chains=extract_pdb_chains,
        structure_format=structure_format,
        max_workers=max_workers,
        afdb_version=afdb_version,
        download_structures=download_structures,
        go_strategy=go_strategy,
        output_format=output_format,
        filter_terms_to_ontology=not keep_terms_outside_ontology,
        filter_cafa5=filter_cafa5,
        save_metadata=True,
        save_statistics=True,
    )

    try:
        result = create_dataset_from_request(request, announce=click.echo)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc

    if result.existing_dataset_path is not None:
        click.echo(f"Found existing dataset: {result.existing_dataset_path}")
        return result.existing_dataset_path

    if result.dataset is None or result.dataset_path is None:
        raise click.ClickException(f"Dataset creation returned no saved dataset for {name}.")

    click.echo("Dataset created successfully!")
    click.echo(f"  - Dataset file: {result.dataset_path}")
    click.echo(f"  - Format: {output_format.upper()}")
    if result.metadata_path is not None:
        click.echo(f"  - Metadata: {result.metadata_path}")
    if result.stats_path is not None:
        click.echo(f"  - Statistics: {result.stats_path}")
    click.echo(f"  - Total proteins: {len(result.dataset.records)}")
    if result.sequence_only:
        click.echo("  - Mode: Sequence-only dataset")
    elif structure_source:
        click.echo(f"  - Mode: {structure_source.upper()} structure dataset")
    else:
        click.echo("  - Mode: Mixed structure dataset")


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
    type=str,
    help=(
        "Optional partition or comma-separated partitions to select from "
        "--dataset-similarity, or from --dataset when the reference dataset is omitted. "
        "Examples: train, train,val."
    ),
)
@click.option(
    "--test-subset-reference",
    "test_subset_reference_partitions",
    type=click.Choice(["train", "train,val"]),
    default=None,
    show_default="train for sequence/structural splits; train,val for similarity_stratified",
    help=(
        "For generated sequence/structural/similarity_stratified splits, compute "
        "test subsets against the generated train partition only, or against "
        "train+val together."
    ),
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
@click.option(
    '--num-workers',
    default=8,
    type=click.IntRange(min=1),
    show_default=True,
    help='Number of parallel workers for similarity search/filtering.',
)
@click.option('--thresholds', default="0.4,0.5,0.7,0.95", type=str,
               help='Similarity thresholds for sequence/structure splits')
@click.option(
    '--sequence-backend',
    type=click.Choice(['cdhit', 'mmseqs']),
    default='mmseqs',
    show_default=True,
    help='Backend for sequence_similarity splits. MMseqs is the default and is typically faster on large datasets.',
)
@click.option('--species', help='Species for species split')
@click.option('--test-species', help='Test species for species split')
@click.option('--structures-dir', type=click.Path(path_type=Path, exists=True, file_okay=False, readable=True),
              help='Directory with structures (required for structure-aware similarity splits)')
@click.option(
    '--omit-structurally-unknown/--keep-structurally-unknown',
    default=False,
    show_default=True,
    help='For temporal_similarity_stratified and similarity_stratified, omit test proteins without a usable structure file instead of retaining them with struct_max_to_reference=0.0.',
)
@click.option(
    '--foldseek-metric',
    type=click.Choice(['pident', 'tm_score']),
    default='pident',
    show_default=True,
    help='Structural similarity metric for Foldseek: pident (sequence identity) or tm_score (TM-score). Ignored for temporal_similarity_stratified and similarity_stratified, which always use tm_score.',
)
@click.option(
    '--exp-codes',
    default=None,
    help='Temporal splits: comma-separated evidence codes that count as experimental for NK/LK and for the '
         'evaluation annotations (default, the CAFA 5 rule: EXP,IDA,IPI,IMP,IGI,IEP,TAS,IC,HTP,HDA,HMP,HGI,HEP; '
         'EXP,IDA,IPI,IMP,IGI,IEP,TAS,IC reproduces the earlier 8-code releases).',
)
def create_split(
    split_type: str,
    dataset: str,
    output_path: Optional[str],
    test_ratio: float,
    val_ratio: float,
    seed: int,
    num_workers: int,
    sequence_backend: str,
    species: Optional[str],
    test_species: Optional[str],
    thresholds: str,
    dataset2: Optional[str] = None,
    dataset3: Optional[str] = None,
    dataset_similarity: Optional[str] = None,
    dataset_partition: Optional[str] = None,
    dataset_similarity_partition: Optional[str] = None,
    test_subset_reference_partitions: Optional[str] = None,
    preserve_test: bool = False,
    structures_dir: Optional[str] = None,
    omit_structurally_unknown: bool = False,
    foldseek_metric: str = 'pident',
    exp_codes: Optional[str] = None,
) -> None:
    """
    Create dataset splits based on specified criteria.

    Parameters:
        split_type (argument)
            One of:
            - random                 : random train/val/test split
            - sequence_similarity    : split using sequence identity thresholds (MMseqs by default; CD-HIT also supported)
            - structural_similarity  : split using structure similarity thresholds (requires Foldseek and structures)
            - similarity_stratified  : random train/val/test split plus combined sequence+structure test bucketing
            - temporal               : split by time using two dataset releases (needs --dataset-2)
            - temporal_similarity_stratified : temporal NK/LK bucketing from either two releases or an already split temporal benchmark
            - species                : split by species (needs --species, optional --test-species)

        --dataset TEXT (required)
            Name of the dataset folder under <data_root>/benchmarks/ that contains dataset.json.

        --dataset-2 TEXT
            Name of the second dataset folder under <data_root>/benchmarks/.
            Required for temporal splits and optional for temporal_similarity_stratified
            when --dataset already exposes saved train/val/test partitions with
            temporal NK/LK metadata.

        --dataset-similarity TEXT
            Reference dataset used to compute similarity against for subset-only
            sequence_similarity or structural_similarity runs.

        --dataset-partition [train|val|test]
            Optional partition of --dataset when the source dataset already contains split metadata.

        --dataset-similarity-partition TEXT
            Optional partition of --dataset-similarity, or of --dataset when
            --dataset-similarity is omitted. Comma-separated values are allowed
            for reference selection, for example `train,val`.

        --test-subset-reference [train|train,val]
            For generated sequence_similarity, structural_similarity, and
            similarity_stratified splits, compute test subset membership
            against only the generated train set or against train+val together.
            This does not affect the primary split itself; it only changes how
            test subset novelty is scored.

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

        --num-workers INTEGER
            Number of parallel workers used by similarity filtering/search.
            Applies to sequence_similarity, structural_similarity, and
            temporal_similarity_stratified, and similarity_stratified. Default: 8.

        --thresholds COMMA_SEPARATED_STRING
            Similarity thresholds for the sequence or structure similarity splits.
            You can pass multiple comma-separated values, e.g.:
            --thresholds 0.4,0.5,0.6
            Default: 0.4,0.5,0.7,0.95
            For --sequence-backend cdhit, the supported range is 0.4 to 1.0.
            For --sequence-backend mmseqs, the supported range is 0 to 1.0.

        --sequence-backend [cdhit|mmseqs]
            Backend for sequence_similarity splits.
            Use mmseqs for a faster alternative on larger datasets.

        --species TEXT
            Species name (or taxon) for the species split (train/val source).

        --test-species TEXT
            Species name (or taxon) for the species split (test target).

        Notes:
            - structural_similarity: requires Foldseek installed and accessible (and structures present).
            - similarity_stratified: requires --structures-dir and uses MMseqs +
              Foldseek tm_score to bucket the generated test set into easy,
              remote, intermediate, and hard.
            - temporal: requires --dataset-2, which should be another dataset folder with its own dataset.json.
            - temporal_similarity_stratified: requires --structures-dir. You can either pass
              --dataset and --dataset-2 as two releases, or pass a single already split
              temporal benchmark such as profuse-cafa5. It always uses Foldseek tm_score
              and fixed NK bucket thresholds. By default, proteins without a usable
              structure are retained with struct_max_to_reference=0.0; use
              --omit-structurally-unknown to drop them from the test split.

    Examples:
        - Random split (uses defaults: 10% test, 10% val)
        profuse create-split random --dataset exp_seq_only
        # NOT IMPLEMENTED

        - Random split that preserves the existing test partition
        profuse create-split random --dataset cafa3_s50 --preserve-test --output data/benchmarks/cafa3_s50_random

        - Sequence-similarity split with custom thresholds
        profuse create-split sequence_similarity --dataset exp_seq_only --thresholds 0.6,0.5,0.9

        - Sequence-similarity split using MMseqs
        profuse create-split sequence_similarity --dataset exp_seq_only --sequence-backend mmseqs

        - Sequence subsets for an existing benchmark test split against train
        profuse create-split sequence_similarity --dataset cafa3 --dataset-partition test --dataset-similarity-partition train

        - Sequence subsets for an existing benchmark test split against train+val
        profuse create-split sequence_similarity --dataset cafa3 --dataset-partition test --dataset-similarity-partition train,val

        - Build a new structural split but score test subsets against train+val
        profuse create-split structural_similarity --dataset pdb_only --structures-dir path/to/structures --test-subset-reference train,val

        - Structural-similarity split (requires structures + Foldseek)
        profuse create-split structural_similarity --dataset pdb_only --thresholds 0.6,0.5,0.9
        # NOT IMPLEMENTED

        - Temporal split between two releases
        profuse create-split temporal --dataset exp_seq_only --dataset-2 exp_seq_only_next

        - Temporal similarity stratified split with fixed NK/LK buckets
        profuse create-split temporal_similarity_stratified --dataset exp_seq_only --dataset-2 exp_seq_only_next --structures-dir path/to/structures

        - Temporal similarity stratified buckets on an existing temporal benchmark
        profuse create-split temporal_similarity_stratified --dataset profuse-cafa5 --structures-dir path/to/structures

        - Temporal similarity stratified buckets excluding proteins without usable structures
        profuse create-split temporal_similarity_stratified --dataset profuse-cafa5 --structures-dir path/to/structures --omit-structurally-unknown

        - Non-temporal combined similarity buckets
        profuse create-split similarity_stratified --dataset exp_seq_only --structures-dir path/to/structures

        - Species split (train on one species, test on another)
        profuse create-split species --dataset exp_seq_only --species "..." --test-species "..."
        If --test-species is omitted, all non-source species are used as test.
    """

    from omegaconf import OmegaConf
    from profuse.create_split import build_split_strategy_and_runner
    from profuse.data.split import run_split_from_paths
    from pathlib import Path

    _configure_profuse_logging()
    logger.info(
        "Starting create-split: split_type=%s dataset=%s output=%s preserve_test=%s "
        "dataset_partition=%s dataset_similarity_partition=%s test_subset_reference=%s sequence_backend=%s",
        split_type,
        dataset,
        output_path or "auto",
        preserve_test,
        dataset_partition or "none",
        dataset_similarity_partition or "none",
        test_subset_reference_partitions,
        sequence_backend,
    )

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
            if sequence_backend == "cdhit":
                if normalized < 0.4 or normalized > 1.0:
                    raise click.BadParameter(
                        "For --sequence-backend cdhit, thresholds must be in [0.4, 1.0] or [40, 100].",
                        param_hint="--thresholds",
                    )
            elif normalized <= 0.0 or normalized > 1.0:
                raise click.BadParameter(
                    "For --sequence-backend mmseqs, thresholds must be in (0, 1.0] or (0, 100].",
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
    effective_test_subset_reference_partitions = (
        "train,val" if split_type == "similarity_stratified" else "train"
    )
    if test_subset_reference_partitions is not None:
        effective_test_subset_reference_partitions = test_subset_reference_partitions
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

    shared_cfg = OmegaConf.create(
        {
            "datasets": {
                "paths": [p for p in [resolved_dataset, resolved_dataset2, resolved_dataset3] if p is not None],
                "similarity_path": resolved_similarity_dataset,
                "partition": effective_dataset_partition,
                "similarity_partition": dataset_similarity_partition,
            },
            "split": {
                "type": split_type,
                "preserve_test": preserve_test,
                "test_ratio": effective_test_ratio,
                "val_ratio": val_ratio,
                "seed": seed,
                "thresholds": processed_thresholds,
                "sequence_backend": sequence_backend,
                "test_subset_reference_partitions": effective_test_subset_reference_partitions,
                "species": species,
                "test_species": test_species,
                "structures_dir": str(structures_dir) if structures_dir is not None else None,
                "foldseek_metric": foldseek_metric,
                "omit_structurally_unknown": omit_structurally_unknown,
                "protein_ids": True,
                "annotations": True,
                "annotation_format": "cafa5",
                "sequences": True,
                "num_workers": num_workers,
                "exp_codes": exp_codes,
            },
        }
    )

    _ensure_split_backend_available(split_type, sequence_backend=sequence_backend)
    try:
        strategy, runner_cfg = build_split_strategy_and_runner(shared_cfg, output_dir)
    except ValueError as exc:
        raise click.BadParameter(str(exc)) from exc

    # Run & save
    run_split_from_paths(strategy, runner_cfg)
    logger.info("Split creation complete: split_type=%s output=%s", split_type, output_dir)
    click.echo(f"Split saved to: {output_dir}")

@cli.command()
@click.argument("baseline_type", type=click.Choice(["naive", "blast", "diamond", "mmseqs2", "foldseek"]))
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
    type=click.Choice(
        [
            "best_hit",
            "bitscore",
            "bitscore_identity",
            "tm_score",
            "max_tm_score",
            "s1_bitscore",
            "s2_bitscore_identity",
        ]
    ),
    default="best_hit",
    help="GO term transfer method",
)
@click.option("--k", default=5, type=int, help="Number of top hits to consider")
@click.option("--e-value", default=1e-3, type=float, help="E-value threshold (for BLAST/DIAMOND)")
@click.option(
    "--sensitivity",
    type=click.Choice(
        [
            "default",
            "fast",
            "mid-sensitive",
            "sensitive",
            "more-sensitive",
            "very-sensitive",
            "ultra-sensitive",
        ]
    ),
    default="sensitive",
    help="Sensitivity mode (for DIAMOND/MMSeqs2). 'default' = DIAMOND's default mode, no flag (DIAMOND only).",
)
@click.option("--blast-exe", default="blastp", help="BLAST executable name")
@click.option("--diamond-exe", default="diamond", help="DIAMOND executable name")
@click.option("--mmseqs-exe", default="mmseqs", help="MMSeqs2 executable name")
@click.option("--foldseek-exe", default="foldseek", help="Foldseek executable name")
@click.option(
    "--foldseek-sensitivity",
    default=9.5,
    type=float,
    show_default=True,
    help="Foldseek sensitivity (-s)",
)
@click.option(
    "--structure-suffix",
    default=".pdb",
    show_default=True,
    help="Structure suffix used when staging Foldseek query/train files",
)
@click.option(
    "--foldseek-similarity-metric",
    type=click.Choice(["pident", "tm_score"]),
    default="pident",
    show_default=True,
    help="Structural metric exposed by Foldseek",
)
@click.option(
    "--structures-dir",
    type=click.Path(path_type=Path, exists=True, file_okay=False),
    help="Structure root used to resolve dataset structure files for Foldseek",
)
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
    foldseek_exe: str,
    foldseek_sensitivity: float,
    structure_suffix: str,
    foldseek_similarity_metric: str,
    structures_dir: Optional[Path],
    random_seed: int,
):
    """
    Train and evaluate baseline protein function prediction models.

    Uses ProteinDatasetManager for CAFA5/PDBch/JSON datasets, and falls back to
    manual loading for pickle datasets.

    - If the dataset has 'split' metadata (train/val/test), that is used.
    - Otherwise, a train/test split (10%) is created from the loaded data.

    The command trains one of the baselines (naive, blast, diamond, mmseqs2, foldseek)
    and generates GO-term predictions with scores for proteins from the test split,
    saving them to CSV.

    Parameters:
        baseline_type (argument)
            One of: naive, blast, diamond, mmseqs2, foldseek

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

        --scoring-scheme [best_hit|bitscore|bitscore_identity|tm_score|max_tm_score]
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

        --foldseek-exe TEXT
            Foldseek executable name (default: foldseek)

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

    _configure_profuse_logging()
    logger.info(
        "Starting train-baseline: baseline_type=%s dataset=%s output=%s aspect=%s dataset_name=%s",
        baseline_type,
        dataset_path,
        output_path,
        aspect,
        dataset_name or "none",
    )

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


    logger.info("Dataset loaded and ready.")

    train_dataset = ProteinDataset.from_records(mgr.get_split_records("train"))
    val_dataset = ProteinDataset.from_records(mgr.get_split_records("val"))
    test_dataset = ProteinDataset.from_records(mgr.get_split_records("test"))

    # Fallback logic for missing splits
    if test_dataset.get_total_proteins() == 0 and val_dataset.get_total_proteins() > 0:
        logger.warning(
            "No test dataset available; using validation dataset for evaluation "
        )
        # Use current val as test; build a new val from combined train data
        test_dataset = val_dataset
    elif val_dataset.get_total_proteins() == 0:
        logger.warning(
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

    logger.info("Train dataset size: %d", len(train_dataset.records))
    logger.info("Test dataset size: %d", len(test_dataset.records))

    scoring_scheme = _BASELINE_SCORING_ALIASES.get(scoring_scheme, scoring_scheme)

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
        foldseek_exe=foldseek_exe,
        foldseek_sensitivity=foldseek_sensitivity,
        structure_suffix=structure_suffix,
        similarity_metric=foldseek_similarity_metric,
        work_dir=str(output_path / "baseline_artifacts"),
        db_basename="database",
    )

    logger.info("Baseline config: %s", baseline_cfg.to_dict())
    model = create_baseline(baseline_cfg)

    if baseline_type == "foldseek":
        structures_root = structures_dir or getattr(mgr, "root", None) or Path(dataset_path)
        if not hasattr(model, "prepare_dataset_structure_dirs"):
            raise click.ClickException(
                "Foldseek baseline was created without structure staging support."
            )
        model.prepare_dataset_structure_dirs(
            train_dataset,
            test_dataset,
            structures_dir=structures_root,
            structure_suffix=structure_suffix,
        )

    logger.info("Training %s baseline", baseline_type)
    model.train(train_dataset)
    logger.info("Baseline training completed")

    logger.info("Generating predictions for %d test proteins", len(test_dataset.records))

    predictions = model.evaluate_dataset(
        dataset=test_dataset,
        with_scores=True,
        num_workers=8,  # or 0/1 for sequential
    )

    df = pd.DataFrame(predictions, columns=["protein_id", "go_term_id", "score"])


    output_path.mkdir(parents=True, exist_ok=True)

    output_file = output_path / f"{baseline_cfg.baseline_type}_predictions.csv"
    df.to_csv(output_file, index=False)

    logger.info(
        "Predictions saved to %s (rows=%d test_proteins=%d)",
        output_file,
        len(predictions),
        len(test_dataset.records),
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


def _parse_multi_value_option(values: Sequence[str]) -> List[str]:
    parsed: List[str] = []
    seen = set()
    for raw in values:
        for item in str(raw).split(","):
            value = item.strip()
            if not value or value in seen:
                continue
            parsed.append(value)
            seen.add(value)
    return parsed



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
@click.option(
    "--test-subset-manifest",
    type=click.Path(path_type=Path, exists=True, dir_okay=False, readable=True),
    help="Path to a test subset manifest CSV such as test.csv with columns like uid,seq_40,seq_50.",
)
@click.option(
    "--test-subset",
    "test_subsets",
    multiple=True,
    help="Subset column(s) from the test subset manifest to evaluate. May be passed multiple times or as comma-separated values. Defaults to all manifest columns.",
)
@click.option("--threshold-split", type=click.Choice(["val", "test"]), default=None, help="Optional secondary split used to choose best taus. Main evaluation stays on the primary split; rows at secondary-split taus are saved as metrics_best_tau_<split>.csv. Requires a dataset or benchmark ground-truth source with explicit splits.")
@click.option(
    "--threshold-predictions",
    type=click.Path(exists=True),
    default=None,
    help="Optional prediction file or directory used only for threshold selection on --threshold-split. "
    "When evaluating multiple prediction files, filenames must match the main predictions.",
)
@click.option("--save-dir", help="Path to save evaluation results")
@click.option("--term-filters", type=str, help="Create term-slice evaluations by property range. Format: 'property:min-max;property:min-max' (half-open; 'min-min' selects an exact value). Supported properties: frequency (training proteins per term, from the benchmark's train split or --train-annotations), support (positives in the evaluated ground truth), ic (Information Accretion; mapped to IA internally), depth. Example: 'frequency:10-20;frequency:20-max' or 'ia:0-0;ia:0-1;ia:1-max'.")
@click.option("--train-annotations", type=click.Path(exists=True), default=None, help="Training annotations for 'frequency' term filters: a '<protein> <go_term>' file or a benchmark/dataset directory. Defaults to the train split of the evaluated benchmark.")
@click.option("--plot", is_flag=True, help="Generate visualization plots after evaluation")
def evaluate(ground_truth: str, predictions: str, go_obo: str, go_obo_version: str, ia_file: str, valid_rel: str, allow_orphans: bool, max_terms: int, propagate_mode: str, th_step: float, norm: str, n_cpu: int, exclude_generic: bool, exclude_terms: str, filter_by_predictions: bool, test_subset_manifest: Optional[Path], test_subsets: Sequence[str], threshold_split: Optional[str], threshold_predictions: Optional[str], save_dir: Optional[str], term_filters: Optional[str], train_annotations: Optional[str], plot: bool):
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
            Note: requires PID overlap between the threshold predictions and the threshold split.
            Flat annotation files cannot provide a distinct validation/test split here.
        --threshold-predictions:
            Optional prediction file or directory used only for threshold selection.
            This is useful when validation and test predictions are stored separately.
        --term-filters:
            Build additional term-sliced evaluations.
            Format: 'property:min-max;property:min-max'
            Supported properties: `frequency` (training proteins per term; needs
            --train-annotations for flat ground-truth files), `support` (positives in
            the evaluated ground truth), `ic` (Information Accretion; mapped to IA
            internally), `depth`. Ranges are half-open; "ia:0-0" selects IA == 0.
            Example: "ic:0-5;ic:5-max" or "depth:0-3;depth:3-max"
        --train-annotations:
            '<protein> <go_term>' file or benchmark/dataset directory whose train
            split defines `frequency` for term filters.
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

        # Evaluate all subset columns from a split manifest
        profuse evaluate cafa3-s50 predictions.tsv --go-obo-version 2024-01-01 \\
            --test-subset-manifest data/benchmarks/cafa3-s50_seq_subsets/test.csv --save-dir results/

        # Evaluate only selected protein subsets and compose them with term filters
        profuse evaluate cafa3-s50 predictions.tsv --go-obo-version 2024-01-01 \\
            --test-subset-manifest data/benchmarks/cafa3-s50_seq_subsets/test.csv \\
            --test-subset seq_40 --test-subset seq_50 --term-filters "ic:0-5;ic:5-max"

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
            
        # Evaluation with term filtering by training-frequency ranges
        profuse evaluate ground_truth.tsv predictions.tsv \\
            --train-annotations train_annotations.tsv \\
            --term-filters "frequency:0-100;frequency:100-max"
    """

    from profuse.evaluation import Evaluator, EvaluationValidator
    from profuse.evaluation.downloader import EvaluationDownloader

    _configure_profuse_logging()
    output_root = Path(save_dir) if save_dir else _default_eval_output_root(predictions)
    if threshold_predictions and not threshold_split:
        raise click.BadParameter("--threshold-predictions requires --threshold-split.")
    logger.info("Starting evaluation")
    logger.info(
        "Evaluation request: ground_truth=%s predictions=%s threshold_predictions=%s output=%s threshold_split=%s plot=%s",
        ground_truth,
        predictions,
        threshold_predictions or "reuse-main",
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
    resolved_ia_file = resolve_evaluation_ia_file(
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
            threshold_predictions=threshold_predictions,
            exclude_terms=exclude_terms.split(",") if exclude_terms else None,
            filter_by_predictions=filter_by_predictions,
            test_subset_manifest=test_subset_manifest,
            test_subsets=_parse_multi_value_option(test_subsets),
            train_annotations=train_annotations,
        )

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
@click.option(
    "--test-subset-manifest",
    type=click.Path(path_type=Path, exists=True, dir_okay=False, readable=True),
    help="Path to a test subset manifest CSV such as test.csv with columns like uid,seq_40,seq_50.",
)
@click.option(
    "--test-subset",
    "test_subsets",
    multiple=True,
    help="Subset column(s) from the test subset manifest to evaluate. May be passed multiple times or as comma-separated values. Defaults to all manifest columns.",
)
@click.option("--threshold-split", type=click.Choice(["val", "test"]), default=None, help="Optional secondary split used to choose best taus. Main evaluation stays on --split; rows at secondary-split taus are saved as metrics_best_tau_<split>.csv.")
@click.option(
    "--threshold-predictions",
    type=click.Path(exists=True),
    default=None,
    help="Optional prediction file or directory used only for threshold selection on --threshold-split. "
    "When evaluating multiple prediction files, filenames must match the main predictions.",
)
@click.option("--save-dir", help="Path to save evaluation results")
@click.option("--term-filters", type=str, help="Create term-slice evaluations by property range. Format: 'property:min-max;property:min-max' (half-open; 'min-min' selects an exact value). Supported properties: frequency (training proteins per term, from the benchmark's train split or --train-annotations), support (positives in the evaluated ground truth), ic (Information Accretion; mapped to IA internally), depth. Example: 'frequency:10-20;frequency:20-max' or 'ia:0-0;ia:0-1;ia:1-max'.")
@click.option("--train-annotations", type=click.Path(exists=True), default=None, help="Training annotations for 'frequency' term filters: a '<protein> <go_term>' file or a benchmark/dataset directory. Defaults to the train split of the evaluated benchmark.")
@click.option("--plot", is_flag=True, help="Generate visualization plots after evaluation")
def run(name: str, predictions: str, go_obo: str, go_obo_version: str, ia_file: str, split: str, valid_rel: str, allow_orphans: bool, max_terms: int, propagate_mode: str, th_step: float, norm: str, n_cpu: int, exclude_generic: bool, exclude_terms: str, filter_by_predictions: bool, test_subset_manifest: Optional[Path], test_subsets: Sequence[str], threshold_split: Optional[str], threshold_predictions: Optional[str], save_dir: Optional[str], term_filters: Optional[str], train_annotations: Optional[str], plot: bool):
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
            Optional secondary split to pick best taus
            (for example, choose taus on val and apply them to --split=test outputs).
            Main split metrics are still computed normally; threshold-selected rows are
            exported to `metrics_best_tau_<split>.csv`.
            Note: requires PID overlap between the threshold predictions and the threshold split.
        --threshold-predictions TEXT
            Optional prediction file or directory used only for threshold selection.
            This is useful when validation and test predictions are stored separately.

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

        # Evaluate benchmark predictions across sequence subsets from test.csv
        profuse benchmark run cafa3-s50 predictions.tsv --save-dir results/ \\
            --test-subset-manifest data/benchmarks/cafa3-s50_seq_subsets/test.csv
    """
    from profuse.evaluation import Evaluator, EvaluationValidator

    _configure_profuse_logging()
    output_root = Path(save_dir) if save_dir else _default_eval_output_root(predictions)
    if threshold_predictions and not threshold_split:
        raise click.BadParameter("--threshold-predictions requires --threshold-split.")
    logger.info("Starting benchmark evaluation")
    logger.info(
        "Benchmark request: benchmark=%s split=%s predictions=%s threshold_predictions=%s output=%s threshold_split=%s plot=%s",
        name,
        split,
        predictions,
        threshold_predictions or "reuse-main",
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
            threshold_predictions=threshold_predictions,
            split=split,
            test_subset_manifest=test_subset_manifest,
            test_subsets=_parse_multi_value_option(test_subsets),
            train_annotations=train_annotations,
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
@click.option("--latex", "print_latex", is_flag=True, help="Print LaTeX tables for the benchmark statistics")
@click.option(
    "--latex-output",
    type=click.Path(path_type=Path, dir_okay=False, writable=True),
    help="Write LaTeX tables for the benchmark statistics to a .tex file",
)
@click.option(
    "--subsets-dir",
    type=click.Path(path_type=Path, file_okay=False, exists=True, readable=True),
    help=(
        "Directory with subset ID files (e.g. test_lt_40.txt) to include as "
        "additional rows. Requires --propagate to use the same pipeline as training."
    ),
)
def show(
    name,
    refresh: bool,
    propagate: bool,
    go_obo: str,
    go_obo_version: str,
    print_latex: bool,
    latex_output: Optional[Path],
    subsets_dir: Optional[Path],
):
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

        --latex
            Print copy-paste-ready LaTeX tables in addition to the text report

        --latex-output PATH
            Save copy-paste-ready LaTeX tables to a .tex file
    
    Examples:
        # Show cached statistics for CAFA5
        profuse benchmark show cafa5
        
        # Recalculate and show fresh statistics
        profuse benchmark show cafa5 --refresh
        
        # Show statistics with GO propagation
        profuse benchmark show cafa5 --propagate

        # Save LaTeX tables for a manuscript
        profuse benchmark show cafa5 --latex-output cafa5_dataset_stats.tex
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
                loader_fn=benchmark_spec.loader_fn,
                subsets_dir=Path(subsets_dir) if subsets_dir is not None else None,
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

    # Display comprehensive statistics from the same manager-processing path used by training.
    click.echo(f"\nDataset Statistics (Manager-Processed):")
    click.echo("  Source: ProteinDatasetManager load path used for training")
    click.echo("  GO Processing: aspect fixing and propagation are applied when a GO OBO file is available")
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

    if getattr(stats, "support_thresholds", None):
        click.echo(f"\n  Support-Threshold Variants:")
        ordered_support = sorted(
            stats.support_thresholds.items(),
            key=lambda item: int(item[1].get("support_threshold", 0)),
        )
        for label, support_stats in ordered_support:
            threshold = support_stats.get("support_threshold", label.lstrip("s"))
            click.echo(
                f"    S{threshold}: {support_stats.get('total_annotations', 0):,} annotations, "
                f"avg {support_stats.get('avg_annotations_per_protein', 0.0):.2f}/protein"
            )
            for aspect in ['MFO', 'BPO', 'CCO']:
                ann_count = support_stats.get("annotations_by_aspect", {}).get(aspect, 0)
                term_count = support_stats.get("unique_terms_by_aspect", {}).get(aspect, 0)
                protein_count = support_stats.get("proteins_by_aspect", {}).get(aspect, 0)
                if ann_count or term_count or protein_count:
                    click.echo(
                        f"      {aspect}: {term_count:,} terms, "
                        f"{protein_count:,} proteins, {ann_count:,} annotations"
                    )
    
    # Apply GO propagation if requested
    if propagate:
        click.echo(f"\n{'=' * 80}")
        click.echo("Recomputing Manager-Processed Statistics With GO Propagation...")
        click.echo(f"{'=' * 80}")
        
        # Resolve GO OBO file
        resolved_go_obo = EvaluationDownloader.download_go_obo(
            go_obo=go_obo,
            go_obo_version=go_obo_version
        )
        
        # If no GO OBO provided, check for bundled file
        if resolved_go_obo is None:
            bundled_obo = _resolve_bundled_or_variant_go_obo(dataset_dir)
            if bundled_obo is None:
                click.echo("Error: No GO OBO file found. Provide --go-obo or --go-obo-version")
                click.echo("Skipping propagation analysis.")
                resolved_go_obo = None
            else:
                resolved_go_obo = str(bundled_obo)
                click.echo(f"Using bundled GO OBO: {bundled_obo}")
        
        if resolved_go_obo:
            try:
                from profuse.data.dataset_manager import ProteinDatasetManager
                from profuse.data.goontology import GOOntology
                
                # Store cached manager-processed stats before recomputing with the requested GO OBO.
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
                
                # Display recomputed manager-processed statistics
                click.echo(f"\nDataset Statistics (Manager-Processed With Requested GO OBO):")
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
                click.echo(f"\n  Difference From Cached Manager-Processed Stats:")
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
                click.echo(f"\n  Saving manager-processed statistics to cache...")
                stats.total_annotations = prop_stats.total_annotations
                stats.avg_annotations_per_protein = prop_stats.avg_annotations_per_protein
                stats.annotations_by_aspect = prop_stats.annotations_by_aspect
                stats.unique_terms_by_aspect = prop_stats.unique_terms_by_aspect
                stats.proteins_by_aspect = prop_stats.proteins_by_aspect
                stats.splits = prop_stats.split_stats

                # Fallback for datasets whose splits live in train.txt/val.txt/test.txt
                # rather than dataset.metadata["splits"]: recompute through the manager
                # so Train/Val/Test rows still appear in the propagated table.
                if not stats.splits:
                    from profuse.data.benchmarks.stats_cache import _split_stats_dict_from_manager
                    split_summary = mgr.compute_all_split_statistics()
                    if isinstance(split_summary, dict) and split_summary:
                        stats.splits = _split_stats_dict_from_manager(split_summary)

                # Optional: append per-subset rows from subsets_dir
                if subsets_dir is not None:
                    from profuse.data.benchmarks.stats_cache import compute_subset_split_stats
                    subset_stats = compute_subset_split_stats(dataset, Path(subsets_dir))
                    if subset_stats:
                        stats.splits = {**stats.splits, **subset_stats}
                        click.echo(
                            f"  - Added {len(subset_stats)} subset rows from {subsets_dir}"
                        )

                # Save updated stats to cache
                stats_cache.set(name, stats)
                click.echo(f"  - Manager-processed statistics saved to cache")
                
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

    if getattr(stats, "similarity_subsets", None):
        def _format_counts(counts):
            return ", ".join(f"{key}: {value:,}" for key, value in counts.items())

        click.echo(f"\nSimilarity Subsets:")
        manifests = stats.similarity_subsets.get("manifests", {})
        for manifest_name, manifest_stats in sorted(manifests.items()):
            click.echo(
                f"  Manifest {manifest_name}: "
                f"{manifest_stats.get('protein_count', 0):,} proteins"
            )
            counts = manifest_stats.get("column_counts", {})
            if counts:
                click.echo(f"    Columns: {_format_counts(counts)}")

        metadata_stats = stats.similarity_subsets.get("metadata", {})
        for split_type, split_stats in sorted(metadata_stats.items()):
            click.echo(f"  {split_type}: {split_stats.get('protein_count', 0):,} proteins")
            if split_stats.get("sequence_bin_counts"):
                click.echo(f"    Sequence bins: {_format_counts(split_stats['sequence_bin_counts'])}")
            if split_stats.get("structure_bin_counts"):
                click.echo(f"    Structure bins: {_format_counts(split_stats['structure_bin_counts'])}")
            if split_stats.get("combined_bucket_counts"):
                click.echo(f"    Buckets: {_format_counts(split_stats['combined_bucket_counts'])}")
            if split_stats.get("sequence_difficulty_counts"):
                click.echo(f"    Sequence difficulty: {_format_counts(split_stats['sequence_difficulty_counts'])}")
            if split_stats.get("structure_difficulty_counts"):
                click.echo(f"    Structure difficulty: {_format_counts(split_stats['structure_difficulty_counts'])}")
            if split_stats.get("structure_score_missing_count"):
                click.echo(
                    f"    Missing structure scores: "
                    f"{split_stats['structure_score_missing_count']:,}"
                )

        subset_files = stats.similarity_subsets.get("subset_files", {})
        if subset_files:
            counts = {
                name: subset_stats.get("protein_count", 0)
                for name, subset_stats in sorted(subset_files.items())
            }
            click.echo(f"  Subset files: {_format_counts(counts)}")
    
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

    if print_latex or latex_output:
        from profuse.data.benchmarks.stats_cache import (
            format_benchmark_stats_latex,
            write_benchmark_stats_latex,
        )

        if latex_output:
            written_path = write_benchmark_stats_latex(stats, latex_output)
            click.echo(f"\nLaTeX statistics written to: {written_path}")

        if print_latex:
            click.echo(f"\nLaTeX Statistics:")
            click.echo(format_benchmark_stats_latex(stats))
    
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
    
    _configure_profuse_logging()

    # Parse aspects
    aspect_list = [a.strip().upper() for a in aspects.split(',')]
    
    # Validate aspects
    valid_aspects = {'MFO', 'BPO', 'CCO'}
    for aspect in aspect_list:
        if aspect not in valid_aspects:
            logger.error("Invalid aspect '%s'. Must be one of: MFO, BPO, CCO", aspect)
            return
    
    logger.info("Collecting predictions for aspects: %s", ", ".join(aspect_list))
    logger.info("Baseline type: %s", baseline_type)
    logger.info("Searching in: %s", predictions_dir)
    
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
            logger.warning("No prediction files found for aspect %s", aspect)
            continue
        
        # Select file with highest counter
        selected_file, counter = max(matching_files, key=lambda x: x[1])
        logger.info("%s: selected %s (counter=%d)", aspect, selected_file.name, counter)
        
        # Read the prediction file
        try:
            df = pd.read_csv(selected_file)
            if len(df) == 0:
                logger.warning("%s is empty", selected_file.name)
            else:
                collected_dfs.append(df)
                logger.info("Loaded %d predictions from %s", len(df), selected_file)
        except Exception as e:
            logger.error("Error reading %s: %s", selected_file, e)
            continue
    
    if not collected_dfs:
        logger.error("No prediction files were successfully loaded")
        return
    
    # Combine all dataframes
    combined_df = pd.concat(collected_dfs, ignore_index=True)
    logger.info("Total predictions collected: %d", len(combined_df))
    
    # Determine output path
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / output
    else:
        output_path = Path(output)
    
    # Save without header
    combined_df.to_csv(output_path, index=False, header=False)
    
    logger.info(
        "Submission file saved to %s (rows=%d columns=%d, no header)",
        output_path,
        len(combined_df),
        len(combined_df.columns),
    )


def _get_data_root():
    """Lazy import helper for get_data_root"""
    from profuse.data.utils import get_data_root

    return get_data_root()


def _resolve_bundled_or_variant_go_obo(benchmark_root: Path) -> Optional[Path]:
    """Find a benchmark OBO, including sibling-base OBOs for derived variants."""
    for candidate in (
        benchmark_root / "go.obo",
        benchmark_root / "go-basic.obo",
    ):
        if candidate.exists():
            return candidate

    for suffix in (
        "_seqsim_s30_tv",
        "_seqsim_tv",
        "_random_tv",
    ):
        if benchmark_root.name.endswith(suffix):
            base_root = benchmark_root.with_name(benchmark_root.name[: -len(suffix)])
            for candidate in (
                base_root / "go.obo",
                base_root / "go-basic.obo",
            ):
                if candidate.exists():
                    return candidate

    return None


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
            click.echo(f"Using local benchmark directory: {benchmark_root}")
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
        bundled = _resolve_bundled_or_variant_go_obo(benchmark_root)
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
                mgr = load_dataset_for_ia(
                    dataset_ref=benchmark_root if is_local_dir else name,
                    go_obo_path=go_obo_path,
                    download_if_missing=not is_local_dir,
                )
                train_records = mgr.get_split_records("train")
                if not train_records:
                    raise ValueError(
                        f"Benchmark '{name}' does not expose a train split, so IA fallback could not be computed."
                    )

                ia_path = compute_ia_from_dataset_records(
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