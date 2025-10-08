import click
from typing import List, Optional
from pathlib import Path


@click.group(invoke_without_command=True)
@click.pass_context
def cli(ctx):
    """ProFuSE: A Benchmarking Library for Structure-based Protein Function Prediction"""
    if ctx.invoked_subcommand is None:
        click.echo("ProFuSE v1.0 - Use 'profuse --help' for commands")
        ctx.exit()


@cli.command()
@click.option("--uniprot-version", help="UniProt release version (e.g., 2023_01)")
@click.option("--go-version", help="GO release version (e.g., 2024-11-03)")
@click.option("--goa-version", help="GOA release version (e.g., 2024-01-01)")
@click.option("--dataset-file", help="Path to existing protein dataset file (JSON or pickle)")
@click.option("--cafa5", is_flag=True, help="Download CAFA5 dataset")
@click.option("--blast-knn", is_flag=True, help="Download BlastKNN dataset")
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path, file_okay=False),
    default=lambda: _get_data_root() / "raw",
    show_default="data/raw (or $PROFUSE_DATA_DIR/raw if set)",
    help="Where raw downloads will be stored.",
)
@click.option(
    "--structure-format",
    default="pdb",
    type=click.Choice(["pdb", "mmcif", "cif", "bcif"]),
    help="Structure format for PDB downloads",
)
@click.option(
    "--max-workers", default=8, type=int, help="Number of parallel workers for structure downloads"
)
@click.option(
    "--evidence-codes", help="GO evidence codes to filter (comma-separated, e.g., EXP,IDA,IPI)"
)
@click.option("--afdb-version", default=4, type=int, help="AlphaFold DB version")
@click.option(
    "--dataset-name",
    help="Name for the dataset (used to store filtered annotations for profuse create_dataset)",
)
@click.pass_context
def download_dataset(
    ctx,
    uniprot_version: Optional[str],
    go_version: Optional[str],
    goa_version: Optional[str],
    dataset_file: Optional[str],
    output_dir: str,
    cafa5: bool,
    blast_knn: bool,
    structure_format: str,
    max_workers: int,
    afdb_version: int,
    evidence_codes: Optional[str],
    dataset_name: Optional[str],
):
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

        --cafa5
            Downloads the CAFA5 benchmark dataset.

        --blast-knn
            Downloads the BlastKNN dataset.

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

    Examples:
        - Download UniProt data
        profuse download-dataset --uniprot-version 2024_04

        - Download GO data
        profuse download-dataset --go-version 2024-11-03

        - Download GOA data
        profuse download-dataset --goa-version 2023-12-04

        - Download CAFA5 dataset
        profuse download-dataset --cafa5

        - Download BLAST KNN dataset
        profuse download-dataset --blast-knn

        - Download structures from existing dataset
        profuse download-dataset --dataset-file data/benchmarks/datasets/dataset.json

        - Download UniProt data, filter by evidence codes, store the filtered annotations in the dataset for future use
        profuse download-dataset --uniprot-version 2024_04 --evidence-codes "EXP,IDA" --dataset-name my_dataset

        - Download everything
        profuse download-dataset --uniprot-version 2024_04 --go-version 2024-11-03 --dataset-file data/benchmarks/datasets/dataset.json
    """
    if not any([uniprot_version, go_version, dataset_file, goa_version, cafa5, blast_knn]):
        click.echo(ctx.get_help())
        ctx.exit()

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    click.echo(f"Downloading data to {output_path}")

    # Step 1: - Download required data
    if uniprot_version:
        click.echo(f"Step 1: Downloading UniProt data (version {uniprot_version})...")

        from profuse.data.downloaders import UniProtDownloader

        uniprot_dir = output_path / "uniprot" / f"release_{uniprot_version}"
        uniprot_downloader = UniProtDownloader(uniprot_dir)

        evidence_codes_list = None
        if evidence_codes:
            evidence_codes_list = [code.strip().upper() for code in evidence_codes.split(",")]

        uniprot_json_path = uniprot_downloader.download(
            dataset_name=dataset_name,
            version=uniprot_version,
            output_filename=f"uniprot",
            evidence_codes=evidence_codes_list,
        )[0]
        click.echo(f"Downloaded UniProt data to {uniprot_json_path}")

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

    if cafa5:
        click.echo("Step 1: Downloading CAFA5 dataset...")

        from profuse.data.benchmarks.downloader import BenchmarkDownloader

        benchmark_dir = output_path.parent / "benchmarks"
        benchmark_downloader = BenchmarkDownloader(benchmark_dir / "cafa5")

        cafa5_path = benchmark_downloader.download("cafa5")
        click.echo(f"Downloaded CAFA5 data to {cafa5_path}")

    if blast_knn:
        click.echo("Step 1: Downloading BlastKNN dataset...")

        from profuse.data.benchmarks.downloader import BenchmarkDownloader

        benchmark_dir = output_path.parent / "benchmarks"
        benchmark_downloader = BenchmarkDownloader(benchmark_dir / "blast_knn")

        blast_knn_path = benchmark_downloader.download("blast_knn")
        click.echo(f"Downloaded BlastKNN data to {blast_knn_path}")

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
@click.option("--uniprot-version", help="UniProt release version (e.g., 2023_01)")
@click.option("--go-version", help="GO release version (e.g., 2024-11-03)")
@click.option(
    "--evidence-codes", help="GO evidence codes to filter (comma-separated, e.g., EXP,IDA,IPI)"
)
@click.option(
    "--protein-ids-file",
    type=click.Path(path_type=Path, exists=True, dir_okay=False, readable=True),
    help="Path to a file containing UniProt accessions. "
    "Text: one ID per line (comments starting with # are ignored). "
    'CSV: must contain a "uid" column.',
)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path, file_okay=False),
    default=lambda: _get_data_root(),
    show_default="data/ (or $PROFUSE_DATA_DIR/ if set)",
    help="Where files will be stored.",
)
@click.option(
    "--structure-source",
    type=click.Choice(["pdb", "afdb"]),
    help="If set, keep only structures from this source; omit for sequence-only.",
)
@click.option(
    "--extract-pdb-chains",
    is_flag=True,
    help="Extract chain-level sequences for PDB entries (ignored unless structures are used).",
)
@click.option(
    "--download-structures",
    is_flag=True,
    help="Download PDB/AFDB structures referenced by the dataset.",
)
@click.option(
    "--structure-format",
    default="pdb",
    type=click.Choice(["pdb", "mmcif", "cif", "bcif"]),
    help="Structure format for PDB downloads",
)
@click.option("--max-workers", default=8, help="Number of parallel workers for structure downloads")
@click.option("--afdb-version", default=4, help="AlphaFold DB version")
@click.option("--name", required=True, help="Name for the output dataset (used as folder)")
@click.pass_context
def create_dataset(
    ctx,
    uniprot_version: Optional[str],
    go_version: Optional[str],
    evidence_codes: Optional[str],
    protein_ids_file: Optional[Path],
    output_dir: Path,
    name: str,
    structure_source: Optional[str],
    extract_pdb_chains: bool,
    structure_format: str,
    max_workers: int,
    afdb_version: int,
    download_structures: bool,
):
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

        --evidence-codes TEXT
            Comma-separated GO evidence codes to include (e.g., 'EXP,IDA,IPI'). Applies during UniProt parsing.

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

    Examples:
        - Sequence-only dataset with experimental evidence codes
        profuse create-dataset --name exp_seq_only --uniprot-version 2024_04 --go-version 2024-11-03 --evidence-codes EXP,IDA,IPI

        - PDB-only structure dataset (downloads structures)
        profuse create-dataset --name pdb_only --uniprot-version 2024_04 --structure-source pdb --download-structures

        - AlphaFold-only structure dataset (downloads structures)
        profuse create-dataset --name afdb_only --uniprot-version 2024_04 --structure-source afdb --download-structures

        - Full dataset with GO mapping, structure download, chain extraction
        profuse create-dataset --name full_set --uniprot-version 2024_04 --go-version 2024-11-03 --evidence-codes EXP,IDA,IPI --download-structures --extract-pdb-chains
    """

    if not any(
        [
            uniprot_version,
            go_version,
            evidence_codes,
            protein_ids_file,
            structure_source,
            extract_pdb_chains,
            download_structures,
            name,
        ]
    ):
        click.echo(ctx.get_help())
        ctx.exit()

    root_path = Path(output_dir)
    output_path = root_path / "benchmarks" / name

    output_path.mkdir(parents=True, exist_ok=True)

    click.echo(f"Creating dataset in {output_path}")

    sequence_only = structure_source is None and not extract_pdb_chains and not download_structures

    from profuse.data.dataset import ProteinDataset

    # Initialize dataset
    dataset = ProteinDataset()

    # Step 1: Download and process UniProt data
    if uniprot_version or protein_ids_file:
        click.echo("Step 1: Downloading and processing UniProt data...")

        from profuse.data.downloaders import UniProtDownloader

        uniprot_dir = root_path / "raw" / "uniprot" / f"release_{uniprot_version}"
        uniprot_downloader = UniProtDownloader(uniprot_dir)

        # Parse evidence codes
        evidence_codes_list = None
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

        # Download UniProt data
        dataset = uniprot_downloader.download(
            version=uniprot_version,
            evidence_codes=evidence_codes_list,
            dataset_name=name,
            output_filename=f"uniprot_{uniprot_version}",
            extract_pdb_chains=extract_pdb_chains,
        )[1]

        # If protein IDs are specified, filter the dataset
        if ids_from_file:
            before = len(dataset.records)
            dataset.filter_by_protein_ids(list(set(ids_from_file)), inplace=True)
            click.echo(f"  - Filtered by protein IDs: kept {len(dataset.records)}/{before} records")

        # If structure source is specified, filter to only that source
        if structure_source:
            click.echo(f"Filtering to {structure_source} structures only...")
            click.echo(f"  - Before filtering: {len(dataset.records)} proteins")
            dataset.filter_by_structure_source(structure_source)
            click.echo(
                f"  - After filtering by {structure_source}: {len(dataset.records)} proteins"
            )

        click.echo(f"Downloaded UniProt data to {uniprot_downloader.output_dir}")
        click.echo(f"Loaded {len(dataset.records.items())} protein records from UniProt")

    # Step 2: Download GO data
    if go_version:
        click.echo("Step 2: Downloading GO data...")

        from profuse.data.downloaders import GODownloader

        go_dir = root_path / "raw" / "go"
        go_downloader = GODownloader(go_dir)

        go_csv_path = go_downloader.download_and_extract(go_version)
        click.echo(f"Downloaded GO data to {go_csv_path}")

    # Step 2.5: Map GO terms to aspects from the GO CSV
    if go_version and dataset.records:
        click.echo("Step 2.5: Mapping GO terms to aspects...")

        # go_csv_path should be what GODownloader.download_and_extract(...) returned above
        if go_csv_path and go_csv_path.exists():
            import pandas as pd

            go_df = pd.read_csv(go_csv_path)

            # Detect column names robustly
            col_id = (
                "GO_ID" if "GO_ID" in go_df.columns else ("id" if "id" in go_df.columns else None)
            )
            col_ns = (
                "Namespace"
                if "Namespace" in go_df.columns
                else ("namespace" if "namespace" in go_df.columns else None)
            )

            if not col_id or not col_ns:
                click.echo(
                    f"  - Warning: GO CSV missing required columns. Found: {list(go_df.columns)}"
                )
            else:
                ns2aspect = {
                    "molecular_function": "MFO",
                    "biological_process": "BPO",
                    "cellular_component": "CCO",
                    # be tolerant to common variants
                    "mf": "MFO",
                    "bp": "BPO",
                    "cc": "CCO",
                    "MF": "MFO",
                    "BP": "BPO",
                    "CC": "CCO",
                }

                # Build GO_ID -> aspect map
                go_to_aspect = {}
                for _, row in go_df.iterrows():
                    go_id = str(row[col_id]).strip()
                    ns = str(row[col_ns]).strip()
                    asp = ns2aspect.get(ns.lower())
                    if asp:
                        go_to_aspect[go_id] = asp

                # Update dataset annotations
                updated = 0
                for record in dataset.records.values():
                    for ann in record.go_annotations:
                        asp = go_to_aspect.get(ann.term_id)
                        if asp and ann.aspect != asp:
                            ann.aspect = asp
                            updated += 1

                click.echo(f"  - Updated {updated} GO annotations with aspects")
        else:
            click.echo(f"  - Warning: GO CSV file not found at {go_csv_path}")

    # Step 3: Apply dataset curation steps (only if not sequence-only)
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

    # Step 4: Download structures if requested (and not sequence-only)
    if download_structures and not sequence_only and dataset.records:
        click.echo("Step 4: Downloading protein structures...")
        dataset.download_structures(
            output_path=output_path, format=structure_format, max_workers=max_workers
        )
        click.echo(f"Downloaded structures to {output_path}")

    # Step 5: Save dataset in multiple formats
    click.echo("Step 5: Saving dataset...")
    import json

    # Save as JSON for human readability
    dataset_json_path = output_path / "dataset.json"
    dataset.save(dataset_json_path)

    metadata_path = output_path / "metadata.json"

    metadata = {
        "total_proteins": len(dataset.records),
        "total_annotations": sum(len(rec.go_annotations) for rec in dataset.records.values()),
        "total_structures": sum(len(rec.structures) for rec in dataset.records.values()),
        "uniprot_version": uniprot_version,
        "go_version": go_version,
        "evidence_codes": evidence_codes_list,
        "structure_source": structure_source,
        "sequence_only": sequence_only,
        "extract_pdb_chains": extract_pdb_chains,
        "download_structures": download_structures,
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
            pdb_count = sum(
                1
                for rec in dataset.records.values()
                for struct in rec.structures
                if struct.source == "pdb"
            )
            afdb_count = sum(
                1
                for rec in dataset.records.values()
                for struct in rec.structures
                if struct.source == "afdb"
            )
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
    click.echo(f"  - Dataset file: {dataset_json_path}")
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
@click.option("--output", "output_path", help="Output split path")
@click.option("--test-ratio", default=0.1, type=float, help="Test ratio")
@click.option("--val-ratio", default=0.1, type=float, help="Validation ratio")
@click.option("--seed", default=42, type=int, help="Random seed")
@click.option(
    "--thresholds",
    default="0.4,0.5,0.7,0.95",
    type=str,
    help="Similarity thresholds for sequence/structure splits (protein CD-HIT supports 0.4–1.0)",
)
@click.option("--species", help="Species for species split")
@click.option("--test-species", help="Test species for species split")
def create_split(
    split_type: str,
    dataset: str,
    output_path: str,
    test_ratio: float,
    val_ratio: float,
    seed: int,
    species: str,
    test_species: str,
    thresholds: str,
    dataset2: str = None,
):
    """
    Create dataset splits based on specified criteria.

    Parameters:
        split_type (argument)
            One of:
            - random                 : random train/val/test split
            - sequence_similarity    : split using sequence identity thresholds (e.g., 0.3, 0.4, 0.7, 0.95)
            - structural_similarity  : split using structure similarity thresholds (requires Foldseek and structures)
            - temporal               : split by time using two dataset releases (needs --dataset-2)
            - species                : split by species (needs --species and --test-species)

        --dataset TEXT (required)
            Name of the dataset folder under <data_root>/benchmarks/ that contains dataset.json.

        --dataset-2 TEXT
            Name of the second dataset folder under <data_root>/benchmarks/ (required for temporal split).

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

        - Sequence-similarity split with custom thresholds
        profuse create-split sequence_similarity --dataset exp_seq_only --thresholds 0.6,0.5,0.9

        - Structural-similarity split (requires structures + Foldseek)
        profuse create-split structural_similarity --dataset pdb_only --thresholds 0.6,0.5,0.9
        # NOT IMPLEMENTED

        - Temporal split between two releases
        profuse create-split temporal --dataset exp_seq_only --dataset-2 exp_seq_only_next

        - Species split (train on one species, test on another)
        profuse create-split species --dataset exp_seq_only --species "..." --test-species "..."
        Note: Species split is currently under development. Supported species will be listed in the documentation.
        # NOT IMPLEMENTED
    """

    root_path = _get_data_root() / "benchmarks" / dataset
    if output_path is None:
        output_path = root_path / f"{split_type}_split"
    else:
        output_path = Path(output_path)

    output_path.mkdir(parents=True, exist_ok=True)

    dataset_file_path = root_path / "dataset.json"
    if not dataset_file_path.exists():
        raise click.UsageError(
            f"Dataset file not found: {dataset_file_path}. Please ensure the dataset exists in the specified path."
        )

    processed_thresholds: List[float] = [float(t.strip()) for t in thresholds.split(",")]

    for t in processed_thresholds:
        if t < 0.4 or t > 1.0:
            raise click.BadParameter(
                "For proteins, thresholds must be in [0.4, 1.0].", param_hint="--thresholds"
            )

    if split_type == "random":
        from profuse.data.split import RandomSplit

        RandomSplit(
            dataset_path=dataset_file_path,
            output_path=output_path,
            test_ratio=test_ratio,
            val_ratio=val_ratio,
            seed=seed,
        ).split_and_save()
    elif split_type == "sequence_similarity":
        from profuse.data.split import SequenceSimilaritySplit

        SequenceSimilaritySplit(
            thresholds=thresholds,
            dataset_path=dataset_file_path,
            output_path=output_path,
            test_ratio=test_ratio,
            val_ratio=val_ratio,
            seed=seed,
        ).split_and_save()
    elif split_type == "structural_similarity":
        from profuse.data.structural_utils import check_foldseek
        from profuse.data.split import StructuralSimilaritySplit

        check_foldseek()
        StructuralSimilaritySplit(
            thresholds=thresholds,
            dataset_path=dataset_file_path,
            output_path=output_path,
            test_ratio=test_ratio,
            val_ratio=val_ratio,
            seed=seed,
        ).split_and_save()
    elif split_type == "temporal":
        if dataset2 is None:
            raise click.BadParameter(
                "You must supply --dataset-2 when using the temporal split.",
                param_hint="--dataset-2",
            )
        dataset2_file_path = _get_data_root() / "benchmarks" / dataset2 / "dataset.json"
        if not dataset2_file_path.exists():
            raise click.UsageError(
                f"Second dataset file not found: {dataset2_file_path}. Please ensure the second dataset exists in the specified path."
            )
        from profuse.data.split import TemporalSplit

        TemporalSplit(
            dataset_path=dataset_file_path,
            dataset_path_2=dataset2_file_path,
            output_path=output_path,
            test_ratio=test_ratio,
            val_ratio=val_ratio,
            seed=seed,
        ).split_and_save()
    elif split_type == "species":
        from profuse.data.split import SpeciesSplit

        SpeciesSplit(
            species=species,
            test_species=test_species,
            dataset_path=dataset_file_path,
            output_path=output_path,
            test_ratio=test_ratio,
            val_ratio=val_ratio,
            seed=seed,
        ).split_and_save()
    else:
        raise ValueError(f"Unknown split type: {split_type}")


@cli.command()
@click.argument("baseline_type", type=click.Choice(["naive", "blast", "diamond", "mmseqs2"]))
@click.option(
    "--dataset", required=True, help="Path to training dataset (JSON/pickle/CAFA5 directory)"
)
@click.option(
    "--output", "-o", required=True, help="Output directory for trained model and predictions"
)
@click.option("--validation-data", help="Path to validation dataset (JSON/pickle/CAFA5 directory)")
@click.option(
    "--aspect",
    type=click.Choice(["MFO", "BPO", "CCO"]),
    default="MFO",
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
@click.option(
    "--blast-output-format",
    type=click.Choice(
        [
            "6 sseqid bitscore",
            "6 sseqid evalue",
            "6 sseqid pident bitscore",
            "6 sseqid evalue pident",
            "6 sseqid qcovs bitscore",
            "6 sseqid qcovs evalue",
            "6 sseqid pident qcovs bitscore",
        ]
    ),
    default="6 sseqid bitscore",
    help="BLAST output format for alignment results (default: '6 sseqid bitscore')",
)
@click.option(
    "--diamond-output-format",
    type=click.Choice(
        [
            "6",
            "6 sseqid bitscore",
            "6 sseqid evalue",
            "6 sseqid pident bitscore",
            "6 sseqid evalue pident",
            "6 sseqid qcovhsp bitscore",
            "6 sseqid qcovhsp evalue",
            "6 sseqid pident qcovhsp bitscore",
        ]
    ),
    default="6",
    help="DIAMOND output format for alignment results (default: '6')",
)
@click.option(
    "--mmseqs2-output-format",
    type=click.Choice(
        [
            "query,target,bits",
            "query,target,evalue",
            "query,target,pident,bits",
            "query,target,evalue,pident",
            "query,target,qcov,bits",
            "query,target,qcov,evalue",
            "query,target,pident,qcov,bits",
        ]
    ),
    default="query,target,bits",
    help="MMSeqs2 output format for alignment results (default: 'query,target,bits')",
)
@click.option(
    "--test-size", default=10, type=int, help="Number of proteins to test (for quick evaluation)"
)
@click.option("--random-seed", default=42, type=int, help="Random seed for reproducibility")
def train_baseline(
    baseline_type: str,
    dataset: str,
    output: str,
    validation_data: Optional[str],
    aspect: str,
    scoring_scheme: str,
    k: int,
    e_value: float,
    sensitivity: str,
    blast_exe: str,
    diamond_exe: str,
    mmseqs_exe: str,
    blast_output_format: str,
    diamond_output_format: str,
    mmseqs2_output_format: str,
    test_size: int,
    random_seed: int,
):
    """
    Train and evaluate baseline protein function prediction models.

    This command trains one of the four baseline models (naive, blast, diamond, mmseqs2)
    on the provided dataset and optionally evaluates it on validation data.
    The dataset will be filtered to only include annotations for the specified GO aspect.

    Supported dataset formats:
    - JSON files (.json): Standard ProteinDataset format
    - Pickle files (.pkl, .pickle): Serialized ProteinDataset objects
    - CAFA5 directories: Directories containing Train/ subdirectory (e.g., data/cafa5/)

    Examples:
        # Train naive baseline for Molecular Function prediction on CAFA5 dataset
        profuse train-baseline naive --dataset data/cafa5 --output results/naive/ --aspect MFO

        # Train BLAST baseline for Biological Process with custom parameters
        profuse train-baseline blast --dataset data/cafa5/dataset.json --output results/blast/ --aspect BPO --k 10 --e-value 1e-5

        # Train DIAMOND baseline for Cellular Component with validation
        profuse train-baseline diamond --dataset train.json --validation-data val.json --output results/diamond/ --aspect CCO
    """
    import os
    import json
    import pickle
    import random
    from pathlib import Path
    from profuse.data.dataset import ProteinDataset

    if baseline_type == "naive":
        from profuse.models.baselines.naive import NaiveBaseline as BaselineModel
    elif baseline_type == "blast":
        from profuse.models.baselines.blast import BlastBaseline as BaselineModel
    elif baseline_type == "diamond":
        from profuse.models.baselines.diamond import DiamondBaseline as BaselineModel
    elif baseline_type == "mmseqs2":
        from profuse.models.baselines.mmseqs2 import MMSeqs2Baseline as BaselineModel

    output_path = Path(output)
    output_path.mkdir(parents=True, exist_ok=True)

    click.echo(f"Loading dataset from {dataset}...")
    dataset_path = Path(dataset)

    if dataset_path.is_dir() and (dataset_path / "Train").exists():
        from profuse.data.io.cafa5 import load_cafa5

        full_dataset = load_cafa5(str(dataset_path))
        click.echo(f"Loaded CAFA5 dataset with {len(full_dataset.records)} proteins")
    elif dataset_path.suffix == ".json":
        full_dataset = ProteinDataset()
        full_dataset.load(dataset_path)
    elif dataset_path.suffix in [".pkl", ".pickle"]:
        with open(dataset_path, "rb") as f:
            full_dataset = pickle.load(f)
    else:
        raise ValueError(
            f"Unsupported dataset format: {dataset_path.suffix}. Use JSON, pickle, or CAFA5 directory."
        )

    click.echo(f"Loaded dataset with {len(full_dataset.records)} proteins")

    # Filter dataset by aspect
    click.echo(f"Filtering dataset for {aspect} annotations...")
    full_dataset.filter_by_aspect(aspect, inplace=True)
    click.echo(f"After filtering: {len(full_dataset.records)} proteins with {aspect} annotations")

    if validation_data:
        click.echo(f"Loading validation data from {validation_data}...")
        val_path = Path(validation_data)
        if val_path.suffix == ".json":
            val_dataset = ProteinDataset()
            val_dataset.load(val_path)
        elif val_path.suffix in [".pkl", ".pickle"]:
            with open(val_path, "rb") as f:
                val_dataset = pickle.load(f)
        elif val_path.is_dir():
            try:
                val_dataset = load_cafa5(str(val_path))
                click.echo(f"Loaded CAFA5 dataset with {len(val_dataset.records)} proteins")
            except:
                raise ValueError(f"Could not load validation dataset from {validation_data}")
        else:
            raise ValueError(
                f"Unsupported validation dataset format: {val_path.suffix}. Use JSON, pickle, or CAFA5 directory."
            )

        train_dataset = full_dataset
        val_records = val_dataset.records

        # Filter validation dataset by aspect too
        click.echo(f"Filtering validation dataset for {aspect} annotations...")
        val_dataset.filter_by_aspect(aspect, inplace=True)
        val_records = val_dataset.records
        click.echo(
            f"After filtering validation: {len(val_records)} proteins with {aspect} annotations"
        )
    else:
        click.echo("Creating train/validation split (80/20)...")
        all_protein_ids = list(full_dataset.records.keys())
        random.seed(random_seed)
        val_size = int(0.2 * len(all_protein_ids))
        val_protein_ids = set(random.sample(all_protein_ids, val_size))

        train_records = {
            pid: record
            for pid, record in full_dataset.records.items()
            if pid not in val_protein_ids
        }
        val_records = {
            pid: record for pid, record in full_dataset.records.items() if pid in val_protein_ids
        }

        train_dataset = ProteinDataset(records=train_records)

    click.echo(f"Training set: {len(train_dataset.records)} proteins")
    click.echo(f"Validation set: {len(val_records)} proteins")

    if baseline_type == "naive":
        model = BaselineModel()
    elif baseline_type == "blast":
        model = BaselineModel(
            scoring_scheme=scoring_scheme,
            k=k,
            e_value=e_value,
            blast_exe=blast_exe,
            output_format=blast_output_format,
        )
    elif baseline_type == "diamond":
        model = BaselineModel(
            scoring_scheme=scoring_scheme,
            k=k,
            e_value=e_value,
            sensitivity=sensitivity,
            diamond_exe=diamond_exe,
            output_format=diamond_output_format,
        )
    elif baseline_type == "mmseqs2":
        model = BaselineModel(
            scoring_scheme=scoring_scheme,
            k=k,
            e_value=e_value,
            sensitivity=sensitivity,
            mmseqs_exe=mmseqs_exe,
            output_format=mmseqs2_output_format,
        )

    click.echo(f"\nTraining {baseline_type} baseline...")
    model.train(train_dataset)
    click.echo("Training completed!")

    val_data = {}
    for pid, record in val_records.items():
        aspect_terms = [ann.term_id for ann in record.go_annotations if ann.aspect == aspect]
        if aspect_terms:
            val_data[pid] = aspect_terms

    if not val_data:
        click.echo(f"Warning: No proteins with {aspect} annotations found in validation set")
        return

    test_subset = dict(list(val_data.items())[:test_size])
    click.echo(f"\nTraining completed for {len(test_subset)} validation proteins available for testing...")

    if baseline_type != "naive":
        for vid, record in val_records.items():
            if vid in test_subset:
                model.train_records[vid] = record

    # Note: Evaluation will be handled by the evaluation module
    click.echo(f"\n{baseline_type.upper()} Baseline Training Results:")
    click.echo("=" * 40)
    click.echo(f"{'Training proteins':>20}: {len(train_dataset.records)}")
    click.echo(f"{'Validation proteins':>20}: {len(val_records)}")
    click.echo(f"{'Test proteins':>20}: {len(test_subset)}")

    results = {
        "baseline_type": baseline_type,
        "parameters": {
            "scoring_scheme": scoring_scheme,
            "k": k,
            "e_value": e_value,
            "sensitivity": sensitivity if baseline_type in ["diamond", "mmseqs2"] else None,
            "test_size": test_size,
            "random_seed": random_seed,
        },
        "dataset_info": {
            "total_proteins": len(full_dataset.records),
            "train_proteins": len(train_dataset.records),
            "val_proteins": len(val_records),
            "test_proteins": len(test_subset),
        },
        "status": "training_completed",
    }

    results_file = output_path / f"{baseline_type}_results.json"
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)

    click.echo(f"\nResults saved to {results_file}")
    click.echo(f"Training completed successfully!")


@cli.command()
@click.argument("baseline_type", type=click.Choice(["naive", "blast", "diamond", "mmseqs2"]))
@click.option(
    "--train-dataset", required=True, help="Path to training dataset (JSON/pickle/CAFA5 directory)"
)
@click.option(
    "--test-dataset", required=True, help="Path to test dataset (JSON/pickle/CAFA5 directory)"
)
@click.option("--output", "-o", required=True, help="Output file for predictions (CSV)")
@click.option(
    "--aspect",
    type=click.Choice(["MFO", "BPO", "CCO"]),
    default="MFO",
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
@click.option(
    "--blast-output-format",
    type=click.Choice(
        [
            "6 sseqid bitscore",
            "6 sseqid evalue",
            "6 sseqid pident bitscore",
            "6 sseqid evalue pident",
            "6 sseqid qcovs bitscore",
            "6 sseqid qcovs evalue",
            "6 sseqid pident qcovs bitscore",
        ]
    ),
    default="6 sseqid bitscore",
    help="BLAST output format for alignment results (default: '6 sseqid bitscore')",
)
@click.option(
    "--diamond-output-format",
    type=click.Choice(
        [
            "6",
            "6 sseqid bitscore",
            "6 sseqid evalue",
            "6 sseqid pident bitscore",
            "6 sseqid evalue pident",
            "6 sseqid qcovhsp bitscore",
            "6 sseqid qcovhsp evalue",
            "6 sseqid pident qcovhsp bitscore",
        ]
    ),
    default="6",
    help="DIAMOND output format for alignment results (default: '6')",
)
@click.option(
    "--mmseqs2-output-format",
    type=click.Choice(
        [
            "query,target,bits",
            "query,target,evalue",
            "query,target,pident,bits",
            "query,target,evalue,pident",
            "query,target,qcov,bits",
            "query,target,qcov,evalue",
            "query,target,pident,qcov,bits",
        ]
    ),
    default="query,target,bits",
    help="MMSeqs2 output format for alignment results (default: 'query,target,bits')",
)
def predict_baseline(
    baseline_type: str,
    train_dataset: str,
    test_dataset: str,
    output: str,
    aspect: str,
    scoring_scheme: str,
    k: int,
    e_value: float,
    sensitivity: str,
    blast_exe: str,
    diamond_exe: str,
    mmseqs_exe: str,
    blast_output_format: str,
    diamond_output_format: str,
    mmseqs2_output_format: str,
):
    """
    Generate predictions using baseline models for evaluation.

    This command trains a baseline model on the training dataset and generates
    predictions for the test dataset, saving them in a format compatible with
    the evaluation pipeline.

    Supported dataset formats:
    - JSON files (.json): Standard ProteinDataset format
    - Pickle files (.pkl, .pickle): Serialized ProteinDataset objects
    - CAFA5 directories: Directories containing Train/ subdirectory

    Examples:
        # Generate BLAST predictions
        profuse predict-baseline blast --train-dataset train.json --test-dataset test.json --output blast_predictions.csv

        # Generate DIAMOND predictions with custom parameters
        profuse predict-baseline diamond --train-dataset train.json --test-dataset test.json --output diamond_predictions.csv --k 10
    """
    import os
    import json
    import pickle
    import pandas as pd
    from pathlib import Path
    from profuse.data.dataset import ProteinDataset

    # Import baseline models
    if baseline_type == "naive":
        from profuse.models.baselines.naive import NaiveBaseline as BaselineModel
    elif baseline_type == "blast":
        from profuse.models.baselines.blast import BlastBaseline as BaselineModel
    elif baseline_type == "diamond":
        from profuse.models.baselines.diamond import DiamondBaseline as BaselineModel
    elif baseline_type == "mmseqs2":
        from profuse.models.baselines.mmseqs2 import MMSeqs2Baseline as BaselineModel

    # Load training dataset
    click.echo(f"Loading training dataset from {train_dataset}...")
    train_path = Path(train_dataset)

    # Check if it's a CAFA5 directory
    if train_path.is_dir() and (train_path / "Train").exists():
        from profuse.data.io.cafa5 import load_cafa5

        train_data = load_cafa5(str(train_path))
    elif train_path.suffix == ".json":
        train_data = ProteinDataset()
        train_data.load(train_path)
    elif train_path.suffix in [".pkl", ".pickle"]:
        with open(train_path, "rb") as f:
            train_data = pickle.load(f)
    else:
        raise ValueError(
            f"Unsupported dataset format: {train_path.suffix}. Use JSON, pickle, or CAFA5 directory."
        )

    # Filter training dataset by aspect
    click.echo(f"Filtering training dataset for {aspect} aspect...")
    train_data = train_data.filter_by_aspect(aspect)

    # Load test dataset
    click.echo(f"Loading test dataset from {test_dataset}...")
    test_path = Path(test_dataset)

    # Check if it's a CAFA5 directory
    if test_path.is_dir() and (test_path / "Train").exists():
        from profuse.data.io.cafa5 import load_cafa5

        test_data = load_cafa5(str(test_path))
    elif test_path.suffix == ".json":
        test_data = ProteinDataset()
        test_data.load(test_path)
    elif test_path.suffix in [".pkl", ".pickle"]:
        with open(test_path, "rb") as f:
            test_data = pickle.load(f)
    else:
        raise ValueError(
            f"Unsupported dataset format: {test_path.suffix}. Use JSON, pickle, or CAFA5 directory."
        )

    # Filter test dataset by aspect
    click.echo(f"Filtering test dataset for {aspect} aspect...")
    test_data = test_data.filter_by_aspect(aspect)

    click.echo(f"Training set: {len(train_data.records)} proteins")
    click.echo(f"Test set: {len(test_data.records)} proteins")

    if baseline_type == "naive":
        model = BaselineModel()
    elif baseline_type == "blast":
        model = BaselineModel(
            scoring_scheme=scoring_scheme,
            k=k,
            e_value=e_value,
            blast_exe=blast_exe,
            output_format=blast_output_format,
        )
    elif baseline_type == "diamond":
        model = BaselineModel(
            scoring_scheme=scoring_scheme,
            k=k,
            e_value=e_value,
            sensitivity=sensitivity,
            diamond_exe=diamond_exe,
            output_format=diamond_output_format,
        )
    elif baseline_type == "mmseqs2":
        model = BaselineModel(
            scoring_scheme=scoring_scheme,
            k=k,
            e_value=e_value,
            sensitivity=sensitivity,
            mmseqs_exe=mmseqs_exe,
        )

    click.echo(f"\nTraining {baseline_type} baseline...")
    model.train(train_data)
    click.echo("Training completed!")

    click.echo(f"Generating predictions for {len(test_data.records)} test proteins...")
    predictions = []

    for i, (protein_id, record) in enumerate(test_data.records.items()):
        if i % 100 == 0:
            click.echo(f"Processed {i}/{len(test_data.records)} proteins...")

        if baseline_type != "naive" and hasattr(model, "train_records"):
            model.train_records[protein_id] = record

        predicted_terms = model.predict(protein_id)

        for term in predicted_terms:
            predictions.append(
                {
                    "protein_id": protein_id,
                    "go_term": term,
                    "score": 1.0,
                }
            )

    df = pd.DataFrame(predictions)
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    click.echo(f"\nPredictions saved to {output_path}")
    click.echo(f"Generated {len(predictions)} predictions for {len(test_data.records)} proteins")


@cli.group()
def evaluate():
    """Evaluate protein function prediction models."""
    pass


"""
@cli.command()
@click.argument("dataset")
@click.argument("predictions_dir")
@click.option("--output", "-o", help="Path to save evaluation results")
@click.option("--version","-v", help="Go obo version (default: latest)", default="latest")
@click.option("--go-obo", help="Path to custom GO OBO file (overrides --version)")
@click.option("--cafa-metric", multiple=True, help="CAFA metrics to return (e.g., Fmax, Smin, wFmax, wSmin). Can specify multiple times.")
@click.option("--cafa-param", multiple=True, help="Extra CAFA evaluator parameters as key=value pairs (can specify multiple times)")
def benchmark(dataset: str, predictions_dir: str, output: Optional[str], version: Optional[str], go_obo: Optional[str], cafa_metric: tuple, cafa_param: tuple):
    #todo version acceptance find the appropriate go obo file and download it if not provided
    """ """Evaluate model predictions on benchmark datasets (Profuse + CAFA).""" """
    #from profuse.evaluation.cafa_configs import Cafa_configs
    #from profuse.evaluation.evaluator import Evaluator

    go_obo_path = Path(go_obo) if go_obo else Path(f"data/{dataset}/go-basic.obo")
    validated_cafa_param = Cafa_configs.validate_cafa_param(cafa_param)
    # if no cafa_param then it is an empty dict
    metrics = list(cafa_metric) if cafa_metric else None
    # Check if metrics are valid CAFA metrics else throw an error
    Cafa_configs.validate_cafa_param(cafa_param, metrics=metrics)

    if not Path(dataset).is_file():
        raise FileNotFoundError(f"Dataset file not found: {dataset}")

    dataset = ProteinDataset.load(Path(dataset))

    if not dataset.records:
        raise ValueError("Dataset is empty. Ensure it contains protein records.")

    if not predictions_dir or not Path(predictions_dir).is_dir():
        raise ValueError(f"Predictions directory does not exist: {predictions_dir}")

    if go_obo and not Path(go_obo).is_file():
        raise FileNotFoundError(f"Custom GO OBO file not found: {go_obo}")

    # Validate GO OBO path
    if not go_obo_path.is_file():
        raise FileNotFoundError(f"OBO file not found: {go_obo_path}")

    try:
        evaluator = Evaluator(dataset, Path(predictions_dir), go_obo=go_obo_path, cafa_kwargs=validated_cafa_param)
        results = evaluator.evaluate_all_models(metrics=metrics)
        evaluator.print_results(results)

        if output:
            Evaluator.save_results(results, Path(output))

    except Exception as e:
        raise click.ClickException(f"Error during evaluation: {e}")
"""


def _get_data_root():
    """Lazy import helper for get_data_root"""
    from profuse.data.utils import get_data_root

    return get_data_root()


if __name__ == "__main__":
    cli()
