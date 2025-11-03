from __future__ import annotations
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
@click.option('--uniprot-version', help='UniProt release version (e.g., 2023_01)')
@click.option('--go-version', help='GO release version (e.g., 2024-11-03)')
@click.option('--goa-version', help='GOA release version (e.g., 2024-01-01)')
@click.option('--current-fasta', is_flag=True, help='Download current UniProt FASTA dataset')
@click.option('--dataset-file', help='Path to existing protein dataset file (JSON or pickle)')
@click.option('--benchmark', help='Download benchmark dataset(s). Comma-separated list (e.g., cafa5,blast_knn)')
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
def download_dataset(ctx, uniprot_version: Optional[str], go_version: Optional[str], goa_version: Optional[str],
                     dataset_file: Optional[str], output_dir: str, current_fasta: bool, benchmark: Optional[str],
                     structure_format: str, max_workers: int, afdb_version: int, evidence_codes: Optional[str], dataset_name: Optional[str]):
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
            output_filename=f"uniprot_{uniprot_version}",
            evidence_codes=evidence_codes_list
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
@click.option('--seq-sources', help='Comma-separated sequence sources to include for goa annotations filtering (e.g., swissprot,cafa5)')
@click.option('--evidence-codes', help='GO evidence codes to filter (comma-separated, e.g., EXP,IDA,IPI)')
@click.option('--support-threshold', help='Minimum protein-level support for GO terms to be retained')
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
def create_dataset(ctx, uniprot_version: Optional[str], go_version: Optional[str], 
                   goa_version: Optional[str], seq_sources: Optional[str],
                   evidence_codes: Optional[str], support_threshold: Optional[int], protein_ids_file: Optional[Path],
                   output_dir: Path, name: str, structure_source: Optional[str], extract_pdb_chains: bool, 
                   structure_format: str, max_workers: int, afdb_version: int,
                   download_structures: bool):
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

        --seq-sources TEXT
            Comma-separated sequence sources to include for GOA annotations filtering (e.g., 'current-swissprot,cafa5').
            Only provides annotations from these sources will be retained.

        --evidence-codes TEXT
            Comma-separated GO evidence codes to include (e.g., 'EXP,IDA,IPI'). Applies during UniProt parsing.

        --support-threshold INTEGER
            Minimum protein-level support for GO terms to be retained. Terms with support below this threshold will be pruned.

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

        - Create a dataset from current SwissProt with specific evidence codes
        profuse create-dataset --name swissprot_exp --goa-version 2016-06-08 --evidence-codes EXP,IDA --seq-sources current-swissprot
    """

    if not any([uniprot_version, go_version, goa_version, evidence_codes, protein_ids_file, structure_source, extract_pdb_chains, download_structures]):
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
        
        seq_sources_list: List[str] = []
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
            click.echo(f"Created dataset from current-swissprot with {len(dataset.records)} proteins")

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
                click.echo(f"Merged dataset now has {len(dataset.records)} proteins")
            else:
                dataset = cafa5_dataset
                click.echo(f"Created dataset from cafa5 with {len(dataset.records)} proteins")

        if len(dataset.records) > 0:
            missing_proteins = goa_dataset.records.keys() - dataset.records.keys()
            click.echo(f"  - GOA dataset has {len(goa_dataset.records)} proteins, current dataset has {len(dataset.records)} proteins, missing {len(missing_proteins)} proteins from GOA")
            if missing_proteins:
                from profuse.data.downloaders import UniProtRestAPIDownloader
                rest_downloader = UniProtRestAPIDownloader()
                for protein_id in list(missing_proteins):
                    sequence = rest_downloader.get_sequence(protein_id)
                    if sequence is not None:
                        goa_dataset.records[protein_id].sequence = sequence
                        dataset.add_record(goa_dataset.records[protein_id])
                        click.echo(f"    - Added missing protein {protein_id} with sequence from UniProt REST API")
                click.echo(f"  - After adding missing proteins, dataset now has {len(dataset.records)} proteins")
                click.echo(f"  - Now missing proteins: {len(goa_dataset.records.keys() - dataset.records.keys())}")


        # If no dataset was created from sequence sources, use the GOA dataset
        if dataset and len(dataset.records) == 0:
            dataset = goa_dataset
            click.echo(f"No sequence-source specific dataset created, using GOA dataset with {len(dataset.records)} proteins")


    if go_version:
        click.echo("Step 2: Downloading GO data...")

        from profuse.data.downloaders import GODownloader

        go_dir = root_path / "raw" / "go"
        go_downloader = GODownloader(go_dir)

        go_obo_path = go_downloader.download(go_version)
        click.echo(f"Downloaded GO data to {go_obo_path}")

    if go_version and dataset.records:
        click.echo("Step 2.5: Mapping GO terms to aspects...")

        if go_obo_path and go_obo_path.exists():
            from profuse.data.goontology import GOOntology

            go_ontology = GOOntology()
            go_ontology.load_obo(go_obo_path)

            # Propagate (in place)
            dataset, stats_prop = dataset.propagate_go_annotations(go_ontology, inplace=True)
            click.echo(f"  - Updated {stats_prop['aspect_updates']} annotations with corrected aspects")

            if support_threshold is not None:
                click.echo(f"Step 2.6: Pruning low-support GO terms (protein-level support ≥ {support_threshold})...")
                dataset, stats_prune = dataset.prune_go_terms_by_support(min_support=support_threshold, inplace=True)
                click.echo(f"  - Removed {stats_prune['removed_terms']} terms; kept {stats_prune['kept_terms']} terms")

            # from profuse.data.goontology import GOOntology
            # from profuse.data.dataset import GOAnnotation
            # from collections import defaultdict

            # go_ontology = GOOntology()
            # go_ontology.load_obo(go_obo_path)

            # records = dataset.records
            # aspect_cache: dict[str, Optional[str]] = {}  # term_id -> "MFO"/"BPO"/"CCO"/None

            # # Seeds for batch propagation: {aspect: {uid: [term_ids...]}}
            # seeds_by_aspect: dict[str, dict[str, list[str]]] = {
            #     "MFO": defaultdict(list),
            #     "BPO": defaultdict(list),
            #     "CCO": defaultdict(list),
            # }

            # updated = 0

            # # --- single pass: fix aspects (cached) + build seeds
            # for uid, record in records.items():
            #     anns = record.go_annotations
            #     for ann in anns:
            #         asp = aspect_cache.get(ann.term_id)
            #         if asp is None:
            #             asp = go_ontology.aspect_of(ann.term_id)
            #             aspect_cache[ann.term_id] = asp

            #         if asp and ann.aspect != asp:
            #             ann.aspect = asp
            #             updated += 1

            #         if asp:
            #             seeds_by_aspect[asp][uid].append(ann.term_id)

            # click.echo(f"  - Updated {updated} GO annotations with aspects")

            # # --- batch propagate once per aspect
            # propagated_by_aspect: dict[str, dict[str, set[str]]] = {}
            # for aspect in ("MFO", "BPO", "CCO"):
            #     batch = seeds_by_aspect[aspect]
            #     propagated_by_aspect[aspect] = (
            #         go_ontology.propagate_annotations(aspect, batch) if batch else {}
            #     )

            # # --- write-back per record/aspect (preserving evidence where possible)
            # for aspect in ("MFO", "BPO", "CCO"):
            #     result = propagated_by_aspect[aspect]
            #     if not result:
            #         continue

            #     for uid, gos in result.items():
            #         record = records[uid]
            #         anns = record.go_annotations

            #         # Current terms for this aspect
            #         curr_terms = {a.term_id for a in anns if a.aspect == aspect}
            #         if curr_terms == gos:
            #             # No change; skip reconstruction
            #             continue

            #         # Preserve other aspects as-is
            #         other_aspect_anns = [a for a in anns if a.aspect != aspect]

            #         # Preserve evidence codes for existing aspect terms when possible
            #         ecode_by_term = {a.term_id: a.evidence_code for a in anns if a.aspect == aspect}

            #         # Rebuild aspect annotations deterministically
            #         new_aspect_anns = [
            #             GOAnnotation(term_id=go_id, aspect=aspect, evidence_code=ecode_by_term.get(go_id))
            #             for go_id in sorted(gos)
            #         ]

            #         record.go_annotations = other_aspect_anns + new_aspect_anns

                        
            else:
                click.echo(f"  - Warning: GO file not found at {go_obo_path}, skipping GO aspect mapping.")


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
        )
    elif baseline_type == "diamond":
        model = BaselineModel(
            scoring_scheme=scoring_scheme,
            k=k,
            e_value=e_value,
            sensitivity=sensitivity,
            diamond_exe=diamond_exe,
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
        )
    elif baseline_type == "diamond":
        model = BaselineModel(
            scoring_scheme=scoring_scheme,
            k=k,
            e_value=e_value,
            sensitivity=sensitivity,
            diamond_exe=diamond_exe,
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
@click.option("--save-dir", help="Path to save evaluation results")
def evaluate(ground_truth: str, predictions: str, go_obo: str, go_obo_version: str, ia_file: str, valid_rel: str, allow_orphans: bool, max_terms: int, propagate_mode: str, th_step: float, norm: str, n_cpu: int, exclude_generic: bool, save_dir: Optional[str]):
    """
    Evaluate protein function prediction models using external ground truth files.

    This command runs evaluations against local data. IMPORTANT: `profuse evaluate` requires explicit ontology/IA inputs and will not silently use bundled files.

    GROUND_TRUTH: Path to a ground truth file (TSV/CSV) or Path to a dataset containing ground truth associations
    to be extracted.
    Format: protein_id<TAB>go_term_id (one per line) for files, or dataset.json for datasets.

    PREDICTIONS: Path to prediction file or directory containing prediction files
    Format: protein_id<TAB>go_term_id<TAB>confidence_score (one per line)

    Examples:
        # Basic evaluation with external files
        profuse evaluate ground_truth.tsv predictions.tsv

        # Evaluation with custom GO OBO file
        profuse evaluate ground_truth.tsv predictions.tsv --go-obo custom-go.obo

        # Evaluation with GO version (auto-downloads if needed)
        profuse evaluate ground_truth.tsv predictions.tsv --go-obo-version 2024-01-01

    # Note: when running registered benchmarks via `profuse benchmark run`, the command will prefer
    # the benchmark's bundled `go-basic.obo` and `IA.txt` if present. Use --go-obo or --ia-file here
    # to explicitly override which ontology or IA values to use for an evaluation.

        # Evaluation with multiple prediction files in directory
        profuse evaluate ground_truth.tsv prediction_dir/ --save-dir results/

        # Custom evaluation parameters
        profuse evaluate ground_truth.tsv predictions.tsv \\
            --valid-rel "is_a,part_of,regulates" \\
            --propagate-mode max \\
            --th-step 0.01 \\
            --exclude-generic
    """

    from profuse.evaluation import Evaluator, EvaluationValidator
    from profuse.evaluation.downloader import EvaluationDownloader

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

    eval = Evaluator(
        obo_file=resolved_go_obo,
        predictions=predictions,
        ground_truth=ground_truth,
        ia_file=ia_file,
        valid_rel=valid_rel,
        allow_orphans=allow_orphans,
        max_terms=max_terms,
        propagate_mode=propagate_mode,
        th_step=th_step, norm=norm,
        n_cpu=n_cpu,
        exclude_generic=exclude_generic)
    results = eval.evaluate(save_dir=save_dir)
    print(results)


@cli.group()
def benchmark():
    """Benchmark integrated datasets."""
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
@click.option("--exclude-generic", type=bool, default=False, help="Exclude generic terms (default: False)")
@click.option("--save-dir", help="Path to save evaluation results")
def run(name: str, predictions: str, go_obo: str, go_obo_version: str, ia_file: str, split: str, valid_rel: str, allow_orphans: bool, max_terms: int, propagate_mode: str, th_step: float, norm: str, n_cpu: int, exclude_generic: bool, save_dir: Optional[str]):
    """
    Run evaluation for a registered benchmark dataset.

    This command evaluates predictions for a specified registered benchmark dataset using the Profuse evaluation framework.
    The dataset will be automatically downloaded if not available locally, and the appropriate loader will be used
    based on the dataset registration.

    Parameters:
        NAME: Name of the registered benchmark dataset (e.g., cafa5, blast_knn)
        PREDICTIONS: Path to prediction file or directory

        --go-obo: Path to custom GO OBO file (overrides version). OPTIONAL — when omitted, the benchmark's bundled `go-basic.obo` will be used if present.
        --go-obo-version: GO OBO version (if provided, the specified OBO version will be downloaded and used)
        --ia-file: Path to Information Accretion file. OPTIONAL — when omitted, the benchmark's bundled `IA.txt` will be used if present.
        --valid-rel: Valid relations for propagation (default: is_a, part_of)
        --allow-orphans: Allow orphan terms (default: True)
        --max-terms: Maximum number of terms to evaluate
        --propagate-mode: Propagation mode (default: fill)
        --th-step: Threshold step for CAFA metrics (default: 0.001)
        --norm: Normalization method for CAFA metrics (default: cafa)
        --n-cpu: Number of CPU cores to use (default: 1)
        --exclude-generic: Exclude generic terms (default: False)
        --save-dir: Path to save evaluation results

    Example:
        # Run a registered benchmark; if present, the benchmark's bundled `go-basic.obo` and `IA.txt` will be used by default.
        profuse benchmark run cafa5 predictions.tsv --save-dir results/
    """
    from profuse.evaluation import Evaluator, EvaluationValidator
    from profuse.evaluation.downloader import EvaluationDownloader
    from profuse.data.benchmarks.registry import benchmark_registry
    from profuse.data.benchmarks.downloader import BenchmarkDownloader
    from profuse.data.io.loader_registry import get_loader

    if not benchmark_registry._reg:
        click.echo("No benchmark datasets are currently registered.")
        return

    EvaluationValidator.validate_benchmark_param(
        ia_file=ia_file,
        go_obo=go_obo,
        go_obo_version=go_obo_version,
        valid_rel=valid_rel,
        propagate_mode=propagate_mode,
        norm=norm,
        output_file=save_dir
    )

    resolved_go_obo = EvaluationDownloader.download_go_obo(
        go_obo=go_obo,
        go_obo_version=go_obo_version
    )

    # Validate and parse valid relations
    valid_rel = EvaluationValidator.validate_relations(valid_rel)

    # This already validates the dataset existence in the registry
    try:
        benchmark_spec = benchmark_registry.get(name)
    except ValueError:
        click.echo(f"Error: Benchmark '{name}' not found.")
        return

    benchmarks_dir = _get_data_root() / "benchmarks"
    benchmark_downloader = BenchmarkDownloader(benchmarks_dir / name)
    dataset_path = benchmark_downloader.download(name)
    
    # Get benchmark root directory (parent of dataset_path)
    benchmark_root = benchmarks_dir / name

    # If go_obo not provided, check for bundled go-basic.obo in benchmark root directory
    if resolved_go_obo is None:
        bundled_obo = benchmark_root / "go-basic.obo"
        if bundled_obo.exists():
            resolved_go_obo = str(bundled_obo)
            click.echo(f"Using bundled GO OBO from benchmark: {resolved_go_obo}")
        else:
            raise click.BadParameter(f"No GO OBO file found. Please provide --go-obo or --go-obo-version manually.")
    
    # If ia_file not provided, check for bundled IA.txt in benchmark root directory
    if ia_file is None:
        bundled_ia = benchmark_root / "IA.txt"
        if bundled_ia.exists():
            ia_file = str(bundled_ia)
            click.echo(f"Using bundled IA file from benchmark: {ia_file}")
        else:
            # Compute IA automatically from training data
            click.echo(f"No IA file found. Computing Information Accretion from training data...")
            try:
                from profuse.evaluation.goaontology import GOOntology, IACalculator
                from profuse.data.dataset import ProteinDataset
                from profuse.data.dataset_manager import ProteinDatasetManager
                
                # Load GO ontology
                go_ontology = GOOntology(valid_rel=tuple(valid_rel.split(',')), allow_orphans=allow_orphans).load(
                    obo_file=resolved_go_obo
                )
                
                # Load training data (without transforming labels to save memory)
                mgr = ProteinDatasetManager(dataset_name=name, transform_labels=False)
                train_records = mgr.get_split_records("train")
                train_dataset = ProteinDataset(records={r.uid: r for r in train_records})
                
                # Compute IA
                calculator = IACalculator(ontology=go_ontology)
                computed_ia_map = calculator.compute_ia(train_dataset, propagate=True)
                
                # Free memory after IA computation
                del train_dataset
                del train_records
                del mgr
                import gc
                gc.collect()
                click.echo(f"✓ Computed IA for training data now deleting training dataset from memory.")
                
                # Save to file in benchmark root directory
                computed_ia_file = benchmark_root / "IA_computed.txt"
                with open(computed_ia_file, "w") as f:
                    for term_id, ia_value in sorted(computed_ia_map.items()):
                        f.write(f"{term_id}\t{ia_value}\n")
                
                # Use the computed file path
                ia_file = str(computed_ia_file)
                
                click.echo(f"✓ Computed IA for {len(computed_ia_map)} terms")
                click.echo(f"✓ Saved to: {computed_ia_file}")
                
            except Exception as e:
                click.echo(f"Warning: Failed to compute IA automatically: {e}")
                click.echo(f"Continuing without weighted metrics.")
                ia_file = None

    eval = Evaluator(
        obo_file=resolved_go_obo,
        predictions=predictions,
        ground_truth=name,  # Pass dataset name for benchmark evaluation
        ia_file=ia_file,
        valid_rel=valid_rel,
        allow_orphans=allow_orphans,
        max_terms=max_terms,
        propagate_mode=propagate_mode,
        th_step=th_step, norm=norm,
        n_cpu=n_cpu,
        exclude_generic=exclude_generic,
        split=split)

    results = eval.evaluate(save_dir=save_dir)
    print(results)


@benchmark.command()
def list():
    """List available registered benchmark datasets."""
    from profuse.data.benchmarks.registry import benchmark_registry

    if not benchmark_registry._reg:  # Check if registry is empty
        click.echo("No benchmark datasets are currently registered.")
        return

    benchmark_names = list(benchmark_registry.names())
    click.echo("Available benchmarks:")
    for name in sorted(benchmark_names):
        click.echo(f"  - {name}")



@benchmark.command()
@click.argument("name")
def show(name):
    """Show detailed metadata for a benchmark dataset."""
    from profuse.data.benchmarks.registry import benchmark_registry
    from profuse.data.benchmarks.downloader import BenchmarkDownloader
    from profuse.data.io.loader_registry import get_loader
    import json

    if not benchmark_registry._reg:
        click.echo("No benchmark datasets are currently registered.")
        return

    try:
        benchmark_spec = benchmark_registry.get(name)  # Validate dataset existence
    except ValueError:
        click.echo(f"Benchmark '{name}' not found or benchmarks not yet registered.")
        return

    click.echo(f"Description: {benchmark_spec.description}")
    click.echo(f"Format: {benchmark_spec.format}")
    click.echo(f"Download URL: {benchmark_spec.url}")
    if benchmark_spec.expected_size:
        size_mb = benchmark_spec.expected_size / (1024 * 1024)
        click.echo(f"Expected Size: ~{size_mb:.1f} MB")

    # Check if dataset is downloaded locally
    benchmarks_dir = _get_data_root() / "benchmarks"
    dataset_dir = benchmarks_dir / name

    if dataset_dir.exists() and any(dataset_dir.iterdir()):
        click.echo(f"Status: Downloaded locally")
        click.echo(f"Local Path: {dataset_dir}")
    else:
        click.echo(f"Status: Not downloaded on local system")


def _get_data_root():
    """Lazy import helper for get_data_root"""
    from profuse.data.utils import get_data_root

    return get_data_root()


if __name__ == "__main__":
    cli()
