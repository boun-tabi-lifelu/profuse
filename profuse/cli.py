import click
from typing import List, Optional
from pathlib import Path
from profuse.data.downloaders import UniProtDownloader, PDBDownloader, AFDBDownloader, GODownloader
from profuse.evaluation.cafa_configs import Cafa_configs
from profuse.evaluation.evaluator import Evaluator
import json
from profuse.data.dataset import ProteinDataset, ProteinRecord, GOAnnotation
from profuse.data.structural_utils import check_foldseek
from profuse.data.split import StructuralSimilaritySplit, RandomSplit, SpeciesSplit, SequenceSimilaritySplit, TemporalSplit
from profuse.data.utils import get_data_root


@click.group(invoke_without_command=True)
@click.pass_context
def cli(ctx):
    """ProFuSE: A Benchmarking Library for Structure-based Protein Function Prediction"""
    if ctx.invoked_subcommand is None:
        click.echo(ctx.get_help())

@cli.command()
@click.option('--uniprot-version', help='UniProt release version (e.g., 2023_01)')
@click.option('--go-version', help='GO release version (e.g., 2024-11-03)')
@click.option('--dataset-file', help='Path to existing protein dataset file (JSON or pickle)')
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path, file_okay=False),
    default=lambda: get_data_root() / "raw",
    show_default="data/raw (or $PROFUSE_DATA_DIR/raw if set)",
    help="Where raw downloads will be stored.",
)
@click.option('--structure-format', default='pdb', type=click.Choice(['pdb', 'mmcif', 'cif', 'bcif']), help='Structure format for PDB downloads')
@click.option('--max-workers', default=8, type=int, help='Number of parallel workers for structure downloads')
@click.option('--afdb-version', default=4, type=int, help='AlphaFold DB version')
@click.pass_context
def download_dataset(ctx, uniprot_version: Optional[str], go_version: Optional[str], 

                     dataset_file: Optional[str], output_dir: str,
                     structure_format: str, max_workers: int, afdb_version: int):
    """
    This command downloads data from UniProt, GO, and structures (PDB/AlphaFold) from existing datasets.
    It uses the new ProteinDataset schema for interoperability.
    
    Examples:
        # Download UniProt data
        profuse download-dataset --uniprot-version 2024_04
        
        # Download GO data
        profuse download-dataset --go-version 2024-11-03
        
        # Download structures from existing dataset
        profuse download-dataset --dataset-file data/datasets/dataset.json --download-structures
        
        # Download everything
        profuse download-dataset --uniprot-version 2024_04 --go-version 2024-11-03 --dataset-file data/2024_04/dataset.json
    """
    from profuse.data.downloaders import UniProtDownloader, PDBDownloader, AFDBDownloader, GODownloader
    from profuse.data.dataset import ProteinDataset
    import json
    import pickle


    if not any([uniprot_version, go_version, dataset_file]):
        click.echo(ctx.get_help())
        ctx.exit()

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    click.echo(f"Downloading data to {output_path}")

    # Step 1: Download UniProt data
    if uniprot_version:
        click.echo(f"Step 1: Downloading UniProt data (version {uniprot_version})...")

        uniprot_dir = output_path / "uniprot" / f"release_{uniprot_version}"
        uniprot_downloader = UniProtDownloader(uniprot_dir)
        
        uniprot_json_path = uniprot_downloader.download(
            version=uniprot_version,
            output_filename=f"uniprot_{uniprot_version}"
        )[0]
        click.echo(f"Downloaded UniProt data to {uniprot_json_path}")
    
    # Step 2: Download GO data
    if go_version:
        click.echo(f"Step 2: Downloading GO data (version {go_version})...")

        go_dir = output_path / "go"
        go_downloader = GODownloader(go_dir)

        go_csv_path = go_downloader.download_and_extract(go_version)
        click.echo(f"Downloaded GO data to {go_csv_path}")

    # Step 3: Download structures from existing dataset
    if dataset_file:
        click.echo(f"Step 3: Loading dataset from {dataset_file}...")

        dataset_path = Path(dataset_file)
        if not dataset_path.exists():
            raise click.UsageError(f"Dataset file not found: {dataset_file}")

        # Load dataset
        dataset = ProteinDataset()
        if dataset_path.suffix == '.json':
            dataset.load(dataset_path)
        elif dataset_path.suffix == '.pkl':
            with open(dataset_path, 'rb') as f:
                dataset = pickle.load(f)
        else:
            raise click.UsageError(f"Unsupported dataset format: {dataset_path.suffix}. Use .json or .pkl")

        click.echo(f"Loaded dataset with {len(dataset.records)} proteins")

        dataset.download_structures(output_path=output_path, format=structure_format, max_workers=max_workers)
        click.echo(f"Downloaded structures to {output_path}")

    click.echo("Download completed successfully!")

@cli.command()
@click.option('--uniprot-version', help='UniProt release version (e.g., 2023_01)')
@click.option('--go-version', help='GO release version (e.g., 2024-11-03)')
@click.option('--evidence-codes', help='GO evidence codes to filter (comma-separated, e.g., EXP,IDA,IPI)')
@click.option('--protein-ids', help='Specific protein IDs to include (comma-separated)')
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path, file_okay=False),
    default=lambda: get_data_root(),
    show_default="data/ (or $PROFUSE_DATA_DIR/ if set)",
    help="Where files will be stored.",
)
@click.option('--structure-source', type=click.Choice(['pdb', 'afdb']), help='Structure source for dataset (optional - omit for sequence-only dataset)')
@click.option('--extract-pdb-chains', is_flag=True, help='Extract PDB chain sequences (optional)')
@click.option('--download-structures', is_flag=True, help='Download PDB and AlphaFold structures (optional)')
@click.option('--structure-format', default='pdb', type=click.Choice(['pdb', 'mmcif', 'cif', 'bcif']), help='Structure format for PDB downloads')
@click.option('--max-workers', default=8, help='Number of parallel workers for structure downloads')
@click.option('--afdb-version', default=4, help='AlphaFold DB version')
@click.option('--sequence-only', is_flag=True, help='Create sequence-only dataset (no structures)')
@click.option('--name', required=True, help='Name for the output dataset (used as folder)')
@click.pass_context
def create_dataset(ctx, uniprot_version: Optional[str], go_version: Optional[str], 
                   evidence_codes: Optional[str], protein_ids: Optional[str],
                   output_dir: str, name: str, structure_source: Optional[str], extract_pdb_chains: bool, 
                   download_structures: bool, structure_format: str, max_workers: int, 
                   afdb_version: int, sequence_only: bool):
    """
    This command creates datasets by downloading and processing data from UniProt, GO, PDB, and AlphaFold DB.
    It uses the new ProteinDataset schema for interoperability and provides a unified workflow.
    
    Examples:
        # Create a sequence-only dataset with experimental evidence codes
        profuse create-dataset --uniprot-version 2024_04 --go-version 2024-11-03 --evidence-codes EXP,IDA,IPI --sequence-only
        
        # Create a PDB structure dataset
        profuse create-dataset --uniprot-version 2024_04 --structure-source pdb --download-structures
        
        # Create an AlphaFold structure dataset
        profuse create-dataset --uniprot-version 2024_04 --structure-source afdb --download-structures
        
        # Create full dataset with all features
        profuse create-dataset --uniprot-version 2024_04 --go-version 2024-11-03 --evidence-codes EXP,IDA,IPI --download-structures --extract-pdb-chains
    """
    from profuse.data.downloaders import UniProtDownloader, PDBDownloader, AFDBDownloader, GODownloader
    from profuse.data.dataset import ProteinDataset, ProteinRecord, GOAnnotation
    import json
    import pandas as pd

    if not any([uniprot_version, go_version, evidence_codes, protein_ids, structure_source, extract_pdb_chains, download_structures, sequence_only, name]):
        click.echo(ctx.get_help())
        ctx.exit()
    
    root_path = Path(output_dir)
    output_path = root_path / "benchmarks" / name

    output_path.mkdir(parents=True, exist_ok=True)
        
    click.echo(f"Creating dataset in {output_path}")

    # Initialize dataset
    dataset = ProteinDataset()

    # Step 1: Download and process UniProt data
    if uniprot_version or protein_ids:
        click.echo("Step 1: Downloading and processing UniProt data...")
        
        uniprot_dir = root_path / "raw" / "uniprot" / f"release_{uniprot_version}"
        uniprot_downloader = UniProtDownloader(uniprot_dir)

        # Parse evidence codes
        evidence_codes_list = None
        if evidence_codes:
            evidence_codes_list = [code.strip() for code in evidence_codes.split(',')]

        # Download UniProt data
        dataset = uniprot_downloader.download(
            version=uniprot_version,
            evidence_codes=evidence_codes_list,
            dataset_name=name, 
            extract_pdb_chains=extract_pdb_chains
        )[1]
        
        # If structure source is specified, filter to only that source
        if structure_source:
            click.echo(f"Filtering to {structure_source} structures only...")
            dataset.filter_by_structure_source(structure_source)

        click.echo(f"Downloaded UniProt data to {uniprot_downloader.output_dir}")
        #click.echo(f"Loaded {len(dataset.records)} protein records from UniProt")
    
    # Step 2: Download GO data
    if go_version:
        click.echo("Step 2: Downloading GO data...")
        
        go_dir = root_path / "raw" / "go"
        go_downloader = GODownloader(go_dir)

        go_csv_path = go_downloader.download_and_extract(go_version)
        click.echo(f"Downloaded GO data to {go_csv_path}")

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
        dataset.download_structures(output_path=output_path, format=structure_format, max_workers=max_workers)
        click.echo(f"Downloaded structures to {output_path}")

    # Step 5: Save dataset in multiple formats
    click.echo("Step 5: Saving dataset...")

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
        "download_structures": download_structures
    }

    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)

    # Save summary statistics
    stats_path = output_path / "statistics.txt"
    with open(stats_path, 'w') as f:
        f.write("Dataset Statistics\n")
        f.write("==================\n\n")
        f.write(f"Total proteins: {len(dataset.records)}\n")
        f.write(f"Total GO annotations: {sum(len(rec.go_annotations) for rec in dataset.records.values())}\n")
        f.write(f"Total structures: {sum(len(rec.structures) for rec in dataset.records.values())}\n")

        if not sequence_only:
            # Count by structure source
            pdb_count = sum(1 for rec in dataset.records.values()
                           for struct in rec.structures if struct.source == "pdb")
            afdb_count = sum(1 for rec in dataset.records.values()
                            for struct in rec.structures if struct.source == "afdb")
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
@click.argument('split_type')
@click.option('--dataset', required=True, help='Dataset name, dataset should be under ./data/benchmarks')
@click.option("--dataset-2", "dataset2", 
    help="Second-release dataset name (required for temporal split)",
)
@click.option('--output',  "output_path",  help='Output split path')
@click.option('--test-ratio', default=0.1, type=float, help='Test ratio')
@click.option('--val-ratio', default=0.1, type=float, help='Validation ratio')
@click.option('--seed', default=42, type=int, help='Random seed')
@click.option('--thresholds', default=[0.3, 0.4, 0.7, 0.95], multiple=True, type=float, help='Thresholds for sequence similarity split')
@click.option('--species', help='Species for species split')
@click.option('--test-species', help='Test species for species split')

def create_split(split_type: str, dataset: str, output_path: str, test_ratio: float, val_ratio: float, seed: int, species: str, test_species: str, thresholds: List[float], dataset2: str = None):
    """Create dataset splits based on specified criteria."""

    from profuse.data.split import StructuralSimilaritySplit, RandomSplit, SpeciesSplit, SequenceSimilaritySplit, TemporalSplit
    root_path = get_data_root() / "benchmarks" / dataset
    if (output_path is None):
        output_path = root_path / f"{split_type}_split"
    else:
        output_path = Path(output_path)
        
    output_path.mkdir(parents=True, exist_ok=True)

    dataset_file_path = root_path / "dataset.json"
    if not dataset_file_path.exists():
        raise click.UsageError(f"Dataset file not found: {dataset_file_path}. Please ensure the dataset exists in the specified path.")

    if split_type == 'random':
        RandomSplit(dataset_path=dataset_file_path, output_path=output_path, test_ratio=test_ratio, val_ratio=val_ratio, seed=seed).split_and_save()
    elif split_type == 'sequence_similarity':
        SequenceSimilaritySplit(thresholds=thresholds, dataset_path=dataset_file_path, output_path=output_path, test_ratio=test_ratio, val_ratio=val_ratio, seed=seed).split_and_save()
    elif split_type == 'structural_similarity':
        check_foldseek()
        StructuralSimilaritySplit(thresholds=thresholds, dataset_path=dataset_file_path, output_path=output_path, test_ratio=test_ratio, val_ratio=val_ratio, seed=seed).split_and_save()
    elif split_type == 'temporal':
        if dataset2 is None:
            raise click.BadParameter(
                "You must supply --dataset-2 when using the temporal split.",
                param_hint="--dataset-2",
            )
        dataset2_file_path = get_data_root() / "benchmarks" / dataset2 / "dataset.json"
        if not dataset2_file_path.exists():
            raise click.UsageError(f"Second dataset file not found: {dataset2_file_path}. Please ensure the second dataset exists in the specified path.")
        
        TemporalSplit(dataset_path=dataset_file_path, dataset_path_2=dataset2_file_path
                      , output_path=output_path, test_ratio=test_ratio, val_ratio=val_ratio, seed=seed).split_and_save()
    elif split_type == 'species':
        SpeciesSplit(species=species, test_species=test_species, dataset_path=dataset_file_path, output_path=output_path, test_ratio=test_ratio, val_ratio=val_ratio, seed=seed).split_and_save()
    else:
        raise ValueError(f"Unknown split type: {split_type}")


@cli.group()
def evaluate():
    """Evaluate protein function prediction models."""
    pass

@evaluate.command()
@click.argument("dataset")
@click.argument("predictions_dir")
@click.option("--output", "-o", help="Path to save evaluation results")
@click.option("--version","-v", help="Go obo version (default: latest)", default="latest")
@click.option("--go-obo", help="Path to custom GO OBO file (overrides --version)")
@click.option("--cafa-metric", multiple=True, help="CAFA metrics to return (e.g., Fmax, Smin, wFmax, wSmin). Can specify multiple times.")
@click.option("--cafa-param", multiple=True, help="Extra CAFA evaluator parameters as key=value pairs (can specify multiple times)")
def benchmark(dataset: str, predictions_dir: str, output: Optional[str], version: Optional[str], go_obo: Optional[str], cafa_metric: tuple, cafa_param: tuple):
    #todo version acceptance find the appropriate go obo file and download it if not provided
    """Evaluate model predictions on benchmark datasets (Profuse + CAFA)."""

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

if __name__ == '__main__':
    cli()
