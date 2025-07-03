import click
from typing import List, Optional
from pathlib import Path
from profuse.data import download
from profuse.data import create

@click.group()
def cli():
    """ProFuSE: A Benchmarking Library for Structure-based Protein Function Prediction"""
    pass

@cli.command()
@click.option('--uniprot', help='UniProt release version (e.g., 2023_01)')
@click.option('--pdb', help='Download PDB structures for a specific UniProt release (e.g., 2023_01)')
@click.option('--afdb', help='Download AlphaFold structures for a specific UniProt release (e.g., 2023_01)')
@click.option('--go', help='GO release version (e.g., 2024-11-03)')
@click.option('--go-evidence-codes', help='GO evidence codes (comma-separated, e.g., EXP,IDA,IPI)')
def download_dataset(uniprot: Optional[str], pdb: Optional[str], afdb: Optional[str],
                     go: Optional[str], go_evidence_codes: Optional[str]):
    """
    CLI command to download and preprocess protein-related datasets from various sources.

    This command allows users to retrieve data from UniProt, AlphaFoldDB (AFDB), PDB, and the Gene Ontology (GO),
    as well as apply filtering based on GO evidence codes. It supports different modes of operation depending
    on the options provided.

    Options:
        --uniprot <version>:
            UniProt release version (e.g., "2023_01"). Must be used with --go-evidence-codes for filtering.

        --go-evidence-codes <codes>:
            Comma-separated list of GO evidence codes to filter UniProt data (e.g., "EXP,IDA,IPI").
            Must be used with --uniprot and is mutually exclusive with --pdb, --afdb, and --go.

        --pdb <version>:
            Download PDB structures using previously filtered UniProt data for the given release version.
            Requires existence of a filtered_go_annotations.csv file in the corresponding release directory.

        --afdb <version>:
            Download AlphaFoldDB structures using previously filtered UniProt data.
            Requires existence of a filtered_go_annotations.csv file in the corresponding release directory.

        --go <version>:
            Download a specific version of the GO OBO ontology file and extract its terms.

    Workflow Modes:
        - UniProt + GO Evidence Code Filtering: Downloads and filters UniProt data, extracts PDB chains,
          removes redundancy using CD-HIT, and compiles a final DataFrame.

        - Structure Only (PDB or AFDB): Skips filtering and downloads structural data using existing files.

        - GO Only: Downloads and parses the GO OBO file.

    Raises:
        click.UsageError:
            Raised when invalid option combinations are provided or expected input files are missing.

    Example Usages:
        $ profuse download-dataset --uniprot 2024_04 --go-evidence-codes EXP,IDA
        $ profuse download-dataset --pdb 2024_04
        $ profuse download-dataset --go 2024-11-03
        $ profuse download-dataset --afdb 2024_04
    """
    try:
        # --- VALIDATION RULES ---
        # If --go-evidence-codes is provided, then --pdb, --afdb, and --go must NOT be used
        if go_evidence_codes and (pdb or afdb or go):
            raise click.UsageError("--go-evidence-codes cannot be used with --pdb, --afdb, or --go.")

        # If --go-evidence-codes is provided, --uniprot must be provided and vice versa
        if (go_evidence_codes and not uniprot) or (uniprot and not go_evidence_codes):
            raise click.UsageError("Both --uniprot and --go-evidence-codes must be used together.")

        # --- EXECUTION LOGIC ---
        if uniprot and go_evidence_codes:
            evidence_codes = go_evidence_codes.split(',')
            go_ev_filtered_path = download.fetch_uniprot(uniprot_version=uniprot, evidence_codes=evidence_codes)
            red_eliminated_path = go_ev_filtered_path.parent / "red_eliminated_0.95.csv"
            filtered_dat_filename = f"filtered_uniprot_sprot_{uniprot}.dat"
            filtered_dat_filename = Path(filtered_dat_filename)
            filtered_dat_path = go_ev_filtered_path.parent / filtered_dat_filename
            pdb_chains_path = download.extract_pdb_chain_sequences(input_file=filtered_dat_path)
            download.filter_redundant_sequences(input_csv=pdb_chains_path, output_csv=red_eliminated_path, sim_thresh=0.95, n_jobs=1)
            final_df_filename = f"final_df_{uniprot}.csv"
            final_df_filename= Path(final_df_filename)
            final_df_path = go_ev_filtered_path.parent / final_df_filename
            download.create_final_df(filtered_input_file=go_ev_filtered_path, pdb_chain_file=red_eliminated_path, output_file=final_df_path)

        if pdb:
            filtered_csv_path = Path(f"uniprot_release_{pdb}") / "filtered_go_annotations.csv"
            if not filtered_csv_path.exists():
                raise FileNotFoundError(f"Missing {filtered_csv_path}. You must run with --uniprot and --go-evidence-codes first.")

            output_dir = Path(f"uniprot_release_{pdb}") / "structures" / "pdb"
            download.fetch_pdb(filtered_csv=filtered_csv_path, output_dir=output_dir)

        if afdb:
            filtered_csv_path = Path(f"uniprot_release_{afdb}") / "filtered_go_annotations.csv"
            if not filtered_csv_path.exists():
                raise FileNotFoundError(f"Missing {filtered_csv_path}. You must run with --uniprot and --go-evidence-codes first.")

            output_dir = Path(f"uniprot_release_{afdb}") / "structures" / "afdb"
            download.fetch_afdb(filtered_csv=filtered_csv_path, output_dir=output_dir)

        if go:
            obo_file_path = download.fetch_go(go_version=go)
            download.extract_go_terms(file_path=obo_file_path)

        click.echo("Download(s) completed.")
    
    except FileNotFoundError as e:
        raise click.UsageError(str(e))


@cli.command()
@click.argument('dataset_type')
@click.option('--uniprot-input', required=True, help='Input UniProt data file path')
@click.option('--go-input', required=True, help='Input GO term data file path')
@click.option('--output', required=True, help='Output dataset file path')
def create_dataset(dataset_type: str, uniprot_input: str, go_input: str, output: str):
    """Create a curated dataset from downloaded data."""
    create.create_uniprot_dataset(
        dataset_type=dataset_type,
        uniprot_path=Path(uniprot_input),
        go_path=Path(go_input),
        output_path=Path(output)
    )

def check_foldseek():
    """Check if Foldseek is available in PATH."""
    import shutil
    if not shutil.which('foldseek'):
        raise RuntimeError(
            "Foldseek not found in PATH. Please install it following the instructions at:\n"
            "https://github.com/boun-tabi-lifelu/profuse#installing-foldseek"
        )

@cli.command()
@click.argument('split_type')
@click.option('--dataset', required=True, help='Input dataset path')
@click.option('--output', required=True, help='Output split path')
def create_split(split_type: str, dataset: str, output: str):
    """Create dataset splits based on specified criteria."""
    from profuse.data import split
    
    if split_type == 'structural_similarity':
        check_foldseek()
    elif split_type == 'random':
        split.create_random_split(dataset_path=dataset, output_path=output)
    elif split_type == 'species':
        split.create_species_split(dataset_path=dataset, output_path=output)
    elif split_type == 'sequence_similarity':
        split.create_sequence_similarity_split(dataset_path=dataset, output_path=output)
    else:
        raise ValueError(f"Unknown split type: {split_type}")
@cli.group()
def evaluate():
    """Evaluate protein function prediction models."""
    pass

@evaluate.command()
@click.argument('dataset')
@click.argument('predictions_dir')
@click.option('--output', '-o', help='Path to save evaluation results')
def benchmark(dataset: str, predictions_dir: str, output: Optional[str]):
    """
    Evaluate model predictions on benchmark datasets.
    
    Args:
        dataset: Name of benchmark dataset (e.g., pdbch, afch)
        predictions_dir: Directory containing model prediction files
        output: Optional path to save evaluation results
    """
    from profuse.evaluation.data import BenchmarkDataset
    from profuse.evaluation.metrics import evaluate_predictions
    import json
    
    # Load benchmark dataset
    benchmark = BenchmarkDataset(dataset)
    predictions_dir = Path(predictions_dir)
    
    results = {}
    
    # Evaluate each model's predictions
    for pred_file in predictions_dir.glob('*.csv'):
        model_name = pred_file.stem
        predictions = BenchmarkDataset.load_predictions(pred_file)
        metrics = evaluate_predictions(predictions, benchmark.ground_truth)
        results[model_name] = metrics

    
    # Print results
    for model, metrics in results.items():
        print(f"\n{model}:")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.4f}")
    
    # Save results if output path provided
    if output:
        output_path = Path(output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {output_path}")

if __name__ == '__main__':
    cli() 