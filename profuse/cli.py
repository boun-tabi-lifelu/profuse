import click
from typing import List, Optional
from pathlib import Path

@click.group()
def cli():
    """ProFuSE: A Benchmarking Library for Structure-based Protein Function Prediction"""
    pass

@cli.command()
@click.option('--uniprot', required=True, help='UniProt release version (e.g., 2023_01)')
@click.option('--go-evidence-codes', required=True, help='GO evidence codes (comma-separated, e.g., EXP,IDA,IPI)')
def download_dataset(uniprot: str, go_evidence_codes: str):
    """Download protein dataset from UniProt and corresponding structures."""
    from profuse.data import download
    evidence_codes = go_evidence_codes.split(',')
    download.fetch_dataset(uniprot_version=uniprot, evidence_codes=evidence_codes)

@cli.command()
@click.argument('dataset_type')
@click.option('--input', required=True, help='Input data directory path')
@click.option('--output', required=True, help='Output dataset path')
def create_dataset(dataset_type: str, input: str, output: str):
    """Create a curated dataset from downloaded data."""
    from profuse.data import create
    create.make_dataset(dataset_type=dataset_type, input_path=input, output_path=output)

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
    
    split.create_split(split_type=split_type, dataset_path=dataset, output_path=output)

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