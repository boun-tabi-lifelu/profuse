from click.testing import CliRunner
import click
from pathlib import Path
from typing import Optional

class EvaluationDownloader:

    @classmethod
    def download_go_obo(cls, go_obo: str = None, go_obo_version: str = None):
        """
        Download the GO OBO file if not provided or if a specific version is requested.

        :param go_obo: Path to the GO OBO file. If None, it will be downloaded.
        :param go_obo_version: Specific version of the GO OBO file to download.
        :return: Path to the resolved GO OBO file.
        """
        # If go_obo is already provided, just return it
        if go_obo:
            return go_obo

        # If no version specified, return None (let the evaluator handle default)
        if not go_obo_version:
            return None

        click.echo(f"Downloading GO OBO file for version {go_obo_version}...")

        # Import here to avoid circular imports
        from profuse.cli import download_dataset
        from profuse.data.utils import get_data_root

        runner = CliRunner()

        # Call download_dataset with go-version parameter
        result = runner.invoke(download_dataset, [
            '--go-version', go_obo_version
        ])

        if result.exit_code != 0:
            raise click.ClickException(f"Failed to download GO OBO version {go_obo_version}: {result.output}")

        # Construct the expected path based on download_dataset behavior
        data_root = get_data_root()

        # Try different possible locations where the GO OBO file might be saved
        possible_paths = [
            data_root / "raw" / "go" / f"go-{go_obo_version}.obo",
            data_root / "raw" / "go" / "go-basic.obo",
            data_root / "cafa5" / "go-basic.obo",  # Based on your current structure
            data_root / f"go-{go_obo_version}.obo"
        ]

        for go_obo_path in possible_paths:
            if go_obo_path.exists():
                click.echo(f"Found GO OBO file at {go_obo_path}")
                return str(go_obo_path)

        # If none found, raise an error
        raise click.ClickException(f"GO OBO file not found after download for version {go_obo_version}. Searched paths: {[str(p) for p in possible_paths]}")


    @classmethod
    def download_benchmark_dataset(cls, name: str) -> bool:
        """
        Download a benchmark dataset if it doesn't exist locally.

        :param name: Name of the benchmark dataset to download.
        :return: True if download was successful or dataset already exists.
        """
        from profuse.data.utils import get_data_root

        # Check if dataset already exists
        dataset_path = get_data_root() / "benchmarks" / name / "dataset.json"
        if dataset_path.exists():
            click.echo(f"Benchmark dataset '{name}' already exists at {dataset_path.parent}")
            return True

        click.echo(f"Downloading benchmark dataset '{name}'...")

        # Import here to avoid circular imports
        from profuse.cli import download_dataset

        runner = CliRunner()

        # Map dataset names to download_dataset options
        download_options = {
            'cafa5': ['--cafa5'],
            'blast_knn': ['--blast-knn'],
            'PDBch': ['--blast-knn']  # Assuming PDBch uses blast-knn for now
        }

        if name not in download_options:
            raise click.ClickException(f"Unknown benchmark dataset: {name}")

        # Call download_dataset with appropriate flags
        result = runner.invoke(download_dataset, download_options[name])

        if result.exit_code != 0:
            raise click.ClickException(f"Failed to download benchmark dataset {name}: {result.output}")

        # Verify the dataset was downloaded
        if dataset_path.exists():
            click.echo(f"Successfully downloaded benchmark dataset '{name}' to {dataset_path.parent}")
            return True
        else:
            click.echo(f"Warning: Download completed but dataset.json not found at expected location {dataset_path}")
            return False
