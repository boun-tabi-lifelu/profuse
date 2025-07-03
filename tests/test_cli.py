from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner
from profuse.cli import cli


@pytest.fixture()
def runner():
    """Provides a reusable Click test runner for every test."""
    return CliRunner()


@pytest.fixture(autouse=True)
def isolate_tmp_dir(monkeypatch):
    """Forces every Path.exists call to succeed so the CLI never hits the real FS."""
    def _fake_exists(self: Path):
        # Pretend *every* path exists inside the temporary workspace.
        return True

    monkeypatch.setattr(Path, "exists", _fake_exists, raising=False)
    yield


@pytest.fixture(autouse=True)
def mock_download_calls(monkeypatch):
    """Mocks all heavy-weight download helpers so the CLI finishes instantly."""
    dummy = MagicMock()
    monkeypatch.setattr("profuse.cli.download.fetch_uniprot", dummy)
    monkeypatch.setattr("profuse.cli.download.extract_pdb_chain_sequences", dummy)
    monkeypatch.setattr("profuse.cli.download.filter_redundant_sequences", dummy)
    monkeypatch.setattr("profuse.cli.download.create_final_df", dummy)
    monkeypatch.setattr("profuse.cli.download.fetch_pdb", dummy)
    monkeypatch.setattr("profuse.cli.download.fetch_afdb", dummy)
    monkeypatch.setattr("profuse.cli.download.fetch_go", lambda go_version: Path(f"{go_version}.obo"))
    monkeypatch.setattr("profuse.cli.download.extract_go_terms", dummy)
    yield

@pytest.mark.integration
def test_cli_help_shows_usage(runner):
    """Checks --help prints usage text and exits with code 0."""
    res = runner.invoke(cli, ["download-dataset", "--help"])
    assert res.exit_code == 0
    assert "download and preprocess protein-related datasets" in res.output
    
@pytest.mark.parametrize(
    "args",
    [
        # full pipeline (UniProt + evidence codes)
        [
            "download-dataset",
            "--uniprot",
            "2010_01",
            "--go-evidence-codes",
            "EXP,IDA",
        ],
        # fetch only PDB structures (pretend filtered files already exist)
        ["download-dataset", "--pdb", "2010_01"],
        # fetch only AlphaFoldDB structures
        ["download-dataset", "--afdb", "2010_01"],
        # GO only
        ["download-dataset", "--go", "2024-11-03"],
    ],
)

@pytest.mark.integration
def test_cli_valid_combinations(runner, args):
    """Ensures every allowed flag combination completes without error."""
    res = runner.invoke(cli, args)
    assert res.exit_code == 0, res.stdout + res.stderr

@pytest.mark.parametrize(
    "args, expected_msg",
    [
        (
            ["download-dataset", "--uniprot", "2010_01"],
            "Both --uniprot and --go-evidence-codes must be used together",
        ),
        (
            ["download-dataset", "--go-evidence-codes", "EXP,IDA"],
            "Both --uniprot and --go-evidence-codes must be used together",
        ),
        (
            [
                "download-dataset",
                "--uniprot",
                "2010_01",
                "--go-evidence-codes",
                "EXP",
                "--pdb",
                "2010_01",
            ],
            "--go-evidence-codes cannot be used with",
        ),
        (
            [
                "download-dataset",
                "--go-evidence-codes",
                "EXP",
                "--afdb",
                "2010_01",
            ],
            "--go-evidence-codes cannot be used with",
        ),
    ],
)

@pytest.mark.integration
def test_cli_invalid_combinations(runner, args, expected_msg):
    """Verifies mutually-exclusive / missing-option errors are surfaced."""
    res = runner.invoke(cli, args)
    assert res.exit_code != 0
    assert expected_msg in res.output

@pytest.mark.integration
def test_cli_pdb_without_filtered_file_fails(runner, monkeypatch):
    """Confirms the CLI aborts if --pdb is given but the prerequisite CSV is absent."""
    # Make Path.exists return False so the check triggers
    monkeypatch.setattr(Path, "exists", lambda self: False, raising=False)
    res = runner.invoke(cli, ["download-dataset", "--pdb", "2099_99"])
    assert res.exit_code != 0
    assert "Missing" in res.output