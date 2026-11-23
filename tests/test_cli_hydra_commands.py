"""The `profuse train|inference|ensemble|embed|baseline` subcommands forward their arguments to the Hydra modules."""
import os
import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from profuse import cli as cli_module

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "command, module",
    [
        ("train", "profuse.train"),
        ("inference", "profuse.inference"),
        ("ensemble", "profuse.ensemble"),
        ("embed", "profuse.embed_protein"),
        ("baseline", "profuse.baseline"),
    ],
)
def test_subcommand_forwards_arguments(monkeypatch, command, module):
    calls = []

    def fake_run_module(name, run_name=None, alter_sys=False):
        calls.append((name, run_name, alter_sys, list(sys.argv)))

    monkeypatch.setattr("runpy.run_module", fake_run_module)
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    args = ["dataset=cafa5", "dataset.aspect=MFO", "--cfg", "job", "--help"]
    result = CliRunner().invoke(cli_module.cli, [command, *args])

    assert result.exit_code == 0, result.output
    assert calls == [(module, "__main__", True, [module, *args])]


def test_subcommands_listed_in_help():
    result = CliRunner().invoke(cli_module.cli, ["--help"])
    assert result.exit_code == 0
    for command in ("train", "inference", "ensemble", "embed", "baseline"):
        assert f"  {command} " in result.output


def test_train_composes_config_end_to_end(tmp_path):
    env = dict(os.environ, WANDB_MODE="disabled", PYTHONPATH=str(REPO_ROOT))
    proc = subprocess.run(
        [sys.executable, "-m", "profuse.cli", "train", "dataset=cafa5", "dataset.aspect=MFO", "--cfg", "job"],
        cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=300,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "source: ${env.paths.benchmarks_dir}/cafa5" in proc.stdout
