"""Smoke tests for split runner shell scripts (dry-run mode)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).parent.parent.parent


@pytest.mark.parametrize(
    "cmd",
    [
        [
            "bash",
            "experiments/scripts/deepgoplus/run_deepgoplus.sh",
            "cafa3",
            "deepgoplus_s50",
            "50",
            "--split-type",
            "sequence_similarity",
            "--split-thresholds",
            "0.5,0.7,0.95",
            "--dry-run",
        ],
        [
            "bash",
            "experiments/scripts/structgnn/run_structgnn_onehot_pdbch.sh",
            "--dry-run",
        ],
        [
            "bash",
            "experiments/scripts/deepgoplus/run_deepgoplus_ensemble.sh",
            "diamond",
            "50",
            "--dry-run",
        ],
        [
            "bash",
            "experiments/scripts/diamond/cafa3/run_diamond_baseline.sh",
            "--dry-run",
        ],
        [
            "bash",
            "experiments/scripts/deepgoplus/run_deepgoplus.sh",
            "cafa3",
            "deepgoplus_vanilla",
            "--dry-run",
        ],
    ],
)
def test_split_scripts_dry_run(cmd: list[str]) -> None:
    env = os.environ.copy()
    env.setdefault("PYTHON_BIN", "python3")

    result = subprocess.run(
        cmd,
        cwd=PROJECT_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, (
        f"command failed: {' '.join(cmd)}\n"
        f"stdout:\n{result.stdout}\n"
        f"stderr:\n{result.stderr}"
    )
