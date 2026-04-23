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
            "experiments/scripts/deepgoplus/lifelu/cafa3/run_deepgoplus_s50.sh",
            "--split-type",
            "sequence_similarity",
            "--split-thresholds",
            "0.5,0.7,0.95",
            "--dry-run",
        ],
        [
            "bash",
            "experiments/scripts/po2go/lifelu/cafa3/run_po2go_pretrained_s50.sh",
            "--dry-run",
        ],
        [
            "bash",
            "experiments/scripts/deepfri/lifelu/pdbch/run_deepfri_struct.sh",
            "--dry-run",
        ],
        [
            "bash",
            "experiments/scripts/deepgoplus/lifelu/cafa3/run_ensemble_diamond_s50.sh",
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
