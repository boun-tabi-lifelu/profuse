from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).parent.parent.parent
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "eval_hf_min10_models.py"


def test_eval_hf_min10_models_dry_run_smoke(tmp_path: Path) -> None:
    benchmark_root = tmp_path / "benchmarks"
    cafa3_root = benchmark_root / "profuse-cafa3-l-min10"
    cafa5_root = benchmark_root / "profuse-cafa5-l-min10"
    shared_cafa5_root = benchmark_root / "cafa5"

    cafa3_root.mkdir(parents=True)
    cafa5_root.mkdir(parents=True)
    shared_cafa5_root.mkdir(parents=True)

    (cafa3_root / "test.csv").write_text("uid,seq_hard\nP1,1\n")
    (cafa3_root / "go.obo").write_text("format-version: 1.2\n")
    (cafa5_root / "test.csv").write_text("uid,seq_hard\nP2,1\n")
    (shared_cafa5_root / "go-basic.obo").write_text("format-version: 1.2\n")

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--dry-run",
            "--benchmark-root",
            str(benchmark_root),
            "--model-repo",
            "lifelu/deepgoplus-w-esm1b-cafa3-mfo-s10-02032026",
            "--model-repo",
            "lifelu/deepgoplus-w-esm1b-pcafa5-mfo-s10-02032026",
        ],
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["dry_run"] is True
    assert len(payload["models"]) == 2

    first_plan = payload["models"][0]["plan"]
    assert first_plan["aspect"] == "MFO"
    assert first_plan["benchmark"]["benchmark_id"] == "profuse-cafa3-l-min10"
    assert first_plan["benchmark"]["go_obo_path"].endswith("profuse-cafa3-l-min10/go.obo")

    second_plan = payload["models"][1]["plan"]
    assert second_plan["benchmark"]["benchmark_id"] == "profuse-cafa5-l-min10"
    assert second_plan["benchmark"]["go_obo_path"].endswith("cafa5/go-basic.obo")
