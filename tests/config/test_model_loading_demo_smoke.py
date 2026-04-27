"""Smoke tests for the unified model loading demo program."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

from profuse.models.prediction_heads.classifier import FunctionHeadConfig
from profuse.models.sequential.emb_mlp import EmbeddingMLP


PROJECT_ROOT = Path(__file__).parent.parent.parent
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "model_loading_demo.py"


def _run_demo(*args: str) -> dict[str, object]:
    result = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), *args],
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, (
        f"command failed: {args}\n"
        f"stdout:\n{result.stdout}\n"
        f"stderr:\n{result.stderr}"
    )
    return json.loads(result.stdout)


def _build_embedding_model() -> EmbeddingMLP:
    return EmbeddingMLP(
        encoder_dim=64,
        source_name="test_src",
        head=FunctionHeadConfig(output_dim=3, hidden_dims=[8], dropout=0.0),
    )


def _write_base_model_artifacts(root: Path) -> None:
    model = _build_embedding_model()
    OmegaConf.save(
        OmegaConf.create(
            {
                "_target_": "profuse.models.sequential.emb_mlp.EmbeddingMLP",
                "encoder_dim": 64,
                "source_name": "test_src",
                "head": {
                    "output_dim": 3,
                    "hidden_dims": [8],
                    "dropout": 0.0,
                },
            }
        ),
        root / "config.yaml",
    )
    torch.save(model.state_dict(), root / "model.pt")


def test_create_from_registry_key_smoke() -> None:
    payload = _run_demo(
        "create",
        "--model",
        "embedding_mlp",
        "--set",
        "encoder_dim=64",
        "--set",
        "source_name=test_src",
        "--set",
        "head.output_dim=3",
        "--set",
        "head.hidden_dims=[8]",
        "--set",
        "head.dropout=0.0",
    )

    assert payload["command"] == "create"
    assert payload["model_class"] == "EmbeddingMLP"
    assert payload["parameter_count"] > 0


def test_create_from_config_file_smoke(tmp_path: Path) -> None:
    config_path = tmp_path / "embedding_mlp.yaml"
    OmegaConf.save(
        OmegaConf.create(
            {
                "_target_": "profuse.models.sequential.emb_mlp.EmbeddingMLP",
                "encoder_dim": 64,
                "source_name": "test_src",
                "head": {
                    "output_dim": 3,
                    "hidden_dims": [8],
                    "dropout": 0.0,
                },
            }
        ),
        config_path,
    )

    payload = _run_demo("create", "--config", str(config_path))

    assert payload["command"] == "create"
    assert payload["model_class"] == "EmbeddingMLP"
    assert payload["config_path"] == str(config_path)


def test_load_pretrained_local_base_model_layout_smoke(tmp_path: Path) -> None:
    _write_base_model_artifacts(tmp_path)

    payload = _run_demo("load-pretrained", "--source", str(tmp_path))

    assert payload["command"] == "load-pretrained"
    assert payload["artifact_format"] == "base_model"
    assert payload["model_class"] == "EmbeddingMLP"


def test_load_pretrained_local_hub_layout_smoke(tmp_path: Path) -> None:
    model = _build_embedding_model()
    model._save_pretrained(str(tmp_path))

    payload = _run_demo("load-pretrained", "--source", str(tmp_path))

    assert payload["command"] == "load-pretrained"
    assert payload["artifact_format"] == "hub"
    assert payload["model_class"] == "EmbeddingMLP"


def test_convert_base_model_to_hub_smoke(tmp_path: Path) -> None:
    source_dir = tmp_path / "base_model_source"
    output_dir = tmp_path / "hub_output"
    source_dir.mkdir()
    _write_base_model_artifacts(source_dir)

    payload = _run_demo(
        "convert-artifacts",
        "--source",
        str(source_dir),
        "--target-format",
        "hub",
        "--output-dir",
        str(output_dir),
    )

    assert payload["command"] == "convert-artifacts"
    assert payload["source_format"] == "base_model"
    assert payload["target_format"] == "hub"
    assert (output_dir / "config.json").exists()
    assert (output_dir / "pytorch_model.safetensors").exists()

    loaded = _run_demo("load-pretrained", "--source", str(output_dir))
    assert loaded["artifact_format"] == "hub"
    assert loaded["model_class"] == "EmbeddingMLP"


def test_convert_hub_to_base_model_smoke(tmp_path: Path) -> None:
    source_dir = tmp_path / "hub_source"
    output_dir = tmp_path / "base_model_output"
    source_dir.mkdir()
    model = _build_embedding_model()
    model._save_pretrained(str(source_dir))

    payload = _run_demo(
        "convert-artifacts",
        "--source",
        str(source_dir),
        "--target-format",
        "base_model",
        "--output-dir",
        str(output_dir),
    )

    assert payload["command"] == "convert-artifacts"
    assert payload["source_format"] == "hub"
    assert payload["target_format"] == "base_model"
    assert (output_dir / "config.yaml").exists()
    assert (output_dir / "model.pt").exists()

    loaded = _run_demo("load-pretrained", "--source", str(output_dir))
    assert loaded["artifact_format"] == "base_model"
    assert loaded["model_class"] == "EmbeddingMLP"


def test_catalog_artifacts_dry_run_smoke(tmp_path: Path) -> None:
    payload = _run_demo(
        "catalog-artifacts",
        "--output-root",
        str(tmp_path),
        "--dry-run",
    )

    assert payload["command"] == "catalog-artifacts"
    planned = {item["model_key"] for item in payload["planned"]}
    skipped = {item["model_key"] for item in payload["skipped"]}

    assert {"protein_cnn", "protein_structure_gnn", "protein_embedding_mlp"} <= planned
    assert {
        "protein_sequence_transformer_mlp",
        "protein_go_fusion",
        "protein_layer_fusion",
        "ensemble",
    } <= skipped
    assert payload["created"] == []
