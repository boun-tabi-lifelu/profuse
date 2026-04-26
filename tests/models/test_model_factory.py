"""Tests for the unified model instantiation utility."""

import torch.nn as nn
import torch
from omegaconf import OmegaConf

from profuse.models.base_model import BaseModel
import profuse.models.factory as factory_module
from profuse.models.factory import build_model_config, instantiate_model
from profuse.models.prediction_heads.classifier import FunctionHeadConfig
from profuse.models.schema.inputs import BatchProteinInput
from profuse.models.sequential.emb_mlp import EmbeddingMLP, EmbeddingMLPConfig


def _embedding_kwargs():
    return {
        "encoder_dim": 8,
        "source_name": "test_src",
        "head": {
            "output_dim": 3,
            "hidden_dims": [4],
            "dropout": 0.0,
        },
    }


def test_build_model_config_from_registry_key():
    cfg = build_model_config("embedding_mlp", init_kwargs=_embedding_kwargs())

    assert cfg["_target_"] == "profuse.models.sequential.emb_mlp.EmbeddingMLP"
    assert cfg["encoder_dim"] == 8
    assert cfg["head"]["output_dim"] == 3


def test_instantiate_model_from_registry_key_and_kwargs():
    model = instantiate_model("embedding_mlp", init_kwargs=_embedding_kwargs())

    assert isinstance(model, EmbeddingMLP)
    assert model.protein_encoder.feature_key == "test_src"


def test_instantiate_model_from_registry_key_uses_registry_resolution(monkeypatch):
    class _DummyModel(nn.Module):
        def __init__(self, width: int = 2):
            super().__init__()
            self.proj = nn.Linear(width, width)

    def fake_ensure(model_key: str) -> None:
        if model_key == "dummy_registry_key":
            factory_module.MODEL_REGISTRY[model_key] = _DummyModel
            return
        raise ValueError(f"unknown model key: {model_key}")

    monkeypatch.setattr(factory_module, "ensure_model_registered", fake_ensure)
    factory_module.MODEL_REGISTRY.pop("dummy_registry_key", None)

    model = instantiate_model("dummy_registry_key", init_kwargs={"width": 3})

    assert isinstance(model, _DummyModel)
    assert model.proj.in_features == 3


def test_base_model_create_from_explicit_class_and_structured_config():
    model = BaseModel.create(
        EmbeddingMLP,
        config=EmbeddingMLPConfig(
            encoder_dim=8,
            source_name="cfg_src",
            head=FunctionHeadConfig(output_dim=2, hidden_dims=[4], dropout=0.0),
        ),
    )

    assert isinstance(model, EmbeddingMLP)
    assert model.protein_encoder.feature_key == "cfg_src"


def test_instantiate_model_from_hub_config_dict():
    model = EmbeddingMLP(
        encoder_dim=8,
        source_name="hub_src",
        head=FunctionHeadConfig(output_dim=2, hidden_dims=[4], dropout=0.0),
    )

    roundtrip = instantiate_model(config=model.to_config_dict())

    assert isinstance(roundtrip, EmbeddingMLP)
    assert roundtrip.protein_encoder.feature_key == "hub_src"


def test_instantiate_model_embedding_mlp_with_non_recursive_head_config():
    cfg = OmegaConf.create(
        {
            "_target_": "profuse.models.sequential.emb_mlp.EmbeddingMLP",
            "_recursive_": False,
            "encoder_dim": 8,
            "source_name": "cfg_src",
            "head": {
                "_target_": "profuse.models.prediction_heads.classifier.FunctionPredictionHead",
                "output_dim": 3,
                "hidden_dims": [4],
                "dropout": 0.0,
                "activation": "relu",
            },
        }
    )

    model = instantiate_model(config=cfg)

    assert isinstance(model, EmbeddingMLP)
    head_cfg = model.heads[0].get_config()
    assert head_cfg["input_dim"] == 8
    assert head_cfg["output_dim"] == 3


def test_load_from_dir_supports_direct_model_target(tmp_path):
    model = EmbeddingMLP(
        encoder_dim=8,
        source_name="load_src",
        head=FunctionHeadConfig(output_dim=2, hidden_dims=[4], dropout=0.0),
    )
    save_dir = tmp_path / "loadable_model"
    save_dir.mkdir()

    cfg = OmegaConf.create(
        {
            "model": {
                "_target_": "profuse.models.sequential.emb_mlp.EmbeddingMLP",
                "encoder_dim": 8,
                "source_name": "load_src",
                "head": {
                    "_target_": "profuse.models.prediction_heads.classifier.FunctionPredictionHead",
                    "input_dim": 8,
                    "output_dim": 2,
                    "hidden_dims": [4],
                    "dropout": 0.0,
                },
            }
        }
    )
    torch.save(model.state_dict(), save_dir / "model.pt")
    OmegaConf.save(cfg, save_dir / "config.yaml")

    loaded = BaseModel.load_from_dir(str(save_dir))

    assert isinstance(loaded, EmbeddingMLP)
    assert loaded.protein_encoder.feature_key == "load_src"


def test_load_from_dir_extracts_model_weights_from_lightning_checkpoint(tmp_path):
    model = EmbeddingMLP(
        encoder_dim=8,
        source_name="load_src",
        head=FunctionHeadConfig(output_dim=2, hidden_dims=[4], dropout=0.0),
    )
    save_dir = tmp_path / "lightning_loadable_model"
    save_dir.mkdir()

    cfg = OmegaConf.create(
        {
            "model": {
                "_target_": "profuse.models.sequential.emb_mlp.EmbeddingMLP",
                "encoder_dim": 8,
                "source_name": "load_src",
                "head": {
                    "_target_": "profuse.models.prediction_heads.classifier.FunctionPredictionHead",
                    "input_dim": 8,
                    "output_dim": 2,
                    "hidden_dims": [4],
                    "dropout": 0.0,
                },
            }
        }
    )
    lightning_state = {
        **{f"model.{key}": value for key, value in model.state_dict().items()},
        "val_fmax.thresholds": torch.linspace(0.01, 0.99, 99),
        "val_smin.thresholds": torch.linspace(0.01, 0.99, 99),
    }
    torch.save({"state_dict": lightning_state}, save_dir / "model.pt")
    OmegaConf.save(cfg, save_dir / "config.yaml")

    loaded = BaseModel.load_from_dir(str(save_dir), strict=True)

    assert isinstance(loaded, EmbeddingMLP)
    assert loaded.protein_encoder.feature_key == "load_src"


def test_base_model_create_from_base_model_config():
    cfg = OmegaConf.create(
        {
            "_target_": "profuse.models.base_model.BaseModel",
            "protein_encoder": {
                "_target_": "tests.models.test_base_model._StubProteinEncoder",
                "dim": 8,
            },
            "pooling": None,
            "heads": {
                "_target_": "profuse.models.prediction_heads.classifier.FunctionPredictionHead",
                "input_dim": 8,
                "output_dim": 2,
                "hidden_dims": [],
            },
        }
    )

    model = BaseModel.create(config=cfg)
    batch = BatchProteinInput(
        protein_ids=["p1", "p2"],
        sequences=["AAA", "GGG"],
        labels=torch.zeros(2, 2),
    )

    out = model(batch)
    assert out.logits.shape == (2, 2)
