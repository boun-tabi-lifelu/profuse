"""Tests for BaseLightningModule."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf, DictConfig
from pytorch_lightning.callbacks.model_checkpoint import ModelCheckpoint

from profuse.models.lightning_module import BaseLightningModule
from profuse.models.schema.inputs import BatchProteinInput


# ── Minimal config ───────────────────────────────────────────────────────────

def _minimal_cfg() -> DictConfig:
    """Build a minimal Hydra-style config for BaseLightningModule."""
    return OmegaConf.create({
        "model": {
            "_target_": "profuse.models.base_model.BaseModel",
            "protein_encoder": {
                "_target_": "tests.models.test_lightning_module._StubEncoder",
            },
            "pooling": {
                "_target_": "profuse.models.pooling.base.MeanPooling",
            },
            "heads": [
                {
                    "_target_": "profuse.models.prediction_heads.classifier.FunctionPredictionHead",
                    "input_dim": 32,
                    "output_dim": 5,
                    "hidden_dims": [],
                }
            ],
        },
        "objective": {
            "_target_": "profuse.models.losses.classification.BinaryCrossEntropyLoss",
            "num_classes": 5,
        },
        "optimizer": {
            "optimizer": {
                "_target_": "torch.optim.Adam",
                "_partial_": True,
                "lr": 0.001,
            }
        },
    })


def _cfg_with_num_classes_interpolation() -> DictConfig:
    """Build config that includes Hydra interpolation for num_classes."""
    return OmegaConf.create({
        "dataset": {
            "num_classes": 5,
        },
        "model": {
            "_target_": "profuse.models.base_model.BaseModel",
            "protein_encoder": {
                "_target_": "tests.models.test_lightning_module._StubEncoder",
            },
            "pooling": {
                "_target_": "profuse.models.pooling.base.MeanPooling",
            },
            "heads": [
                {
                    "_target_": "profuse.models.prediction_heads.classifier.FunctionPredictionHead",
                    "input_dim": 32,
                    "output_dim": "${dataset.num_classes}",
                    "hidden_dims": [],
                }
            ],
        },
        "objective": {
            "_target_": "profuse.models.losses.classification.BinaryCrossEntropyLoss",
            "num_classes": "${dataset.num_classes}",
        },
        "optimizer": {
            "optimizer": {
                "_target_": "torch.optim.Adam",
                "_partial_": True,
                "lr": 0.001,
            }
        },
    })


# Stub encoder importable from this module's path
class _StubEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(32, 32)

    def forward(self, protein_input):
        from profuse.models.schema.outputs import BatchResidueEmbeddingOutput
        B = len(protein_input.protein_ids)
        emb = self.linear(torch.randn(B, 10, 32))
        return BatchResidueEmbeddingOutput(embeddings=emb, sources=["stub"])


# ── Tests ────────────────────────────────────────────────────────────────────

class TestBaseLightningModule:

    @pytest.fixture
    def module(self):
        return BaseLightningModule(_minimal_cfg())

    @pytest.fixture
    def batch(self):
        return BatchProteinInput(
            protein_ids=["p1", "p2"],
            sequences=["AAA", "GGG"],
            labels=torch.zeros(2, 5),
        )

    def test_construction(self, module):
        assert module.model is not None
        assert module.objective is not None

    def test_hyperparameters_are_saved_as_resolved_plain_data(self):
        module = BaseLightningModule(_cfg_with_num_classes_interpolation())

        assert module.hparams["dataset"]["num_classes"] == 5
        assert module.hparams["model"]["heads"][0]["output_dim"] == 5
        assert module.hparams["objective"]["num_classes"] == 5

    def test_forward(self, module, batch):
        out = module(batch)
        assert out.logits.shape == (2, 5)

    def test_training_step(self, module, batch):
        loss = module.training_step(batch, batch_idx=0)
        assert loss.dim() == 0  # scalar
        assert loss.requires_grad

    def test_validation_step(self, module, batch):
        loss = module.validation_step(batch, batch_idx=0)
        assert loss.dim() == 0

    def test_validation_epoch_logs_epoch_metrics_and_losses(self, module, batch):
        logged = {}

        def fake_log(name, value, *args, **kwargs):
            logged[name] = value

        module.log = fake_log
        loss = module.validation_step(batch, batch_idx=0)

        assert loss.dim() == 0
        assert len(module.val_fmax.preds) == 1
        assert len(module.val_smin.preds) == 1

        module.on_validation_epoch_end()

        assert {
            "val_fmax",
            "val_fmax_loss",
            "val_smin",
            "val_smin_loss",
            "val_aupr_macro",
            "val_aupr_macro_loss",
        } <= logged.keys()
        assert torch.isclose(logged["val_fmax_loss"], 1.0 - logged["val_fmax"])
        assert torch.isclose(logged["val_smin_loss"], logged["val_smin"])
        assert torch.isclose(logged["val_aupr_macro_loss"], 1.0 - logged["val_aupr_macro"])
        assert len(module.val_fmax.preds) == 0
        assert len(module.val_smin.preds) == 0

    def test_configure_optimizers(self, module):
        optim = module.configure_optimizers()
        assert isinstance(optim, torch.optim.Optimizer)

    def test_on_save_checkpoint_writes_resolved_config(self, tmp_path):
        module = BaseLightningModule(_cfg_with_num_classes_interpolation())
        checkpoint_cb = ModelCheckpoint(dirpath=str(tmp_path), filename="best_model")
        module._trainer = SimpleNamespace(
            callbacks=[checkpoint_cb],
            default_root_dir=str(tmp_path),
        )

        module.on_save_checkpoint({})

        config_path = tmp_path / "config.yaml"
        saved_cfg = OmegaConf.load(config_path)
        saved_text = Path(config_path).read_text()

        assert saved_cfg.dataset.num_classes == 5
        assert saved_cfg.model.heads[0].output_dim == 5
        assert saved_cfg.objective.num_classes == 5
        assert "${dataset.num_classes}" not in saved_text
