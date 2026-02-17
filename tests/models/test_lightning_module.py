"""Tests for BaseLightningModule."""

import pytest
import torch
from omegaconf import OmegaConf, DictConfig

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

    def test_configure_optimizers(self, module):
        optim = module.configure_optimizers()
        assert isinstance(optim, torch.optim.Optimizer)
