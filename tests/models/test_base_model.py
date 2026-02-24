"""Tests for BaseModel construction and forward pipeline."""

import pytest
import torch
from omegaconf import OmegaConf

from profuse.models.base_model import BaseModel
from profuse.models.pooling.base import MeanPooling, SumPooling
from profuse.models.prediction_heads.classifier import FunctionPredictionHead
from profuse.models.schema.inputs import BatchProteinInput
from profuse.models.schema.outputs import (
    BatchResidueEmbeddingOutput,
    BatchProteinEmbeddingOutput,
    BatchAnnotationOutput,
)


# ── Stub encoder ─────────────────────────────────────────────────────────────

class _StubResidueEncoder(torch.nn.Module):
    """Returns fixed-shape residue embeddings (B, L, D)."""
    def __init__(self, dim=64, seq_len=20):
        super().__init__()
        self.dim = dim
        self.seq_len = seq_len
        self.linear = torch.nn.Linear(dim, dim)  # something trainable

    def forward(self, protein_input):
        B = len(protein_input.protein_ids)
        emb = torch.randn(B, self.seq_len, self.dim)
        emb = self.linear(emb)
        return BatchResidueEmbeddingOutput(embeddings=emb, sources=["stub"])


class _StubProteinEncoder(torch.nn.Module):
    """Returns fixed-shape protein embeddings (B, D)."""
    def __init__(self, dim=64):
        super().__init__()
        self.dim = dim
        self.linear = torch.nn.Linear(dim, dim)

    def forward(self, protein_input):
        B = len(protein_input.protein_ids)
        emb = self.linear(torch.randn(B, self.dim))
        return BatchProteinEmbeddingOutput(embeddings=emb, sources=["stub"])


class _StubFusion(torch.nn.Module):
    """Identity fusion used to validate Hydra config instantiation."""
    def forward(self, protein_repr, go_repr=None):
        return protein_repr


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def batch_input():
    return BatchProteinInput(
        protein_ids=["p1", "p2", "p3"],
        sequences=["AAA", "GGG", "VVV"],
        labels=torch.zeros(3, 10),
    )


# ── Tests ────────────────────────────────────────────────────────────────────

class TestBaseModelWithResidueEncoder:

    def test_forward(self, batch_input):
        model = BaseModel(
            protein_encoder=_StubResidueEncoder(dim=64),
            pooling=MeanPooling(),
            heads=[FunctionPredictionHead(input_dim=64, output_dim=10, hidden_dims=[])],
        )
        out = model(batch_input)
        assert isinstance(out, BatchAnnotationOutput)
        assert out.logits.shape == (3, 10)

    def test_gradient_flow(self, batch_input):
        enc = _StubResidueEncoder(dim=32)
        model = BaseModel(
            protein_encoder=enc,
            pooling=SumPooling(),
            heads=[FunctionPredictionHead(input_dim=32, output_dim=5, hidden_dims=[])],
        )
        out = model(batch_input)
        out.logits.sum().backward()
        for p in enc.parameters():
            if p.requires_grad:
                assert p.grad is not None

    def test_multiple_heads(self, batch_input):
        model = BaseModel(
            protein_encoder=_StubResidueEncoder(dim=64),
            pooling=MeanPooling(),
            heads=[
                FunctionPredictionHead(input_dim=64, output_dim=5, hidden_dims=[]),
                FunctionPredictionHead(input_dim=64, output_dim=3, hidden_dims=[]),
            ],
        )
        out = model(batch_input)
        assert out.logits.shape == (3, 8)  # 5 + 3


class TestBaseModelWithProteinEncoder:

    def test_forward_no_pooling(self, batch_input):
        model = BaseModel(
            protein_encoder=_StubProteinEncoder(dim=64),
            pooling=None,
            heads=[FunctionPredictionHead(input_dim=64, output_dim=10, hidden_dims=[])],
        )
        out = model(batch_input)
        assert out.logits.shape == (3, 10)


class TestBaseModelMismatch:

    def test_residue_without_pooling_raises(self, batch_input):
        model = BaseModel(
            protein_encoder=_StubResidueEncoder(dim=64),
            pooling=None,
            heads=[FunctionPredictionHead(input_dim=64, output_dim=10, hidden_dims=[])],
        )
        with pytest.raises(ValueError):
            model(batch_input)


class TestBaseModelFromConfig:

    def test_from_config_with_named_fusion_dictconfig(self):
        cfg = OmegaConf.create({
            "_target_": "profuse.models.base_model.BaseModel",
            "protein_encoder": {
                "_target_": "tests.models.test_base_model._StubProteinEncoder",
                "dim": 32,
            },
            "pooling": None,
            "heads": {
                "_target_": "profuse.models.prediction_heads.classifier.FunctionPredictionHead",
                "input_dim": 32,
                "output_dim": 4,
                "hidden_dims": [],
            },
            "fusion": {
                "late": {
                    "_target_": "tests.models.test_base_model._StubFusion",
                }
            },
        })

        model = BaseModel.from_config(cfg)
        assert "late" in model.fusions
        assert isinstance(model.fusions["late"], _StubFusion)
