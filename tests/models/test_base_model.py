"""Tests for BaseModel construction and forward pipeline."""

import pytest
import torch
from omegaconf import OmegaConf

from profuse.models.base_model import BaseModel
from profuse.models.fusion.latent_fusion import LatentFusion
from profuse.models.pooling.base import MeanPooling, SumPooling
from profuse.models.prediction_heads.classifier import FunctionPredictionHead
from profuse.models.schema.inputs import BatchProteinInput
from profuse.models.schema.outputs import (
    BatchResidueEmbeddingOutput,
    BatchProteinEmbeddingOutput,
    BatchGOEmbeddingOutput,
    BatchAnnotationOutput,
)


# ── Stub encoder ─────────────────────────────────────────────────────────────

class _StubResidueEncoder(torch.nn.Module):
    """Returns fixed-shape residue embeddings (B, L, D)."""
    def __init__(self, dim=64, seq_len=20):
        super().__init__()
        self.dim = dim
        self.output_dim = dim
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
        self.output_dim = dim
        self.linear = torch.nn.Linear(dim, dim)

    def forward(self, protein_input):
        B = len(protein_input.protein_ids)
        emb = self.linear(torch.randn(B, self.dim))
        return BatchProteinEmbeddingOutput(embeddings=emb, sources=["stub"])


class _StubFusion(torch.nn.Module):
    """Identity fusion used to validate Hydra config instantiation."""
    def forward(self, protein_repr, go_repr=None):
        return protein_repr


class _StubGOFeaturiser(torch.nn.Module):
    """Minimal GO featuriser that maps GO IDs to index tensor."""
    def __init__(self, term2id):
        super().__init__()
        self.term2id = term2id

    def forward(self, go_input):
        unique_terms = list(dict.fromkeys(t for terms in go_input.go_terms for t in terms))
        indices = [self.term2id[t] for t in unique_terms]
        go_input.features = {"indices": torch.tensor(indices, dtype=torch.long)}
        return go_input


class _StubGOEncoder(torch.nn.Module):
    """Minimal GO encoder that embeds integer indices."""
    def __init__(self, num_embeddings=16, embedding_dim=8):
        super().__init__()
        self.emb = torch.nn.Embedding(num_embeddings=num_embeddings, embedding_dim=embedding_dim)

    def forward(self, go_input):
        idx = go_input.features["indices"]
        return BatchGOEmbeddingOutput(embeddings=self.emb(idx), sources=["stub_go"])


class _StubTextGOEncoder(torch.nn.Module):
    """GO encoder that works directly from go_terms (no featuriser needed)."""
    def __init__(self, embedding_dim=8):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, go_input):
        unique_terms = list(dict.fromkeys(t for terms in go_input.go_terms for t in terms))
        C = len(unique_terms)
        return BatchGOEmbeddingOutput(
            embeddings=torch.randn(C, self.embedding_dim),
            sources=["stub_text_go"],
        )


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

    def test_crossmodal_without_go_input_and_vocab_raises(self, batch_input):
        model = BaseModel(
            protein_encoder=_StubProteinEncoder(dim=16),
            pooling=None,
            heads=[FunctionPredictionHead(input_dim=5, output_dim=5, hidden_dims=[])],
            go_encoder=_StubGOEncoder(num_embeddings=5, embedding_dim=8),
            fusion={"crossmodal": LatentFusion(protein_dim=16, label_dim=8, latent_dim=4, hidden_dims=[8])},
            go_featuriser=None,
        )
        with pytest.raises(ValueError, match="requires GO terms"):
            model(batch_input)


class TestBaseModelCrossmodalAutoGO:

    def test_crossmodal_auto_builds_go_input_from_featuriser_vocab(self, batch_input):
        num_terms = 5
        term2id = {f"GO:{i:07d}": i for i in range(num_terms)}

        model = BaseModel(
            protein_encoder=_StubProteinEncoder(dim=16),
            pooling=None,
            heads=[FunctionPredictionHead(input_dim=num_terms, output_dim=num_terms, hidden_dims=[])],
            go_encoder=_StubGOEncoder(num_embeddings=num_terms, embedding_dim=8),
            go_featuriser=_StubGOFeaturiser(term2id=term2id),
            fusion={"crossmodal": LatentFusion(protein_dim=16, label_dim=8, latent_dim=4, hidden_dims=[8])},
        )

        out = model(batch_input)
        assert out.logits.shape == (3, num_terms)

    def test_crossmodal_auto_builds_go_input_from_bound_label_vocab(self, batch_input):
        num_terms = 4
        term2id = {f"GO:{i:07d}": i for i in range(num_terms)}

        model = BaseModel(
            protein_encoder=_StubProteinEncoder(dim=16),
            pooling=None,
            heads=[FunctionPredictionHead(input_dim=num_terms, output_dim=num_terms, hidden_dims=[])],
            go_encoder=_StubTextGOEncoder(embedding_dim=8),
            go_featuriser=None,
            fusion={"crossmodal": LatentFusion(protein_dim=16, label_dim=8, latent_dim=4, hidden_dims=[8])},
        )
        # Simulate runtime binding performed in train.py
        mgr = type("DummyMgr", (), {"go_terms_to_ids": term2id})()
        model.bind_dataset(mgr)

        out = model(batch_input)
        assert out.logits.shape == (3, num_terms)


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

    def test_from_config_auto_resolves_function_head_input_dim_from_encoder(self):
        cfg = OmegaConf.create({
            "_target_": "profuse.models.base_model.BaseModel",
            "protein_encoder": {
                "_target_": "tests.models.test_base_model._StubProteinEncoder",
                "dim": 32,
            },
            "pooling": None,
            "heads": {
                "_target_": "profuse.models.prediction_heads.classifier.FunctionPredictionHead",
                "input_dim": None,
                "output_dim": 4,
                "hidden_dims": [8],
                "dropout": 0.1,
                "activation": "relu",
            },
            "fusion": None,
        })

        model = BaseModel.from_config(cfg)
        head = model.heads[0]
        assert head.get_config()["input_dim"] == 32
        assert head.get_config()["output_dim"] == 4

    def test_from_config_auto_resolves_function_head_input_dim_for_crossmodal_refine(self):
        num_terms = 5
        cfg = OmegaConf.create({
            "_target_": "profuse.models.base_model.BaseModel",
            "protein_encoder": {
                "_target_": "tests.models.test_base_model._StubProteinEncoder",
                "dim": 16,
            },
            "pooling": None,
            "heads": {
                "_target_": "profuse.models.prediction_heads.classifier.FunctionPredictionHead",
                "input_dim": None,
                "output_dim": num_terms,
                "hidden_dims": [8],
                "dropout": 0.1,
                "activation": "relu",
            },
            "go_encoder": {
                "_target_": "tests.models.test_base_model._StubGOEncoder",
                "num_embeddings": num_terms,
                "embedding_dim": 8,
            },
            "fusion": {
                "crossmodal": {
                    "_target_": "profuse.models.fusion.latent_fusion.LatentFusion",
                    "protein_dim": 16,
                    "label_dim": 8,
                    "latent_dim": 4,
                    "hidden_dims": [8],
                }
            },
        })

        model = BaseModel.from_config(cfg)
        head = model.heads[0]
        assert head.get_config()["input_dim"] == num_terms
        assert head.get_config()["output_dim"] == num_terms
