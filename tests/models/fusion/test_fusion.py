"""Tests for fusion modules: WithinModality, AdaAF, Latent, MLP."""

import pytest
import torch
import torch.nn as nn

from profuse.models.fusion.within_modality import WithinModalityFusion
from profuse.models.fusion.adaaf import AdaAFBlock, AdaAFFusion
from profuse.models.fusion.latent_fusion import LatentFusion, LatentFusionConfig
from profuse.models.fusion.mlp_fusion import MLPFusion, MLPFusionConfig
from profuse.models.schema.outputs import EmbeddingOutput


# ── helpers ──────────────────────────────────────────────────────────────────

def _make_multi_source(shape=(8, 128), keys=("src_a", "src_b")):
    """Create an EmbeddingOutput with multiple (same-shape) sources."""
    B, D = shape
    return EmbeddingOutput(
        embeddings=[torch.randn(B, D) for _ in keys],
        sources=list(keys),
    )


# ── WithinModalityFusion ─────────────────────────────────────────────────────

class TestWithinModalityFusion:

    @pytest.mark.parametrize("method", ["sum", "mean", "max"])
    def test_reduce_methods(self, method):
        f = WithinModalityFusion(input_keys=["a", "b"], method=method)
        emb = _make_multi_source(keys=("a", "b"))
        out = f(emb)
        assert out.embeddings.shape == (8, 128)

    def test_concat(self):
        f = WithinModalityFusion(input_keys=["a", "b"], method="concat")
        emb = _make_multi_source(keys=("a", "b"))
        out = f(emb)
        assert out.embeddings.shape == (8, 256)

    def test_with_projection(self):
        f = WithinModalityFusion(input_keys=["a", "b"], method="sum", projection_dim=64)
        emb = _make_multi_source(keys=("a", "b"))
        out = f(emb)
        assert out.embeddings.shape == (8, 64)

    def test_missing_keys_raises(self):
        f = WithinModalityFusion(input_keys=["x", "y"], method="sum")
        emb = _make_multi_source(keys=("a", "b"))
        with pytest.raises(ValueError, match="No valid"):
            f(emb)

    def test_no_sources_raises(self):
        f = WithinModalityFusion(input_keys=["a"], method="sum")
        emb = EmbeddingOutput(embeddings=torch.randn(4, 64), sources=None)
        with pytest.raises(ValueError, match="sources"):
            f(emb)

    def test_shape_mismatch_raises(self):
        f = WithinModalityFusion(input_keys=["a", "b"], method="sum")
        emb = EmbeddingOutput(
            embeddings=[torch.randn(4, 64), torch.randn(4, 128)],
            sources=["a", "b"],
        )
        with pytest.raises(ValueError, match="shapes do not match"):
            f(emb)


# ── AdaAFBlock ───────────────────────────────────────────────────────────────

class TestAdaAFBlock:

    def test_output_shape(self):
        block = AdaAFBlock(dim_in=128, dim_out=128)
        x = torch.randn(4, 128)
        out = block(x)
        assert out.shape == (4, 128)

    def test_gradient_flow(self):
        block = AdaAFBlock(dim_in=64, dim_out=64)
        x = torch.randn(2, 64, requires_grad=True)
        out = block(x)
        out.sum().backward()
        assert x.grad is not None


# ── AdaAFFusion ──────────────────────────────────────────────────────────────

class TestAdaAFFusion:

    def test_forward(self):
        f = AdaAFFusion(input_keys=["a", "b"])
        emb = _make_multi_source(keys=("a", "b"))
        out = f(emb)
        assert out.embeddings.shape == (8, 128)

    def test_with_projection(self):
        f = AdaAFFusion(input_keys=["a", "b"], projection_dim=64)
        emb = _make_multi_source(keys=("a", "b"))
        out = f(emb)
        assert out.embeddings.shape == (8, 64)


# ── LatentFusion ─────────────────────────────────────────────────────────────

class TestLatentFusion:

    def test_forward_2d_labels(self):
        """Protein (B, D_p) × label (C, D_l) → scores (B, C)."""
        fus = LatentFusion(latent_dim=64, hidden_dims=[128], protein_dim=256, label_dim=128)
        prot = EmbeddingOutput(embeddings=torch.randn(4, 256), sources=["prot"])
        lbl = EmbeddingOutput(embeddings=torch.randn(10, 128), sources=["lbl"])
        out = fus(prot, lbl)
        assert out.embeddings.shape == (4, 10)

    def test_forward_3d_labels(self):
        """Per-sample labels (B, N, D_l) → scores (B, N)."""
        fus = LatentFusion(latent_dim=64, hidden_dims=[128], protein_dim=256, label_dim=128)
        prot = EmbeddingOutput(embeddings=torch.randn(4, 256), sources=["prot"])
        lbl = EmbeddingOutput(embeddings=torch.randn(4, 10, 128), sources=["lbl"])
        out = fus(prot, lbl)
        assert out.embeddings.shape == (4, 10)

    def test_lazy_build(self):
        fus = LatentFusion(latent_dim=32)
        assert not fus._built
        prot = EmbeddingOutput(embeddings=torch.randn(2, 64), sources=["p"])
        lbl = EmbeddingOutput(embeddings=torch.randn(5, 32), sources=["l"])
        fus(prot, lbl)
        assert fus._built

    def test_missing_labels_raises(self):
        fus = LatentFusion(latent_dim=32)
        prot = EmbeddingOutput(embeddings=torch.randn(2, 64), sources=["p"])
        with pytest.raises(ValueError, match="label_embeddings"):
            fus(prot)

    def test_config(self):
        cfg = LatentFusionConfig(latent_dim=256, hidden_dims=[512], dropout=0.1)
        kw = cfg.to_kwargs()
        assert kw["latent_dim"] == 256
        assert kw["hidden_dims"] == [512]

    def test_cosine_scoring_bounds_outputs(self):
        fus = LatentFusion(
            latent_dim=16,
            hidden_dims=[32],
            protein_dim=24,
            label_dim=12,
            scoring="cosine",
        )
        prot = EmbeddingOutput(embeddings=torch.randn(3, 24), sources=["prot"])
        lbl = EmbeddingOutput(embeddings=torch.randn(7, 12), sources=["lbl"])
        out = fus(prot, lbl)
        assert out.embeddings.shape == (3, 7)
        assert torch.all(out.embeddings <= 1.0 + 1e-6)
        assert torch.all(out.embeddings >= -1.0 - 1e-6)

    def test_learned_term_bias_is_registered_upfront(self):
        fus = LatentFusion(
            latent_dim=16,
            hidden_dims=[32],
            protein_dim=24,
            label_dim=12,
            scoring="cosine",
            learn_term_bias=True,
            term_bias_num_terms=7,
            term_bias_init=-0.25,
        )
        assert "term_bias" in dict(fus.named_parameters())
        assert fus.term_bias.shape == (7,)
        assert torch.allclose(fus.term_bias, torch.full((7,), -0.25))

    def test_norm_regularization_is_recorded(self):
        fus = LatentFusion(
            latent_dim=16,
            hidden_dims=[32],
            protein_dim=24,
            label_dim=12,
            scoring="cosine",
            norm_reg_weight=0.1,
            norm_reg_target=1.0,
        )
        prot = EmbeddingOutput(embeddings=torch.randn(3, 24), sources=["prot"])
        lbl = EmbeddingOutput(embeddings=torch.randn(7, 12), sources=["lbl"])
        fus(prot, lbl)
        assert fus.last_norm_regularization is not None
        assert fus.last_norm_regularization.dim() == 0
        assert fus.last_norm_regularization >= 0


# ── MLPFusion ────────────────────────────────────────────────────────────────

class TestMLPFusion:

    def test_single_branch(self):
        fus = MLPFusion(branch_hidden=[64], add_residual=False)
        emb = EmbeddingOutput(embeddings=torch.randn(4, 128), sources=["x"])
        out = fus(emb)
        assert out.embeddings.shape[0] == 4

    def test_multi_branch(self):
        fus = MLPFusion(branch_hidden=[64], shared_weights=False, add_residual=False)
        emb = EmbeddingOutput(
            embeddings=[torch.randn(4, 128), torch.randn(4, 64)],
            sources=["a", "b"],
        )
        out = fus(emb)
        # 2 branches × 64 = 128
        assert out.embeddings.shape == (4, 128)

    def test_with_residual(self):
        fus = MLPFusion(branch_hidden=[64], shared_weights=True, add_residual=True)
        emb = EmbeddingOutput(
            embeddings=[torch.randn(4, 128), torch.randn(4, 128)],
            sources=["a", "b"],
        )
        out = fus(emb)
        assert out.embeddings.shape[0] == 4

    def test_config_to_kwargs(self):
        cfg = MLPFusionConfig(branch_hidden=[256], branch_dropout=0.5)
        kw = cfg.to_kwargs()
        assert kw["branch_hidden"] == [256]
        assert kw["branch_dropout"] == 0.5
