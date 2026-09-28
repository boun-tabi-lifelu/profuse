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

    def test_dot_product_scoring_outputs_one_score_per_label(self):
        fus = LatentFusion(
            latent_dim=16,
            hidden_dims=[32],
            protein_dim=24,
            label_dim=12,
        )
        prot = EmbeddingOutput(embeddings=torch.randn(3, 24), sources=["prot"])
        lbl = EmbeddingOutput(embeddings=torch.randn(7, 12), sources=["lbl"])
        out = fus(prot, lbl)
        assert out.embeddings.shape == (3, 7)

    def test_defaults_add_no_scale_or_bias_parameters(self):
        fus = LatentFusion(latent_dim=16, hidden_dims=[32], protein_dim=24, label_dim=12)
        assert fus.logit_scale is None and fus.term_bias is None
        assert not any("logit_scale" in k or "term_bias" in k for k in fus.state_dict())

    def test_cosine_scale_and_term_bias_match_manual_scores(self):
        fus = LatentFusion(
            latent_dim=16, hidden_dims=[32], protein_dim=24, label_dim=12, pre_norm="ln",
            scoring="cosine", use_logit_scale=True, logit_scale_init=2.0,
            learn_term_bias=True, term_bias_num_terms=7,
        ).eval()
        with torch.no_grad():
            fus.term_bias.copy_(torch.arange(7, dtype=torch.float32))
        x, y = torch.randn(3, 24), torch.randn(7, 12)
        out = fus(EmbeddingOutput(embeddings=x, sources=["p"]), EmbeddingOutput(embeddings=y, sources=["l"]))

        p = nn.functional.normalize(fus.protein_branch(fus.protein_norm(x)), dim=-1)
        g = nn.functional.normalize(fus.label_branch(fus.label_norm(y)), dim=-1)
        expected = torch.exp(torch.tensor(2.0)) * p @ g.T + torch.arange(7, dtype=torch.float32)
        assert torch.allclose(out.embeddings, expected, atol=1e-5)

    def test_cosine_scoring_with_per_sample_labels(self):
        fus = LatentFusion(latent_dim=16, hidden_dims=[32], protein_dim=24, label_dim=12, scoring="cosine")
        out = fus(
            EmbeddingOutput(embeddings=torch.randn(4, 24), sources=["p"]),
            EmbeddingOutput(embeddings=torch.randn(4, 5, 12), sources=["l"]),
        )
        assert out.embeddings.shape == (4, 5)
        assert out.embeddings.abs().max() <= 1.0 + 1e-5

    def test_logit_scale_is_clamped_at_100(self):
        fus = LatentFusion(
            latent_dim=16, hidden_dims=[32], protein_dim=24, label_dim=12,
            scoring="cosine", use_logit_scale=True, logit_scale_init=10.0,
        )
        out = fus(
            EmbeddingOutput(embeddings=torch.randn(3, 24), sources=["p"]),
            EmbeddingOutput(embeddings=torch.randn(7, 12), sources=["l"]),
        )
        assert out.embeddings.abs().max() <= 100.0 + 1e-4

    def test_scale_and_bias_are_registered_before_lazy_build(self):
        fus = LatentFusion(latent_dim=8, use_logit_scale=True, learn_term_bias=True, term_bias_num_terms=5)
        assert not fus._built
        names = {name for name, _ in fus.named_parameters()}
        assert {"logit_scale", "term_bias"} <= names

    def test_term_bias_size_must_match_number_of_terms(self):
        fus = LatentFusion(
            latent_dim=8, hidden_dims=[16], protein_dim=12, label_dim=6,
            learn_term_bias=True, term_bias_num_terms=5,
        )
        with pytest.raises(ValueError, match="term bias"):
            fus(
                EmbeddingOutput(embeddings=torch.randn(2, 12), sources=["p"]),
                EmbeddingOutput(embeddings=torch.randn(4, 6), sources=["l"]),
            )

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"scoring": "euclidean"}, "scoring"),
            ({"learn_term_bias": True}, "term_bias_num_terms"),
            ({"norm_reg_weight": 0.1}, "norm_reg_weight"),
        ],
    )
    def test_invalid_options_raise(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            LatentFusion(latent_dim=8, **kwargs)

    def test_config_forwards_scoring_options(self):
        kw = LatentFusionConfig(scoring="cosine", use_logit_scale=True, learn_term_bias=True,
                                term_bias_num_terms=3).to_kwargs()
        assert kw["scoring"] == "cosine" and kw["use_logit_scale"] and kw["term_bias_num_terms"] == 3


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
