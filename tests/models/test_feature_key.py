"""Tests for feature_key robustness across encoder, featurizer, and ensemble."""

import logging
import pytest
import torch
from unittest.mock import MagicMock, patch

from profuse.models.encoders.base import PrecomputedProteinEncoder
from profuse.models.schema.inputs import BatchProteinInput
from profuse.models.schema.outputs import BatchProteinEmbeddingOutput


# ============================================================
# PrecomputedProteinEncoder
# ============================================================


class TestPrecomputedProteinEncoderFeatureKey:
    """Test that PrecomputedProteinEncoder requires and validates feature_key."""

    def test_requires_feature_key(self):
        """feature_key is required — omitting it raises TypeError."""
        with pytest.raises(TypeError, match="feature_key"):
            PrecomputedProteinEncoder()

    def test_empty_feature_key_raises(self):
        """Empty string feature_key raises ValueError."""
        with pytest.raises(ValueError, match="explicit, non-empty"):
            PrecomputedProteinEncoder(feature_key="")

    def test_explicit_feature_key(self):
        """Explicit feature_key is stored correctly."""
        enc = PrecomputedProteinEncoder(feature_key="esm1b_hf")
        assert enc.feature_key == "esm1b_hf"
        assert enc.source_name == "esm1b_hf"

    def test_source_name_override(self):
        """source_name can differ from feature_key."""
        enc = PrecomputedProteinEncoder(feature_key="hf", source_name="my_esm")
        assert enc.feature_key == "hf"
        assert enc.source_name == "my_esm"

    def test_get_config_returns_dict(self):
        """get_config must include feature_key and source_name."""
        enc = PrecomputedProteinEncoder(feature_key="hf", source_name="esm1b")
        cfg = enc.get_config()
        assert cfg == {
            "feature_key": "hf",
            "source_name": "esm1b",
            "level": "protein",
            "output_dim": None,
        }

    def test_forward_correct_key(self):
        """forward() succeeds when features contain the expected key."""
        enc = PrecomputedProteinEncoder(feature_key="hf")
        inp = BatchProteinInput(
            protein_ids=["P1", "P2"],
            features={"hf": torch.randn(2, 64)},
        )
        out = enc(inp)
        assert isinstance(out, BatchProteinEmbeddingOutput)
        assert out.embeddings.shape == (2, 64)
        assert out.sources == ["hf"]

    def test_forward_wrong_key_gives_actionable_error(self):
        """forward() error message includes available keys and advice."""
        enc = PrecomputedProteinEncoder(feature_key="hf")
        inp = BatchProteinInput(
            protein_ids=["P1"],
            features={"esm2_8m": torch.randn(1, 128)},
        )
        with pytest.raises(ValueError, match="esm2_8m") as exc_info:
            enc(inp)
        msg = str(exc_info.value)
        assert "feature_key='hf'" in msg
        assert "PrecomputedEmbeddingConfig.feature_key" in msg

    def test_forward_no_features_dict(self):
        """forward() raises when features is None or not a dict."""
        enc = PrecomputedProteinEncoder(feature_key="hf")
        inp = BatchProteinInput(protein_ids=["P1"], features=None)
        with pytest.raises(ValueError, match="keys=None"):
            enc(inp)

    def test_forward_non_2d_tensor_raises(self):
        """forward() validates tensor is 2-D."""
        enc = PrecomputedProteinEncoder(feature_key="hf")
        inp = BatchProteinInput(
            protein_ids=["P1"],
            features={"hf": torch.randn(1, 10, 3)},  # 3-D
        )
        with pytest.raises(ValueError, match=r"Expected \(B, d\) tensor"):
            enc(inp)


# ============================================================
# PrecomputedEmbeddingConfig
# ============================================================


class TestPrecomputedEmbeddingConfigFeatureKey:
    """Test that PrecomputedEmbeddingConfig validates feature_key."""

    def test_empty_feature_key_raises_on_build(self):
        """build_store() with empty feature_key raises ValueError."""
        from profuse.features.precomputed_config import PrecomputedEmbeddingConfig

        cfg = PrecomputedEmbeddingConfig()  # defaults to ""
        assert cfg.feature_key == ""
        with pytest.raises(ValueError, match="feature_key must be set explicitly"):
            cfg.build_store()

    def test_explicit_feature_key_passes_validation(self):
        """build_store() with explicit feature_key reaches backend logic."""
        from profuse.features.precomputed_config import PrecomputedEmbeddingConfig

        cfg = PrecomputedEmbeddingConfig(feature_key="esm1b_hf")
        # build_store will fail for other reasons (no manifest, etc)
        # but it should NOT fail on the feature_key check
        with pytest.raises(Exception) as exc_info:
            cfg.build_store()
        assert "feature_key must be set explicitly" not in str(exc_info.value)


# ============================================================
# BaseModel.get_config with encoder config
# ============================================================


class TestBaseModelGetConfig:
    """Test that BaseModel.get_config() includes encoder feature_key info."""

    def test_get_config_includes_protein_encoder_config(self):
        """get_config() should contain protein_encoder_config when encoder has get_config."""
        from profuse.models.base_model import BaseModel

        # Build a minimal model with PrecomputedProteinEncoder
        enc = PrecomputedProteinEncoder(feature_key="test_key")

        # Mock a minimal BaseModel — just test that get_config reads enc.get_config()
        model = MagicMock(spec=BaseModel)
        model.protein_encoder = enc
        model.get_config = BaseModel.get_config.__get__(model, BaseModel)

        # Fake out the other attrs get_config accesses
        model.pooling = MagicMock()
        model.heads = []
        model.go_encoder = None
        model.fusions = {}
        model.featuriser = None
        model.go_featuriser = None
        model.task_transform = None

        cfg = model.get_config()
        assert "protein_encoder_config" in cfg
        assert cfg["protein_encoder_config"]["feature_key"] == "test_key"


# ============================================================
# NeuralEnsembleMember.expected_feature_key
# ============================================================


class TestNeuralEnsembleMemberFeatureKey:
    """Test that NeuralEnsembleMember exposes expected_feature_key."""

    def test_expected_feature_key_from_encoder(self):
        """Property returns feature_key from model.protein_encoder."""
        from profuse.models.ensemble.base import NeuralEnsembleMember

        model = MagicMock()
        model.protein_encoder = PrecomputedProteinEncoder(feature_key="my_key")
        model.id2label = {"GO:0000001": 0}

        member = NeuralEnsembleMember(
            name="test", model=model, id2label=model.id2label,
        )
        assert member.expected_feature_key == "my_key"

    def test_expected_feature_key_none_when_no_encoder(self):
        """Property returns None when model has no protein_encoder."""
        from profuse.models.ensemble.base import NeuralEnsembleMember

        model = MagicMock(spec=[])  # empty spec → no attributes
        # Manually set id2label so __init__ works
        model.id2label = {"GO:0000001": 0}

        member = NeuralEnsembleMember(
            name="test", model=model, id2label=model.id2label,
        )
        assert member.expected_feature_key is None
