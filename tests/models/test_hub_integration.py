"""
Comprehensive tests for HF Hub integration, Hydra instantiation,
and Python-class usage of all profuse models.

Tests cover:
  1. MODEL_REGISTRY population
  2. Config round-trips (to_config_dict → from_config_dict)
  3. Local save/load round-trips (_save_pretrained → from_pretrained)
  4. Preset builders (Hydra-style)
  5. Direct Python instantiation (DI-style)
"""

import json
import os
import tempfile

import pytest
import torch
from torch_geometric.data import Batch, Data

# ── Registry & hub ──────────────────────────────────────────────
from profuse.models.hub import MODEL_REGISTRY, ProfuseHubMixin, HubBaseModel

# ── Sequential models ───────────────────────────────────────────
from profuse.models.sequential.protein_cnn import (
    ProteinCNN,
    ProteinCNNConfig,
    ProteinCNNPresetConfig,
    build_protein_cnn,
)
from profuse.models.sequential.emb_mlp import (
    EmbeddingMLP,
    EmbeddingMLPConfig,
    EmbeddingMLPPresetConfig,
    build_embedding_mlp,
)
from profuse.models.sequential.protein_layer_fusion import (
    ProteinLayerFusion,
    ProteinLayerFusionConfig,
    ProteinLayerFusionPresetConfig,
    build_protein_layer_fusion,
)
# Force registration of ESMMLP (its module must be imported for @register_model to run)
from profuse.models.sequential.esm_mlp import ESMMLP, ESMMLPConfig, ESMMLPPresetConfig  # noqa: F401

# ── Structural models ──────────────────────────────────────────
from profuse.models.structural.protein_structure_gnn import (
    ProteinStructureGNN,
    ProteinStructureGNNConfig,
    ProteinStructureGNNPresetConfig,
    build_protein_structure_gnn,
)

# ── Ensemble ────────────────────────────────────────────────────
from profuse.models.ensemble import (
    EnsembleModel,
    EnsembleMember,
    LabelSpacePolicy,
    GlobalFixedLabelSpace,
    EnsembleCombiner,
    WeightedSumCombiner,
)

# ── Component configs ──────────────────────────────────────────
from profuse.models.prediction_heads.classifier import FunctionHeadConfig
from profuse.models.encoders.sequence.cnn import ProteinCNNEncoderConfig
from profuse.models.encoders.structure.gnn import GNNEncoderConfig
from profuse.models.pooling.base import ReducePoolingConfig

# ── Schema ──────────────────────────────────────────────────────
from profuse.models.schema.inputs import BatchProteinInput


# ============================================================
# Helpers
# ============================================================

def _count_params(model: torch.nn.Module) -> int:
    """Count parameters, skipping uninitialized lazy params."""
    total = 0
    for p in model.parameters():
        if not isinstance(p, torch.nn.parameter.UninitializedParameter):
            total += p.numel()
    return total


def _assert_config_roundtrip(model, cls):
    """Verify to_config_dict → from_config_dict produces equivalent model."""
    cfg = model.to_config_dict()

    # config must be JSON-serializable
    json_str = json.dumps(cfg)
    cfg_reloaded = json.loads(json_str)

    model2 = cls.from_config_dict(cfg_reloaded)

    assert type(model2) == type(model), (
        f"Type mismatch: {type(model2)} vs {type(model)}"
    )
    assert _count_params(model2) == _count_params(model), (
        f"Param count mismatch: {_count_params(model2)} vs {_count_params(model)}"
    )
    return model2


# ============================================================
# 1. MODEL_REGISTRY
# ============================================================

class TestModelRegistry:
    """Verify all expected model keys are registered."""

    EXPECTED_KEYS = {
        "protein_cnn",
        "protein_sequence_transformer_mlp",
        "protein_embedding_mlp",
        "protein_layer_fusion",
        "protein_go_fusion",
        "protein_structure_gnn",
    }

    def test_expected_keys_present(self):
        for key in self.EXPECTED_KEYS:
            assert key in MODEL_REGISTRY, (
                f"Model key '{key}' not found in MODEL_REGISTRY. "
                f"Available keys: {list(MODEL_REGISTRY.keys())}"
            )

    def test_registry_classes_are_nn_modules(self):
        for key, cls in MODEL_REGISTRY.items():
            assert issubclass(cls, torch.nn.Module), (
                f"Registry entry '{key}' -> {cls} is not an nn.Module subclass"
            )

    def test_model_key_attribute(self):
        """Each registered class should have a model_key attribute matching its key."""
        for key, cls in MODEL_REGISTRY.items():
            assert hasattr(cls, "model_key"), (
                f"Registered class {cls.__name__} missing model_key attribute"
            )
            assert cls.model_key == key


# ============================================================
# 2. Config round-trips (to_config_dict → from_config_dict)
# ============================================================

class TestConfigRoundTrips:

    def test_deepgoplus_roundtrip_di(self):
        """DI-style (no _config_cache) produces valid config with correct values.
        Note: DI fallback is lossy (doesn't serialize featuriser), so we only
        verify the config dict has the right shape and values, not full round-trip."""
        model = ProteinCNN(
            protein_encoder=ProteinCNNEncoderConfig(nb_filters=32, max_kernel=16, step=8),
            head=FunctionHeadConfig(output_dim=5, hidden_dims=[16], dropout=0.0),
        )
        cfg = model.to_config_dict()
        assert cfg["kind"] == "di"
        assert cfg["model_key"] == "protein_cnn"
        assert cfg["di"]["head"]["output_dim"] == 5
        assert cfg["di"]["head"]["hidden_dims"] == [16]
        assert cfg["di"]["head"]["dropout"] == 0.0
        # Verify it's JSON-serializable
        json.dumps(cfg)

    def test_deepgoplus_roundtrip_generic(self):
        """Generic (via from_config / _config_cache) round-trip."""
        full_cfg = ProteinCNNConfig(
            protein_encoder=ProteinCNNEncoderConfig(nb_filters=32, max_kernel=16, step=8),
            head=FunctionHeadConfig(output_dim=5, hidden_dims=[16], dropout=0.0),
        )
        model = ProteinCNN.from_config(full_cfg)
        cfg = model.to_config_dict()
        assert cfg["kind"] == "generic"
        _assert_config_roundtrip(model, ProteinCNN)

    def test_deepgoplus_roundtrip_with_aspect(self):
        full_cfg = ProteinCNNConfig(
            protein_encoder=ProteinCNNEncoderConfig(nb_filters=32, max_kernel=16, step=8),
            head=FunctionHeadConfig(output_dim=3, hidden_dims=[8], dropout=0.0),
            aspect="MFO",
            label2id={"GO:0001": 0, "GO:0002": 1, "GO:0003": 2},
        )
        model = ProteinCNN.from_config(full_cfg)
        m2 = _assert_config_roundtrip(model, ProteinCNN)
        assert m2.aspect == "MFO"

    def test_embedding_mlp_roundtrip(self):
        model = EmbeddingMLP(
            encoder_dim=64,
            source_name="test_src",
            head=FunctionHeadConfig(output_dim=5, hidden_dims=[16], dropout=0.0),
        )
        _assert_config_roundtrip(model, EmbeddingMLP)

    def test_protein_structure_gnn_roundtrip_generic(self):
        cfg = ProteinStructureGNNConfig(
            protein_encoder=GNNEncoderConfig(
                model_name="GCN",
                n_hid=[32, 32],
                activations=["relu", "relu"],
                heads=None,
            ),
            pooling=ReducePoolingConfig("sum"),
            head=FunctionHeadConfig(output_dim=5, hidden_dims=[16], dropout=0.0),
        )
        model = ProteinStructureGNN.from_config(cfg)
        _assert_config_roundtrip(model, ProteinStructureGNN)

    def test_protein_structure_gnn_roundtrip_di(self):
        """ProteinStructureGNN built via DI (no _config_cache) → 'di' kind roundtrip."""
        model = ProteinStructureGNN(
            protein_encoder=GNNEncoderConfig(
                model_name="GCN",
                n_hid=[32, 32],
                activations=["relu", "relu"],
                heads=None,
                return_concat=False,
            ),
            pooling=ReducePoolingConfig("mean"),
            head=FunctionHeadConfig(output_dim=3, hidden_dims=[16], dropout=0.0),
        )
        cfg = model.to_config_dict()
        assert cfg["kind"] == "di"
        assert cfg["di"]["head"]["output_dim"] == 3

    def test_config_dict_is_json_serializable(self):
        """All model configs must be safe for json.dump."""
        model = ProteinCNN(
            protein_encoder=ProteinCNNEncoderConfig(nb_filters=32, max_kernel=16, step=8),
            head=FunctionHeadConfig(output_dim=3, hidden_dims=[8]),
        )
        cfg = model.to_config_dict()
        # Should not raise
        s = json.dumps(cfg)
        assert isinstance(s, str)


# ============================================================
# 3. Local save/load round-trip (via ProfuseHubMixin)
# ============================================================

class TestSaveLoadRoundTrip:

    def test_deepgoplus_save_load(self):
        full_cfg = ProteinCNNConfig(
            protein_encoder=ProteinCNNEncoderConfig(nb_filters=32, max_kernel=16, step=8),
            head=FunctionHeadConfig(output_dim=5, hidden_dims=[16], dropout=0.0),
        )
        model = ProteinCNN.from_config(full_cfg)

        with tempfile.TemporaryDirectory() as tmpdir:
            model._save_pretrained(tmpdir)

            # Verify files exist
            assert os.path.exists(os.path.join(tmpdir, "config.json"))
            assert os.path.exists(os.path.join(tmpdir, "pytorch_model.safetensors"))

            # Load back
            loaded = ProteinCNN.from_pretrained(tmpdir)

            assert _count_params(loaded) == _count_params(model)

            # Verify weights match
            for (n1, p1), (n2, p2) in zip(
                model.named_parameters(), loaded.named_parameters()
            ):
                assert n1 == n2, f"Name mismatch: {n1} vs {n2}"
                assert torch.allclose(p1, p2, atol=1e-6), (
                    f"Weight mismatch for {n1}"
                )

    def test_protein_structure_gnn_save_load(self):
        cfg = ProteinStructureGNNConfig(
            protein_encoder=GNNEncoderConfig(
                model_name="GAT",
                n_hid=[32, 32],
                activations=["elu", "elu"],
                heads=4,
            ),
            pooling=ReducePoolingConfig("sum"),
            head=FunctionHeadConfig(output_dim=5, hidden_dims=[16], dropout=0.0),
        )
        model = ProteinStructureGNN.from_config(cfg)
        model.eval()

        # The first GNN layer is built with in_channels=-1 (PyG lazy init), so its
        # weight only exists after a forward pass. Run one on a dummy graph batch
        # before saving.
        graphs = []
        for _ in range(2):
            num_nodes = 4
            src = list(range(num_nodes))
            dst = [(i + 1) % num_nodes for i in range(num_nodes)]
            graphs.append(
                Data(
                    x=torch.randn(num_nodes, 26),
                    edge_index=torch.tensor([src + dst, dst + src], dtype=torch.long),
                )
            )
        batch = BatchProteinInput(
            protein_ids=["p1", "p2"],
            structures=Batch.from_data_list(graphs),
        )
        with torch.no_grad():
            logits_before = model(batch).logits

        with tempfile.TemporaryDirectory() as tmpdir:
            model._save_pretrained(tmpdir)

            assert os.path.exists(os.path.join(tmpdir, "config.json"))
            assert os.path.exists(os.path.join(tmpdir, "pytorch_model.safetensors"))

            loaded = ProteinStructureGNN.from_pretrained(tmpdir)
            assert _count_params(loaded) == _count_params(model)

            loaded.eval()
            with torch.no_grad():
                logits_after = loaded(batch).logits
            assert torch.allclose(logits_before, logits_after, atol=1e-6)

    def test_embedding_mlp_save_load(self):
        model = EmbeddingMLP(
            encoder_dim=64,
            source_name="test_src",
            head=FunctionHeadConfig(output_dim=5, hidden_dims=[16], dropout=0.0),
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            model._save_pretrained(tmpdir)

            assert os.path.exists(os.path.join(tmpdir, "config.json"))
            assert os.path.exists(os.path.join(tmpdir, "pytorch_model.safetensors"))

            loaded = EmbeddingMLP.from_pretrained(tmpdir)
            assert _count_params(loaded) == _count_params(model)

    def test_config_json_has_model_key(self):
        full_cfg = ProteinCNNConfig(
            protein_encoder=ProteinCNNEncoderConfig(nb_filters=32, max_kernel=16, step=8),
            head=FunctionHeadConfig(output_dim=3, hidden_dims=[8]),
        )
        model = ProteinCNN.from_config(full_cfg)

        with tempfile.TemporaryDirectory() as tmpdir:
            model._save_pretrained(tmpdir)
            with open(os.path.join(tmpdir, "config.json")) as f:
                cfg = json.load(f)
            assert "model_key" in cfg
            assert cfg["model_key"] == "protein_cnn"


# ============================================================
# 4. Preset builders (Hydra-style)
# ============================================================

class TestPresetBuilders:

    def test_build_protein_cnn(self):
        preset = ProteinCNNPresetConfig(
            nb_filters=32,
            min_kernel=8,
            max_kernel=16,
            step=8,
            num_classes=5,
        )
        model = build_protein_cnn(preset)
        assert isinstance(model, ProteinCNN)
        assert isinstance(model, HubBaseModel)

        # Verify output dimension via architecture config
        head = model.heads[0]
        head_cfg = head.get_config()
        assert head_cfg["output_dim"] == 5
        assert head_cfg["hidden_dims"] == [5]
        assert head_cfg["dropout"] == 0.0

    def test_build_protein_structure_gnn(self):
        preset = ProteinStructureGNNPresetConfig(
            gnn_kind="GCN",
            hidden=[32, 32],
            activations=["relu", "relu"],
            heads=None,
            num_classes=3,
        )
        model = build_protein_structure_gnn(preset)
        assert isinstance(model, ProteinStructureGNN)
        assert isinstance(model, HubBaseModel)

        head = model.heads[0]
        head_cfg = head.get_config()
        assert head_cfg["output_dim"] == 3

    def test_build_embedding_mlp(self):
        preset = EmbeddingMLPPresetConfig(
            encoder_dim=64,
            source_name="test",
            head_hidden=[32],
            head_dropout=0.1,
            num_classes=5,
        )
        model = build_embedding_mlp(preset)
        assert isinstance(model, EmbeddingMLP)
        assert isinstance(model, HubBaseModel)

    def test_build_protein_layer_fusion(self):
        """ProteinLayerFusion requires ESM encoder — test config creation only."""
        preset = ProteinLayerFusionPresetConfig(
            esm_model="ESM-2-8M",
            esm_layers=None,
            pooling="mean",
            head_hidden=[16],
            dropout=0.1,
            num_classes=3,
        )
        # build_protein_layer_fusion will try to load ESM — which may not be available
        # so we test the preset config is valid
        assert preset.esm_model == "ESM-2-8M"
        assert preset.num_classes == 3

    def test_protein_layer_fusion_preset_defaults_match_paper_release(self):
        preset = ProteinLayerFusionPresetConfig()
        assert preset.esm_model == "ESM-2-3B"
        assert preset.esm_layers == [34, 35, 36]
        assert preset.branch_hidden == [2048]
        assert preset.branch_dropout == 0.3
        assert preset.branch_activation == "gelu"
        assert preset.post_concat_dim == 2048
        assert preset.head_hidden == []
        assert preset.dropout == 0.0


# ============================================================
# 5. Direct Python instantiation (DI-style)
# ============================================================

class TestDirectInstantiation:

    def test_deepgoplus_defaults(self):
        """ProteinCNN with all defaults works."""
        model = ProteinCNN()
        assert isinstance(model, ProteinCNN)
        assert isinstance(model, HubBaseModel)
        assert hasattr(model, "to_config_dict")
        assert hasattr(model, "from_config_dict")
        head_cfg = model.heads[0].get_config()
        assert head_cfg["hidden_dims"] == [1]
        assert head_cfg["dropout"] == 0.0

    def test_deepgoplus_custom_head(self):
        model = ProteinCNN(
            head=FunctionHeadConfig(output_dim=10, hidden_dims=[32, 16]),
        )
        head_cfg = model.heads[0].get_config()
        assert head_cfg["output_dim"] == 10

    def test_embedding_mlp_defaults(self):
        model = EmbeddingMLP()
        assert isinstance(model, EmbeddingMLP)
        assert isinstance(model, HubBaseModel)
        head_cfg = model.heads[0].get_config()
        assert head_cfg["hidden_dims"] == [512]
        assert head_cfg["dropout"] == 0.1

    def test_esm_mlp_default_head_configs(self):
        cfg = ESMMLPConfig()
        preset = ESMMLPPresetConfig()
        assert cfg.head.hidden_dims == [512]
        assert cfg.head.dropout == 0.1
        assert preset.head_hidden == [512]
        assert preset.head_dropout == 0.1

    def test_embedding_mlp_custom(self):
        model = EmbeddingMLP(
            encoder_dim=128,
            source_name="custom_src",
            head=FunctionHeadConfig(output_dim=7, hidden_dims=[32]),
        )
        head_cfg = model.heads[0].get_config()
        assert head_cfg["output_dim"] == 7

    def test_embedding_mlp_infers_head_output_dim_from_label2id(self):
        model = EmbeddingMLP(
            encoder_dim=128,
            source_name="custom_src",
            head={
                "output_dim": None,
                "hidden_dims": [32],
                "dropout": 0.0,
                "activation": "relu",
            },
            label2id={"GO:0001": 0, "GO:0002": 1, "GO:0003": 2},
        )
        head_cfg = model.heads[0].get_config()
        assert head_cfg["output_dim"] == 3

    def test_protein_structure_gnn_defaults(self):
        model = ProteinStructureGNN()
        assert isinstance(model, ProteinStructureGNN)
        assert isinstance(model, HubBaseModel)

    def test_protein_structure_gnn_custom(self):
        model = ProteinStructureGNN(
            protein_encoder=GNNEncoderConfig(
                model_name="GCN",
                n_hid=[16, 16],
                activations=["relu", "relu"],
                heads=None,
            ),
            head=FunctionHeadConfig(output_dim=10, hidden_dims=[32]),
        )
        head_cfg = model.heads[0].get_config()
        assert head_cfg["output_dim"] == 10

    def test_model_has_model_key(self):
        """All registered models should have model_key set by @register_model."""
        model = ProteinCNN()
        assert hasattr(model, "model_key")
        assert model.model_key == "protein_cnn"

    def test_protein_structure_gnn_has_model_key(self):
        model = ProteinStructureGNN()
        assert model.model_key == "protein_structure_gnn"


# ============================================================
# 6. Hub class hierarchy checks
# ============================================================

class TestHubHierarchy:

    def test_hub_base_model_is_base_model_plus_mixin(self):
        """HubBaseModel should combine BaseModel and ProfuseHubMixin."""
        from profuse.models.base_model import BaseModel
        assert issubclass(HubBaseModel, BaseModel)
        assert issubclass(HubBaseModel, ProfuseHubMixin)

    def test_deepgoplus_inherits_hub_base_model(self):
        assert issubclass(ProteinCNN, HubBaseModel)

    def test_protein_structure_gnn_inherits_hub_base_model(self):
        assert issubclass(ProteinStructureGNN, HubBaseModel)

    def test_embedding_mlp_inherits_hub_base_model(self):
        assert issubclass(EmbeddingMLP, HubBaseModel)

    def test_protein_layer_fusion_inherits_hub_base_model(self):
        assert issubclass(ProteinLayerFusion, HubBaseModel)

# ============================================================
# 7. Ensemble __init__ exports
# ============================================================

class TestEnsembleExports:
    """Verify ensemble package exports all needed symbols."""

    def test_ensemble_model(self):
        assert EnsembleModel is not None

    def test_ensemble_member(self):
        assert EnsembleMember is not None

    def test_label_space_policy(self):
        assert LabelSpacePolicy is not None

    def test_global_fixed_label_space(self):
        assert GlobalFixedLabelSpace is not None

    def test_ensemble_combiner(self):
        assert EnsembleCombiner is not None

    def test_weighted_sum_combiner(self):
        assert WeightedSumCombiner is not None

# ============================================================
# 8. Forward pass after round-trip (sanity check)
# ============================================================

class TestForwardAfterRoundTrip:

    def test_deepgoplus_forward_after_config_roundtrip(self):
        full_cfg = ProteinCNNConfig(
            protein_encoder=ProteinCNNEncoderConfig(nb_filters=32, max_kernel=16, step=8),
            head=FunctionHeadConfig(output_dim=5, hidden_dims=[16], dropout=0.0),
        )
        model = ProteinCNN.from_config(full_cfg)
        model2 = _assert_config_roundtrip(model, ProteinCNN)

        # Forward pass (using featuriser to create features from sequences)
        batch = BatchProteinInput(sequences=["ACDEFGHIKLMNPQRSTVWY", "ACDEFGHIKLM"])
        model.eval()
        model2.eval()

        with torch.no_grad():
            out1 = model(batch)
            out2 = model2(batch)

        assert out1.logits.shape == out2.logits.shape
        assert out1.logits.shape == (2, 5)

    def test_deepgoplus_forward_after_save_load(self):
        full_cfg = ProteinCNNConfig(
            protein_encoder=ProteinCNNEncoderConfig(nb_filters=32, max_kernel=16, step=8),
            head=FunctionHeadConfig(output_dim=5, hidden_dims=[16], dropout=0.0),
        )
        model = ProteinCNN.from_config(full_cfg)

        with tempfile.TemporaryDirectory() as tmpdir:
            model._save_pretrained(tmpdir)
            loaded = ProteinCNN.from_pretrained(tmpdir)

            batch = BatchProteinInput(sequences=["ACDEFGHIKLMNPQRSTVWY"])
            model.eval()
            loaded.eval()

            with torch.no_grad():
                out1 = model(batch)
                out2 = loaded(batch)

            assert torch.allclose(out1.logits, out2.logits, atol=1e-5), (
                f"Logits mismatch after save/load:\n{out1.logits}\nvs\n{out2.logits}"
            )
