# tests/models/structural/test_protein_structure_gnn.py
"""Tests for the ProteinStructureGNN integration pipeline.

Tests cover:
1. GNNEncoder construction + forward pass with synthetic PyG batch
2. GNNEncoder reading from `protein_input.structures` (StructureDataset path)
3. Pooling compatibility (SumPooling with scatter-style batch_info)
4. Full pipeline: GNNEncoder → SumPooling → FunctionPredictionHead
5. Gradient flow through the pipeline
6. BaseModel forward with GNN encoder
"""
import pytest
import torch
import torch.nn as nn
from torch_geometric.data import Data, Batch

from profuse.models.encoders.structure.gnn import GNNEncoder, GNNEncoderConfig
from profuse.models.pooling.base import SumPooling, ReducePooling, MeanPooling
from profuse.models.prediction_heads.classifier import FunctionPredictionHead
from profuse.models.base_model import BaseModel
from profuse.models.schema.inputs import BatchProteinInput
from profuse.models.schema.outputs import BatchResidueEmbeddingOutput, BatchProteinEmbeddingOutput
from profuse.data.modules.structure_dataset import pyg_to_batch_input
from profuse.features.base import BaseFeaturizer


# ──────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────

def _make_graph(num_nodes: int, node_dim: int, add_edge_weight: bool = True) -> Data:
    """Create a simple loop graph with random node features."""
    src = list(range(num_nodes))
    dst = [(i + 1) % num_nodes for i in range(num_nodes)]
    edge_index = torch.tensor([src + dst, dst + src], dtype=torch.long)
    x = torch.randn(num_nodes, node_dim)
    kwargs = {}
    if add_edge_weight:
        kwargs["edge_weight"] = torch.ones(edge_index.size(1))
    return Data(x=x, edge_index=edge_index, **kwargs)


@pytest.fixture
def simple_pyg_batch():
    """Batch of 3 graphs with different sizes."""
    graphs = [_make_graph(5, 26), _make_graph(8, 26), _make_graph(3, 26)]
    return Batch.from_data_list(graphs)


@pytest.fixture
def protein_input_from_structures(simple_pyg_batch):
    """BatchProteinInput with PyG Batch in `.structures` (StructureDataset style)."""
    return BatchProteinInput(
        protein_ids=["p1", "p2", "p3"],
        sequences=None,
        structures=simple_pyg_batch,
        labels=torch.zeros(3, 10),
    )


@pytest.fixture
def protein_input_from_features(simple_pyg_batch):
    """BatchProteinInput with PyG Batch in `.features` (featuriser style)."""
    return BatchProteinInput(
        protein_ids=["p1", "p2", "p3"],
        sequences=None,
        features=simple_pyg_batch,
        labels=torch.zeros(3, 10),
    )


@pytest.fixture
def gnn_encoder():
    """2-layer GAT GNNEncoder."""
    return GNNEncoder(
        model_name="GAT",
        layer_types=["GAT", "GAT"],
        n_hid=[32, 32],
        activations=["elu", "elu"],
        dropout=0.0,
        edge_types=1,
        use_edge_weight=True,
        use_edge_features=False,
        heads=4,
        return_concat=True,
        source_tag="protein_structure_gnn",
    )


@pytest.fixture
def gnn_encoder_no_concat():
    """2-layer GAT that returns only the last layer."""
    return GNNEncoder(
        model_name="GAT",
        layer_types=["GAT", "GAT"],
        n_hid=[32, 32],
        activations=["elu", "elu"],
        dropout=0.0,
        edge_types=1,
        use_edge_weight=True,
        use_edge_features=False,
        heads=4,
        return_concat=False,
        source_tag="protein_structure_gnn",
    )


# ──────────────────────────────────────────────
# GNNEncoder tests
# ──────────────────────────────────────────────

class TestGNNEncoder:

    def test_forward_from_structures(self, gnn_encoder, protein_input_from_structures):
        """GNNEncoder reads from protein_input.structures."""
        out = gnn_encoder(protein_input_from_structures)
        assert isinstance(out, BatchResidueEmbeddingOutput)
        # 5 + 8 + 3 = 16 total nodes
        assert out.embeddings.shape[0] == 16
        assert out.batch_info is not None
        assert out.batch_info.shape[0] == 16

    def test_batch_info_never_none_single_graph(self, gnn_encoder):
        """batch_info is synthesised even for a single-graph batch."""
        g = _make_graph(6, 26)
        batch = Batch.from_data_list([g])
        inp = BatchProteinInput(
            protein_ids=["p1"],
            structures=batch,
        )
        out = gnn_encoder(inp)
        assert out.batch_info is not None
        assert out.batch_info.shape[0] == out.embeddings.shape[0]
        assert int(out.batch_info.max()) == 0  # single protein → all zeros

    def test_batch_info_reconstructed_from_ptr(self, gnn_encoder):
        """batch_info is reconstructed from .ptr when .batch is lost (e.g. after .to())."""
        graphs = [_make_graph(5, 26), _make_graph(8, 26), _make_graph(3, 26)]
        batch = Batch.from_data_list(graphs)
        # Simulate PyG losing ._batch during .to(device)
        batch._batch = None
        inp = BatchProteinInput(
            protein_ids=["p1", "p2", "p3"],
            structures=batch,
        )
        out = gnn_encoder(inp)
        assert out.batch_info is not None
        assert out.batch_info.shape[0] == 16  # 5 + 8 + 3
        assert int(out.batch_info.max()) == 2  # 3 proteins → 0, 1, 2

    def test_forward_from_features(self, gnn_encoder, protein_input_from_features):
        """GNNEncoder falls back to protein_input.features."""
        out = gnn_encoder(protein_input_from_features)
        assert isinstance(out, BatchResidueEmbeddingOutput)
        assert out.embeddings.shape[0] == 16

    def test_concat_output_dim(self, gnn_encoder, protein_input_from_structures):
        """With return_concat=True, output dim = sum of all layer dims."""
        out = gnn_encoder(protein_input_from_structures)
        # 2 layers × 32 = 64
        assert out.embeddings.shape[1] == 64

    def test_no_concat_output_dim(self, gnn_encoder_no_concat, protein_input_from_structures):
        """With return_concat=False, output dim = last layer dim."""
        out = gnn_encoder_no_concat(protein_input_from_structures)
        assert out.embeddings.shape[1] == 32

    def test_raises_on_none_input(self, gnn_encoder):
        """Raises ValueError when both structures and features are None."""
        empty_input = BatchProteinInput(
            protein_ids=["p1"],
            sequences=None,
        )
        with pytest.raises(ValueError, match="both are None"):
            gnn_encoder(empty_input)

    def test_source_tags(self, gnn_encoder, protein_input_from_structures):
        """Sources reflect source_tag."""
        out = gnn_encoder(protein_input_from_structures)
        assert any("protein_structure_gnn" in s for s in out.sources)


class TestGNNEncoderConfig:

    def test_defaults(self):
        cfg = GNNEncoderConfig()
        assert cfg.model_name == "GAT"
        assert len(cfg.n_hid) == 2
        assert len(cfg.activations) == 2
        assert len(cfg.layer_types) == 2

    def test_to_kwargs_builds_encoder(self):
        cfg = GNNEncoderConfig(model_name="GCN", n_hid=[64, 128], activations=["relu", "relu"])
        enc = GNNEncoder(**cfg.to_kwargs())
        assert len(enc.convs) == 2


# ──────────────────────────────────────────────
# Pooling compatibility
# ──────────────────────────────────────────────

class TestPoolingWithGNN:

    @pytest.mark.parametrize("pool_cls", [SumPooling, MeanPooling])
    def test_scatter_pooling(self, gnn_encoder, protein_input_from_structures, pool_cls):
        """ReducePooling handles scatter-style (N, D) + batch_info from GNN."""
        out = gnn_encoder(protein_input_from_structures)
        pool = pool_cls()
        pooled = pool(out)
        assert isinstance(pooled, BatchProteinEmbeddingOutput)
        assert pooled.embeddings.shape == (3, 64)  # 3 proteins, concat dim=64


# ──────────────────────────────────────────────
# Full pipeline: GNN → Pool → Head
# ──────────────────────────────────────────────

class TestProteinStructureGNNPipeline:

    def test_forward_no_errors(self, gnn_encoder, protein_input_from_structures):
        """Full forward: GNN → SumPooling → FunctionPredictionHead."""
        pool = SumPooling()
        head = FunctionPredictionHead(input_dim=64, output_dim=10, hidden_dims=[])

        residue_out = gnn_encoder(protein_input_from_structures)
        protein_out = pool(residue_out)
        annot_out = head(protein_out)

        assert annot_out.logits.shape == (3, 10)

    def test_gradient_flow(self, gnn_encoder, protein_input_from_structures):
        """Gradients flow from loss through head → pool → GNN."""
        pool = SumPooling()
        head = FunctionPredictionHead(input_dim=64, output_dim=10, hidden_dims=[])

        residue_out = gnn_encoder(protein_input_from_structures)
        protein_out = pool(residue_out)
        annot_out = head(protein_out)

        loss = annot_out.logits.sum()
        loss.backward()

        # Check GNN conv layers received gradients
        for conv in gnn_encoder.convs:
            for p in conv.parameters():
                if p.requires_grad:
                    assert p.grad is not None, f"Gradient missing for {conv}"
                    assert p.grad.abs().sum() > 0, f"Zero gradient for {conv}"


# ──────────────────────────────────────────────
# BaseModel integration
# ──────────────────────────────────────────────

class TestBaseModelWithGNN:

    def test_base_model_forward(self, protein_input_from_structures):
        """BaseModel.forward works with GNNEncoder + SumPooling."""
        enc = GNNEncoder(
            model_name="GAT",
            layer_types=["GAT"],
            n_hid=[32],
            activations=["elu"],
            dropout=0.0,
            use_edge_weight=True,
            heads=4,
            return_concat=False,
        )
        pool = SumPooling()
        head = FunctionPredictionHead(input_dim=32, output_dim=10, hidden_dims=[])

        model = BaseModel(
            protein_encoder=enc,
            pooling=pool,
            heads=[head],
        )
        out = model(protein_input_from_structures)
        assert out.logits.shape == (3, 10)

    def test_base_model_with_hidden_head(self, protein_input_from_structures):
        """BaseModel with a head that has hidden layers."""
        enc = GNNEncoder(
            model_name="GCN",
            layer_types=["GCN", "GCN"],
            n_hid=[64, 64],
            activations=["relu", "relu"],
            dropout=0.0,
            use_edge_weight=True,
            return_concat=True,
        )
        pool = MeanPooling()
        head = FunctionPredictionHead(input_dim=128, output_dim=5, hidden_dims=[64])

        model = BaseModel(
            protein_encoder=enc,
            pooling=pool,
            heads=[head],
        )
        out = model(protein_input_from_structures)
        assert out.logits.shape == (3, 5)


# ──────────────────────────────────────────────
# pyg_to_batch_input label shape
# ──────────────────────────────────────────────

class TestPygToBatchInput:

    def test_labels_shape_is_2d(self):
        """Labels must be [B, C], not flat [B*C] from PyG concatenation."""
        num_classes = 50
        graphs = [
            Data(
                x=torch.randn(4, 10),
                edge_index=torch.tensor([[0, 1], [1, 0]]),
                graph_y=torch.zeros(num_classes),
            )
            for _ in range(8)
        ]
        batch = pyg_to_batch_input(graphs)
        assert batch.labels.shape == (8, num_classes)

    def test_labels_values_preserved(self):
        """Per-graph labels are stacked correctly, not concatenated."""
        g1 = Data(x=torch.randn(3, 5), edge_index=torch.tensor([[0], [1]]),
                  graph_y=torch.tensor([1.0, 0.0, 1.0]))
        g2 = Data(x=torch.randn(4, 5), edge_index=torch.tensor([[0], [1]]),
                  graph_y=torch.tensor([0.0, 1.0, 0.0]))
        batch = pyg_to_batch_input([g1, g2])
        assert batch.labels.shape == (2, 3)
        torch.testing.assert_close(batch.labels[0], g1.graph_y)
        torch.testing.assert_close(batch.labels[1], g2.graph_y)


# ──────────────────────────────────────────────
# BaseFeaturizer device tracking
# ──────────────────────────────────────────────

class TestBaseFeaturizerDevice:

    def test_device_property_exists(self):
        """BaseFeaturizer exposes a .device property via registered buffer."""
        feat = BaseFeaturizer()
        assert feat.device == torch.device("cpu")

    def test_device_follows_parent_model(self):
        """Featurizer device tracks the parent nn.Module after .to()."""
        class Parent(nn.Module):
            def __init__(self):
                super().__init__()
                self.feat = BaseFeaturizer()
                self.linear = nn.Linear(4, 4)
        model = Parent()
        assert model.feat.device == torch.device("cpu")
        # .to("cpu") is a no-op but exercises the path
        model.to("cpu")
        assert model.feat.device == torch.device("cpu")
