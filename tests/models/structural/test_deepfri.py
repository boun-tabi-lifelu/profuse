# tests/models/structural/test_deepfri.py
"""Tests for the DeepFRI integration pipeline.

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
        source_tag="deepfri",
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
        source_tag="deepfri",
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
        assert any("deepfri" in s for s in out.sources)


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

class TestDeepFRIPipeline:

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
