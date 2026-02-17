"""Tests for GNNEncoder (structure encoder)."""

import pytest
import torch
from torch_geometric.data import Data, Batch

from profuse.models.encoders.structure.gnn import GNNEncoder, GNNEncoderConfig
from profuse.models.schema.inputs import BatchProteinInput
from profuse.models.schema.outputs import BatchResidueEmbeddingOutput


# ── helpers ──────────────────────────────────────────────────────────────────

def _make_graph(num_nodes: int, node_dim: int, add_edge_weight: bool = True) -> Data:
    src = list(range(num_nodes))
    dst = [(i + 1) % num_nodes for i in range(num_nodes)]
    edge_index = torch.tensor([src + dst, dst + src], dtype=torch.long)
    x = torch.randn(num_nodes, node_dim)
    kwargs = {}
    if add_edge_weight:
        kwargs["edge_weight"] = torch.ones(edge_index.size(1))
    return Data(x=x, edge_index=edge_index, **kwargs)


@pytest.fixture
def pyg_batch():
    """Batch of 3 graphs with different sizes (total 16 nodes, dim=26)."""
    graphs = [_make_graph(5, 26), _make_graph(8, 26), _make_graph(3, 26)]
    return Batch.from_data_list(graphs)


@pytest.fixture
def protein_input(pyg_batch):
    return BatchProteinInput(
        protein_ids=["p1", "p2", "p3"],
        sequences=None,
        features=pyg_batch,
        labels=torch.zeros(3, 10),
    )


# ── GNNEncoderConfig ─────────────────────────────────────────────────────────

class TestGNNEncoderConfig:

    def test_defaults(self):
        cfg = GNNEncoderConfig()
        assert cfg.model_name == "GAT"
        assert len(cfg.n_hid) == 2
        assert len(cfg.activations) == 2
        assert len(cfg.layer_types) == 2

    def test_custom(self):
        cfg = GNNEncoderConfig(model_name="GCN", n_hid=[64, 128, 256])
        assert len(cfg.layer_types) == 3

    def test_to_kwargs(self):
        cfg = GNNEncoderConfig()
        kw = cfg.to_kwargs()
        enc = GNNEncoder(**kw)
        assert len(enc.convs) == 2


# ── GNNEncoder ───────────────────────────────────────────────────────────────

class TestGNNEncoder:

    @pytest.fixture
    def gat_encoder(self):
        return GNNEncoder(
            model_name="GAT", layer_types=["GAT", "GAT"],
            n_hid=[32, 32], activations=["elu", "elu"],
            dropout=0.0, use_edge_weight=True, heads=4,
            return_concat=True, source_tag="test",
        )

    @pytest.fixture
    def gcn_encoder(self):
        return GNNEncoder(
            model_name="GCN", layer_types=["GCN"],
            n_hid=[64], activations=["relu"],
            dropout=0.0, use_edge_weight=False, return_concat=False,
        )

    def test_gat_forward(self, gat_encoder, protein_input):
        out = gat_encoder(protein_input)
        assert isinstance(out, BatchResidueEmbeddingOutput)
        assert out.embeddings.shape[0] == 16  # 5+8+3
        assert out.batch_info.shape[0] == 16

    def test_gcn_forward(self, gcn_encoder, protein_input):
        out = gcn_encoder(protein_input)
        assert isinstance(out, BatchResidueEmbeddingOutput)
        assert out.embeddings.shape == (16, 64)

    def test_concat_output_dim(self, gat_encoder, protein_input):
        out = gat_encoder(protein_input)
        assert out.embeddings.shape[1] == 64  # 2 layers × 32

    def test_no_concat_last_only(self, gcn_encoder, protein_input):
        out = gcn_encoder(protein_input)
        assert out.embeddings.shape[1] == 64

    def test_none_features_raises(self):
        enc = GNNEncoder(
            model_name="GAT", layer_types=["GAT"],
            n_hid=[32], activations=["elu"], use_edge_weight=True, heads=4,
        )
        empty = BatchProteinInput(protein_ids=["p1"])
        with pytest.raises(ValueError, match="None"):
            enc(empty)

    def test_source_tags(self, gat_encoder, protein_input):
        out = gat_encoder(protein_input)
        assert any("test" in s for s in out.sources)

    def test_gradient_flow(self, gat_encoder, protein_input):
        out = gat_encoder(protein_input)
        out.embeddings.sum().backward()
        for conv in gat_encoder.convs:
            for p in conv.parameters():
                if p.requires_grad:
                    assert p.grad is not None

    @pytest.mark.parametrize("layer", ["GCN", "GAT", "GATv2"])
    def test_layer_types(self, layer, protein_input):
        enc = GNNEncoder(
            model_name=layer, layer_types=[layer],
            n_hid=[32], activations=["relu"],
            dropout=0.0, use_edge_weight=(layer == "GCN"),
            heads=4 if layer != "GCN" else None,
            return_concat=False,
        )
        out = enc(protein_input)
        assert out.embeddings.shape[0] == 16
