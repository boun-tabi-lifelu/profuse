import torch
import pytest
from torch_geometric.data import Data, Batch
from unittest.mock import MagicMock

from profuse.models.schema.inputs import BatchProteinInput
from profuse.features.task_transforms import InjectNodeFeatures


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_batch(graphs, esm_feats, lengths=None, source_key="esm"):
    """Build a BatchProteinInput with a PyG Batch and padded ESM embeddings."""
    pyg_batch = Batch.from_data_list(graphs)
    batch = BatchProteinInput()
    batch.features = {
        source_key: esm_feats,
        "struct": pyg_batch,
    }
    if lengths is not None:
        batch.features[f"{source_key}__lengths"] = lengths
    return batch


# ---------------------------------------------------------------------------
# 7.1  Alignment with missing residues
# ---------------------------------------------------------------------------

def test_inject_node_features_missing_residues():
    """
    Invariant: embedding at position i goes to the node whose residue_idx == i.
    With missing residues (positions 3, 4, 7 unresolved), nodes only exist for
    positions [0,1,2,5,6].  After InjectNodeFeatures, pyg.x[:,0] must equal
    the corresponding embedding positions exactly.
    """
    transform = InjectNodeFeatures(source_key="esm", graph_key="struct")

    L_total = 8
    D = 4
    resolved_positions = [0, 1, 2, 5, 6]  # positions 3, 4, 7 are missing
    N = len(resolved_positions)

    # source_feats[i, pos, :] = pos  — easy to verify
    esm_feats = torch.zeros(1, L_total, D)
    for pos in range(L_total):
        esm_feats[0, pos, :] = float(pos)

    residue_idx = torch.tensor(resolved_positions, dtype=torch.long)
    g = Data(num_nodes=N, edge_index=torch.empty(2, 0, dtype=torch.long))
    g.residue_idx = residue_idx

    pyg_batch = Batch.from_data_list([g])

    batch = BatchProteinInput()
    batch.features = {"esm": esm_feats, "struct": pyg_batch}

    out = transform(batch)
    pyg_out = out.features["struct"]

    assert pyg_out.x.shape == (N, D)
    # Each node's feature should equal its resolved position index
    expected = torch.tensor(resolved_positions, dtype=torch.float).unsqueeze(1).expand(N, D)
    assert torch.allclose(pyg_out.x, expected), (
        f"Expected x[:,0] == {resolved_positions}, got {pyg_out.x[:,0].tolist()}"
    )


# ---------------------------------------------------------------------------
# 7.1  Exact-match case (residue_idx == arange, all residues resolved)
# ---------------------------------------------------------------------------

def test_inject_node_features_all_resolved():
    """All residues resolved: residue_idx = arange(N). Embeddings line up exactly."""
    transform = InjectNodeFeatures(source_key="esm", graph_key="struct")

    B, D = 2, 5
    lengths = torch.tensor([3, 4])
    L_max = 4

    esm_feats = torch.randn(B, L_max, D)

    graph1 = Data(
        num_nodes=3,
        edge_index=torch.tensor([[0, 1], [1, 2]], dtype=torch.long),
        residue_idx=torch.arange(3, dtype=torch.long),
    )
    graph2 = Data(
        num_nodes=4,
        edge_index=torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long),
        residue_idx=torch.arange(4, dtype=torch.long),
    )
    pyg_batch = Batch.from_data_list([graph1, graph2])

    batch = BatchProteinInput()
    batch.features = {
        "esm": esm_feats,
        "struct": pyg_batch,
        "esm__lengths": lengths,
    }

    out = transform(batch)
    pyg_out = out.features["struct"]

    assert pyg_out.x.shape == (7, D)
    assert torch.allclose(pyg_out.x[:3], esm_feats[0, :3])
    assert torch.allclose(pyg_out.x[3:], esm_feats[1, :4])


# ---------------------------------------------------------------------------
# 7.2  Out-of-bounds raises
# ---------------------------------------------------------------------------

def test_inject_node_features_oob_raises():
    """residue_idx >= sequence length must raise ValueError in strict mode."""
    transform = InjectNodeFeatures(source_key="esm", graph_key="struct", strict=True)

    D = 4
    L = 3
    esm_feats = torch.randn(1, L, D)

    # Node at position 5 is out of bounds for a sequence of length 3
    g = Data(
        num_nodes=2,
        edge_index=torch.empty(2, 0, dtype=torch.long),
        residue_idx=torch.tensor([0, 5], dtype=torch.long),
    )
    pyg_batch = Batch.from_data_list([g])

    batch = BatchProteinInput()
    batch.features = {
        "esm": esm_feats,
        "struct": pyg_batch,
        "esm__lengths": torch.tensor([L]),
    }

    with pytest.raises(ValueError, match="residue_idx out of bounds"):
        transform(batch)


# ---------------------------------------------------------------------------
# 7.2  Missing residue_idx raises when required
# ---------------------------------------------------------------------------

def test_inject_node_features_missing_residue_idx_raises():
    """Graph without residue_idx must raise when require_residue_idx=True (default)."""
    transform = InjectNodeFeatures(source_key="esm", graph_key="struct")

    esm_feats = torch.randn(1, 5, 4)
    g = Data(num_nodes=3, edge_index=torch.empty(2, 0, dtype=torch.long))
    # no residue_idx set
    pyg_batch = Batch.from_data_list([g])

    batch = BatchProteinInput()
    batch.features = {"esm": esm_feats, "struct": pyg_batch}

    with pytest.raises(ValueError, match="residue_idx"):
        transform(batch)


# ---------------------------------------------------------------------------
# 7.3  PrecomputedEmbeddingFeaturizer: second source loads when first is present
# ---------------------------------------------------------------------------

def test_precomputed_featurizer_continues_past_existing_key():
    """
    When feature_key A is already present in batch.features,
    the featurizer must still load feature_key B (continue, not return).
    """
    from profuse.features.featurizer import PrecomputedEmbeddingFeaturizer
    from profuse.features.precomputed_config import PrecomputedEmbeddingConfig

    D = 8
    ids = ["prot1", "prot2"]

    emb_a = torch.randn(2, D)  # protein-level, already present
    emb_b_list = [torch.randn(3, D), torch.randn(5, D)]  # residue-level, missing

    # Mock stores
    store_a = MagicMock()
    store_a.get_batch.return_value = emb_a

    store_b = MagicMock()
    store_b.get_batch.return_value = emb_b_list

    cfg_a = MagicMock(spec=PrecomputedEmbeddingConfig)
    cfg_a.feature_key = "esm_protein"
    cfg_a.level = "protein"
    cfg_a.build_store.return_value = store_a

    cfg_b = MagicMock(spec=PrecomputedEmbeddingConfig)
    cfg_b.feature_key = "esm_residue"
    cfg_b.level = "residue"
    cfg_b.build_store.return_value = store_b

    featurizer = PrecomputedEmbeddingFeaturizer([cfg_a, cfg_b])

    # Pre-populate source A so the featurizer should skip it but still load B
    batch = BatchProteinInput()
    batch.protein_ids = ids
    batch.features = {"esm_protein": emb_a}  # already present

    out = featurizer(batch)

    # A was already there — store_a.get_batch should NOT have been called
    store_a.get_batch.assert_not_called()

    # B was missing — should have been loaded
    assert "esm_residue" in out.features
    assert "esm_residue__lengths" in out.features
    assert out.features["esm_residue"].shape == (2, 5, D)  # padded to L_max=5
    assert out.features["esm_residue__lengths"].tolist() == [3, 5]
