import torch
import pytest
from torch_geometric.data import Data, Batch

from profuse.models.schema.inputs import BatchProteinInput
from profuse.features.task_transforms import InjectNodeFeatures

def test_inject_node_features_exact_match():
    # Test case where sequence length exactly matches graph nodes
    transform = InjectNodeFeatures(source_key="esm", graph_key="struct")
    
    # 2 graphs: first has 3 nodes, second has 4 nodes. D=5
    B, D = 2, 5
    lengths = torch.tensor([3, 4])
    L_max = 4
    
    # Precomputed embeddings
    esm_feats = torch.randn(B, L_max, D)
    
    # PyG Batch
    edges1 = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
    graph1 = Data(num_nodes=3, edge_index=edges1)
    
    edges2 = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
    graph2 = Data(num_nodes=4, edge_index=edges2)
    
    pyg_batch = Batch.from_data_list([graph1, graph2])
    
    batch = BatchProteinInput()
    batch.features = {
        "esm": esm_feats,
        "struct": pyg_batch
    }
    batch.lengths = lengths
    
    out_batch = transform(batch)
    
    pyg_out = out_batch.features["struct"]
    # Total nodes = 7
    assert pyg_out.x.shape == (7, 5)
    
    # Check that exact sequences were extracted
    assert torch.allclose(pyg_out.x[:3], esm_feats[0, :3])
    assert torch.allclose(pyg_out.x[3:], esm_feats[1, :4])


def test_inject_node_features_mismatch():
    # Test case where sequence lengths mismatch graph nodes
    # First sequence is longer than graph (truncation)
    # Second sequence is shorter than graph (padding)
    transform = InjectNodeFeatures(source_key="esm", graph_key="struct")
    
    B, D = 2, 5
    L_max = 5
    
    # Sequence 1: len 5 (graph has 3 nodes) -> truncate 2
    # Sequence 2: len 2 (graph has 4 nodes) -> pad 2
    lengths = torch.tensor([5, 2])
    
    esm_feats = torch.randn(B, L_max, D)
    
    graph1 = Data(num_nodes=3, edge_index=torch.empty(2, 0, dtype=torch.long))
    graph2 = Data(num_nodes=4, edge_index=torch.empty(2, 0, dtype=torch.long))
    pyg_batch = Batch.from_data_list([graph1, graph2])
    
    batch = BatchProteinInput()
    batch.features = {"esm": esm_feats, "struct": pyg_batch}
    batch.lengths = lengths
    
    out_batch = transform(batch)
    pyg_out = out_batch.features["struct"]
    
    assert pyg_out.x.shape == (7, 5) # 3 + 4 nodes
    
    # First graph should be truncated sequence
    assert torch.allclose(pyg_out.x[:3], esm_feats[0, :3])
    
    # Second graph should be padded sequence
    assert torch.allclose(pyg_out.x[3:5], esm_feats[1, :2])
    
    # Check padding is zeros
    assert torch.allclose(pyg_out.x[5:7], torch.zeros(2, D))
