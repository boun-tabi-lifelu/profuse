import torch
import torch.nn as nn
from profuse.models.schema.inputs import BatchProteinInput

class InjectNodeFeatures(nn.Module):
    """
    Task transform: copy features[source_key] → PyG Batch .x on features[graph_key].
    
    For residue-level precomputed embeddings stored as padded [B, L_max, D],
    this unpads and concatenates them into flat [N_total, D] and assigns to b.x.
    It automatically handles any length mismatches between the source sequence
    and the graph node count by truncating or zero-padding.
    """
    def __init__(self, source_key: str = "esm", graph_key: str = "struct"):
        super().__init__()
        self.source_key = source_key
        self.graph_key = graph_key
        
    def forward(self, batch: BatchProteinInput) -> BatchProteinInput:
        if batch.features is None:
            return batch
            
        if self.source_key not in batch.features or self.graph_key not in batch.features:
            return batch
            
        source_feats = batch.features[self.source_key] # [B, L_max, D]
        pyg = batch.features[self.graph_key]
        
        # Determine number of nodes per graph in the PyG batch
        if hasattr(pyg, 'ptr') and pyg.ptr is not None:
            node_counts = (pyg.ptr[1:] - pyg.ptr[:-1]).tolist()
        elif hasattr(pyg, 'batch') and pyg.batch is not None:
            node_counts = torch.bincount(pyg.batch).tolist()
        else:
            # Fallback for single graphs
            node_counts = [pyg.num_nodes]
            
        num_graphs = source_feats.size(0)
        if len(node_counts) != num_graphs:
            raise ValueError(f"Batch size mismatch: {num_graphs} in source_feats, {len(node_counts)} in PyG batch")
            
        device = source_feats.device
        flat_feats = []
        
        for i, num_nodes in enumerate(node_counts):
            # If batch.lengths is available, use it; otherwise fallback to num_nodes
            if getattr(batch, 'lengths', None) is not None:
                seq_len = int(batch.lengths[i].item())
            else:
                seq_len = num_nodes
                
            # Avoid out of bounds if seq_len is somehow larger than max length
            actual_len = min(seq_len, source_feats.size(1))
            emb_i = source_feats[i, :actual_len] # [L, D]
            L, D = emb_i.shape
            
            # Handle mismatches between sequence length and graph node count
            if L == num_nodes:
                flat_feats.append(emb_i)
            elif L > num_nodes:
                # Sequence is longer than graph -> truncate
                flat_feats.append(emb_i[:num_nodes])
            else:
                # Sequence is shorter than graph -> pad
                pad = torch.zeros((num_nodes - L, D), dtype=emb_i.dtype, device=device)
                flat_feats.append(torch.cat([emb_i, pad], dim=0))
                
        pyg.x = torch.cat(flat_feats, dim=0)
        batch.features[self.graph_key] = pyg
        
        return batch
