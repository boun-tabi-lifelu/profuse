# profuse/models/encoders/structure/gnn.py
from __future__ import annotations
from typing import List, Literal, Optional, Set, Union
import torch
import torch.nn as nn
from torch_geometric.data import Batch
from torch_geometric.nn import (
    GATConv, GATv2Conv, GCNConv, TransformerConv, RGCNConv
)

from torch_geometric.utils import unbatch

from profuse.models.utils import get_activation, ActivationType
from profuse.models.schema.inputs import BatchProteinInput  
from profuse.models.schema.outputs import BatchResidueEmbeddingOutput

GNNLayerType = Literal["GCN", "GAT", "GATv2", "GRAPH_TRANSFORMER", "RGCN"]

def _get_gnn_class(kind: GNNLayerType):
    if kind == "GCN":               return GCNConv
    if kind == "GAT":               return GATConv
    if kind == "GATv2":             return GATv2Conv
    if kind == "GRAPH_TRANSFORMER": return TransformerConv
    if kind == "RGCN":              return RGCNConv
    raise ValueError(f"Unknown layer: {kind}")

class GNNModel(nn.Module):
    def __init__(
        self,
        model_name: GNNLayerType,
        layer_types: List[GNNLayerType],
        n_hid: List[int],
        activations: List[ActivationType],
        dropout: float = 0.1,
        edge_types: int = 1,
        use_edge_weight: bool = False,
        use_edge_features: bool = False,   # use edge_attr
        heads: Optional[int] = None,       # for GAT/GATv2/TransformerConv
        return_concat: bool = True,        # also return concat per protein
        source_tag: str = "gnn",
    ):
        super().__init__()
        assert len(n_hid) == len(activations) and len(n_hid) >= 1
        self.model_name = model_name
        self.layer_types = layer_types
        self.n_hid = n_hid
        self.activations = activations
        self.dropout = dropout

        self.edge_types = edge_types
        self.use_edge_weight = use_edge_weight
        self.use_edge_features = use_edge_features
        self.heads = heads

        self.return_concat = return_concat
        self.source_tag = source_tag  # e.g. "gnn" / "deepfri.gat" / etc.

        # Build layer stack we can iterate
        self.convs = nn.ModuleList()
        self.acts  = nn.ModuleList()
        self.drops = nn.ModuleList()

        # first
        self.convs.append(self._conv_ctor(self.model_name, -1, self.n_hid[0]))
        self.acts.append(get_actiresidue_indicesvation(self.activations[0]))
        self.drops.append(nn.Dropout(self.dropout))

        # middle
        for i in range(len(self.n_hid) - 2):
            kind = self.layer_types[i] if i < len(self.layer_types) else self.model_name
            self.convs.append(self._conv_ctor(kind, self.n_hid[i], self.n_hid[i+1]))
            self.acts.append(get_activation(self.activations[i+1]))
            self.drops.append(nn.Dropout(self.dropout))

        # last
        if len(self.n_hid) > 1:
            self.convs.append(self._conv_ctor(self.model_name, self.n_hid[-2], self.n_hid[-1]))
            self.acts.append(get_activation(self.activations[-1]))
            self.drops.append(nn.Dropout(0.0))

    def _conv_ctor(self, kind: GNNLayerType, in_dim: int, out_dim: int):
        C = _get_gnn_class(kind)
        if kind in ("GAT", "GATv2", "GRAPH_TRANSFORMER") and self.heads and self.heads > 1:
            per_head = max(out_dim // self.heads, 1)
            if kind == "GRAPH_TRANSFORMER":
                return C(in_dim, per_head, heads=self.heads, concat=True,
                         edge_dim=None if not self.use_edge_features else -1)
            else:
                return C(in_dim, per_head, heads=self.heads, concat=True,
                         edge_dim=None if not self.use_edge_features else -1)
        if kind == "RGCN":
            return C(in_dim, out_dim, num_relations=self.edge_types)
        return C(in_dim, out_dim)

    @property
    def required_batch_attributes(self) -> Set[str]:
        if self.use_edge_weight:
            return {"x", "edge_index", "edge_weight", "batch"}
        if self.use_edge_features:
            return {"x", "edge_index", "edge_attr", "batch"}
        return {"x", "edge_index", "batch"}

    def _check_pyg_batch(self, b: Batch):
        for k in self.required_batch_attributes:
            if not hasattr(b, k):
                raise ValueError(f"structures Batch missing '{k}'. Got: {list(b.keys()) if hasattr(b,'keys') else dir(b)}")

    def forward(self, protein_input: BatchProteinInput) -> BatchResidueEmbeddingOutput:
        b = protein_input.structures
        if b is None:
            raise ValueError("Expected `BatchProteinInput.structures` to be a PyG Batch; got None.")
        if not isinstance(b, Batch):
            raise TypeError(f"`structures` must be torch_geometric.data.Batch; got {type(b)}")
        self._check_pyg_batch(b)

        x = b.x
        layer_acts: List[torch.Tensor] = []
        # run stack and record per-layer activations (node embeddings for all graphs)
        for conv, act, drop in zip(self.convs, self.acts, self.drops):
            if self.use_edge_weight:
                x = conv(x, b.edge_index, b.edge_weight)
            elif self.use_edge_features:
                x = conv(x, b.edge_index, getattr(b, "edge_attr"))
            else:
                x = conv(x, b.edge_index)
            x = act(x)
            x = drop(x)
            layer_acts.append(x)

        # Unbatch to per-protein lists
        # per_layer_embs[i] = List[Tensor], one tensor per protein (L_i, d_i)
        per_layer_embs: List[List[torch.Tensor]] = [unbatch(h, b.batch) for h in layer_acts]

        # Transpose to per-protein, per-layer: List[List[Tensor]]
        # proteins_embs[p] = [h1_p, h2_p, ..., hL_p]
        num_proteins = len(per_layer_embs[0])
        proteins_embs: List[List[torch.Tensor]] = [
            [per_layer_embs[l][p] for l in range(len(per_layer_embs))]
            for p in range(num_proteins)
        ]

        # Optional concatenation (DeepFRI style)
        concat_per_protein: Optional[List[torch.Tensor]] = None
        if self.return_concat:
            concat_per_protein = [torch.cat(layers, dim=-1) for layers in proteins_embs]
            return BatchResidueEmbeddingOutput(
                embeddings=concat_per_protein,          # List[Tensor] (N_p, D_total)
                residue_indices=[None] * num_proteins,  # TODO: Missing because we use PyG Batch rather than ProteinBatcnh
                sources=[f"{self.source_tag}.concat"]   # single source
            )
        # Residue indices per protein (optional; here: None to keep it lightweight)
        residue_indices = [None] * num_proteins

        # Sources per layer; consumers can read & align if needed
        sources = [f"{self.source_tag}.layer{i+1}" for i in range(len(per_layer_embs))]

        # Package as BatchResidueEmbeddingOutput
        # embeddings: List[List[Tensor]] (per protein -> per layer),
        return BatchResidueEmbeddingOutput(
            embeddings=proteins_embs,                 # per-protein, per-layer
            residue_indices=residue_indices,
            sources=sources
        )

if __name__ == "__main__":
    # Simple test
    from torch_geometric.data import Data, Batch
    import torch

    # Create a simple graph batch with 2 graphs
    g1 = Data(x=torch.randn(3, 5), edge_index=torch.tensor([[0,1,2],[1,2,0]]), edge_weight=torch.tensor([1.0, 2.0, 3.0]), batch=torch.zeros(3, dtype=torch.long))
    g2 = Data(x=torch.randn(4, 5), edge_index=torch.tensor([[0,1,2,3],[1,2,3,0]]), edge_weight=torch.tensor([1.0, 2.0, 3.0, 4.0]), batch=torch.ones(4, dtype=torch.long))
    batch = Batch.from_data_list([g1, g2])

    protein_input = BatchProteinInput(
        protein_ids=["prot1", "prot2"],
        sequences=None,
        structures=batch,
        labels=torch.tensor([0, 1])
    )

    model = GNNModel(
        model_name="GAT",
        layer_types=["GAT", "GCN"],
        n_hid=[16, 16],
        activations=["relu", "relu"],
        dropout=0.1,
        edge_types=1,
        use_edge_weight=True,
        use_edge_features=False,
        heads=4
    )

    output = model(protein_input)
    print("Output embeddings shape:", output.embeddings.shape)  # Should be (7, 16) for 7 nodes total in batch  