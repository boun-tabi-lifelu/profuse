from __future__ import annotations
from typing import List, Literal
import torch
import torch.nn as nn
from dataclasses import dataclass
from torch_geometric.data import Batch
from profuse.data.features.structural.edge import compute_edges, compute_scalar_edge_features, compute_vector_edge_features
from profuse.data.features.structural.node import compute_scalar_node_features, compute_vector_node_features
from profuse.models.schema.inputs import BatchProteinInput

ScalarNodeFeature = Literal[
    "amino_acid_one_hot",
    "alpha",
    "kappa",
    "dihedrals",
    "sidechain_torsions",
    "sequence_positional_encoding",
]
VectorNodeFeature = Literal["orientation", "virtual_cb_vector"]
ScalarEdgeFeature = Literal["edge_distance", "sequence_distance"]
VectorEdgeFeature = Literal["edge_vectors", "pos_emb"]

# TODO: Consider supporting other representations
RepType = Literal["ca", "bb", "fa", "bb_sc", "ca_sc"]


@dataclass
class StructureConfig:
    representation: RepType = "ca"
    scalar_node_features: List[ScalarNodeFeature] = []
    vector_node_features: List[VectorNodeFeature] = []
    edge_types: List[str] = ()                 # e.g. ["seq_forward", "seq_backward", "knn_16", "eps_8.0"]
    scalar_edge_features: List[ScalarEdgeFeature] = []  # e.g. ["edge_distance","edge_type","sequence_distance","pos_emb"]
    vector_edge_features: List[VectorEdgeFeature] = []  # e.g. ["edge_vectors"]
    nan_to_num: bool = True


def _transform_representation(
    x: Batch, representation_type: RepType
) -> Batch:
    """
    Transform a batched structure into a different node representation.

    Uses/produces `coords` everywhere.

    - "ca": keep ca-only nodes (coords[:, 1, :])
    - "bb": explode each residue into backbone atoms (N, CA, C, O)
    - "fa": full atom graph (all 37 atom slots that are present)
    - "bb_sc": backbone + sidechain centroid
    - "ca_sc": CA + sidechain centroid
    """
    if representation_type == "ca":
        # From [L, 37, 3] → keep CA coordinate per residue into [L, 3]
        if x.coords.ndim == 3:
            x.coords = x.coords[:, 1, :]
        return x

    if representation_type in ["bb", "fa", "bb_sc", "ca_sc"]:
        raise NotImplementedError(f"{representation_type} not implemented")

    raise ValueError(
        f"Unsupported representation: {representation_type}. "
        f"Must be one of ['CA','BB','FA','BB_SC','CA_SC']."
    )


class StructureFeaturizer(nn.Module):
    def __init__(self, cfg: StructureConfig):
        super().__init__()
        self.cfg = cfg

    def forward(self, batch: BatchProteinInput) -> BatchProteinInput:
        if not batch.structures:
            return batch

        pyg = batch.structures   # ProteinBatch or torch_geometric Batch

        # Representation (CA / backbone / full-atom)
        pyg = _transform_representation(pyg, self.cfg.representation)

        # Scalar node features
        if self.cfg.scalar_node_features:
            scalar_nf = compute_scalar_node_features(pyg, list(self.cfg.scalar_node_features))
            if self.cfg.nan_to_num:
                scalar_nf = torch.nan_to_num(scalar_nf, nan=0.0, posinf=0.0, neginf=0.0)
            pyg.x = scalar_nf  # overwrite or you can concat with existing x

        # Vector node features
        if self.cfg.vector_node_features:
            # puts vectors into pyg.x_vector_attr
            pyg = compute_vector_node_features(pyg, list(self.cfg.vector_node_features))
            

        # Edges
        if self.cfg.edge_types:
            edge_index, edge_type_ids = compute_edges(pyg, list(self.cfg.edge_types))
            pyg.edge_index = edge_index
            pyg.edge_type = edge_type_ids
            pyg.num_relation = len(self.cfg.edge_types)

        # Scalar edge features
        if self.cfg.scalar_edge_features:
            pyg.edge_attr = compute_scalar_edge_features(pyg, list(self.cfg.scalar_edge_features))

        # Vector edge features
        if self.cfg.vector_edge_features:
            # puts vectors into pyg.edge_vector_attr
            pyg = compute_vector_edge_features(pyg, list(self.cfg.vector_edge_features))

        batch.structures = pyg
        return batch
