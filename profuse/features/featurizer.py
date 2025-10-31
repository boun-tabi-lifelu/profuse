from __future__ import annotations
from typing import List, Literal, Optional
import torch
import torch.nn as nn
from dataclasses import dataclass, field
from torch_geometric.data import Batch
from profuse.features.base import BaseFeaturizer
from profuse.features.sequence import amino_acid_one_hot, _sinusoidal_positional_encoding
from profuse.features.structural.edge import compute_edges, compute_scalar_edge_features, compute_vector_edge_features
from profuse.features.structural.node import compute_scalar_node_features, compute_vector_node_features
from profuse.features.structural.representation import _transform_representation, StrRepType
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


ModeType = Literal["sequence", "structure", "ppi", "both"]  # "both" = seq + structure fusion

@dataclass
class SequenceConfig:
    amino_acid_one_hot: bool = True
    use_positional_encoding: bool = False
    pos_emb_dim: int = 16  # only used if use_positional_encoding=True


@dataclass
class StructureConfig:
    representation: StrRepType = "ca"
    scalar_node_features: List[ScalarNodeFeature] = field(default_factory=list)
    vector_node_features: List[VectorNodeFeature] = field(default_factory=list)
    edge_types: List[str] = field(default_factory=list)                          # e.g. ["seq_forward", "seq_backward", "knn_16", "eps_8.0"]
    scalar_edge_features: List[ScalarEdgeFeature] = field(default_factory=list)  # e.g. ["edge_distance","edge_type","sequence_distance","pos_emb"]
    vector_edge_features: List[VectorEdgeFeature] = field(default_factory=list)  # e.g. ["edge_vectors"]
    nan_to_num: bool = True


@dataclass
class PPICfg:
    # expand as you add PPI features
    pass

@dataclass
class ProteinFeaturizerConfig:
    mode: ModeType = "structure"  # "sequence" | "structure" | "ppi" | "both"
    device: Optional[str] = None
    seq_cfg: Optional[SequenceConfig] = None
    str_cfg: Optional[StructureConfig] = None
    ppi_cfg: Optional[PPICfg] = None


class SequenceFeaturizer(BaseFeaturizer):
    def __init__(self, cfg: SequenceConfig):
        super().__init__()
        self.cfg = cfg

    # def _seq_features_per_protein(self, seq: str, device) -> torch.Tensor:
    #     aa = amino_acid_one_hot(seq).float().to(device)     # [L, A]
    #     if self.cfg.use_positional_encoding and self.cfg.pos_emb_dim > 0:
    #         pe = _sinusoidal_positional_encoding(len(seq), self.cfg.pos_emb_dim, device=device)  # [L, Dp]
    #         return torch.cat([aa, pe], dim=-1)  # [L, A+Dp]
    #     return aa  # [L, A]

    def forward(self, batch: BatchProteinInput) -> BatchProteinInput:
        if not batch.sequences:
            return batch
        device = None
        if batch.structures is not None and isinstance(batch.structures, Batch):
            device = batch.structures.x.device if hasattr(batch.structures, "x") else batch.structures.batch.device
        # store per-protein sequence features for possible fusion/downstream
        # seq_feats = [self._seq_features_per_protein(s, device=device) for s in batch.sequences]
        if self.cfg.amino_acid_one_hot: 
            seq_feats = amino_acid_one_hot(batch).float().to(device)

        batch.features = seq_feats
        return batch
    

class StructureFeaturizer(BaseFeaturizer):
    def __init__(self, cfg: StructureConfig):
        super().__init__()
        self.cfg = cfg

    def forward(self, batch: BatchProteinInput) -> BatchProteinInput:
        if batch.structures is None:
            return batch
        
        if batch.features is not None:
            # use precompused sequential features if available
            raise NotImplementedError("Using precomputed features is not yet implemented in StructureFeaturizer.")

        pyg = batch.structures   # ProteinBatch or torch_geometric Batch

        # Scalar node features
        if self.cfg.scalar_node_features:
            scalar_nf = compute_scalar_node_features(pyg, list(self.cfg.scalar_node_features))
            if self.cfg.nan_to_num:
                scalar_nf = torch.nan_to_num(scalar_nf, nan=0.0, posinf=0.0, neginf=0.0)
            pyg.x = scalar_nf  # overwrite or you can concat with existing x

         # Representation (CA / backbone / full-atom)
        pyg = _transform_representation(pyg, self.cfg.representation)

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

        batch.features = pyg
        return batch

class ProteinFeaturizer(BaseFeaturizer):
    def __init__(self, cfg: ProteinFeaturizerConfig):
        super().__init__()
        self.cfg = cfg
        if cfg.mode in ("sequence", "both") and cfg.seq_cfg is not None:
            self.seq_featurizer = SequenceFeaturizer(cfg.seq_cfg)
        else:
            self.seq_featurizer = None
        if cfg.mode in ("structure", "both") and cfg.str_cfg is not None:
            self.str_featurizer = StructureFeaturizer(cfg.str_cfg)
        else:
            self.str_featurizer = None

    def forward(self, batch: BatchProteinInput) -> BatchProteinInput:
        if self.seq_featurizer is not None:
            batch = self.seq_featurizer(batch)
        if self.str_featurizer is not None:
            batch = self.str_featurizer(batch)
        if self.cfg.device is not None:
            batch = batch.to(self.cfg.device)
        return batch
    

if __name__ == "__main__":

    from torch.utils.data import DataLoader
    from profuse.data.dataset_manager import ProteinDatasetManager
    from profuse.data.modules.structure_dataset import StructureDataset
    
    mgr = ProteinDatasetManager(
            source="data/benchmarks/PDBch",
            format="pdbch",
            aspect="MFO",
            dataset_name="pdbch",
            download_if_missing=True,
            transform_labels=True,
            num_classes=489,
            report_stats=True,
        )
    

    ds = StructureDataset(
        records=list(mgr.get_split_records("train")),
        device="cpu",
        raw_dir="data/benchmarks/PDBch/cif",
        processed_dir="data/benchmarks/PDBch/graphs",
        build_if_missing=True,
    )

    loader = DataLoader(ds, batch_size=4, shuffle=False, collate_fn=ds.collate_fn)
    batch = next(iter(loader))
    # Example usage
    cfg = ProteinFeaturizerConfig(
        mode="structure",
        str_cfg=StructureConfig(
            representation="ca",
            scalar_node_features=["amino_acid_one_hot", "dihedrals"],
            edge_types=["knn_16", "eps_8.0"],
            scalar_edge_features=["edge_distance", "sequence_distance"],
        )
    )
    featurizer = ProteinFeaturizer(cfg)

    featurized_batch = featurizer(batch)
    