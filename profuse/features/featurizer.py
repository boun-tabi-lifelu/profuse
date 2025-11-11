from __future__ import annotations
from typing import List, Literal, Optional
import torch
import torch.nn as nn
from pathlib import Path
from dataclasses import dataclass, field
from torch_geometric.data import Batch
from profuse.features.base import BaseFeaturizer
from profuse.features.sequence import amino_acid_one_hot, _sinusoidal_positional_encoding
from profuse.features.structural.edge import compute_edges, compute_scalar_edge_features, compute_vector_edge_features
from profuse.features.structural.node import compute_scalar_node_features, compute_vector_node_features
from profuse.features.structural.representation import _transform_representation, StrRepType
from profuse.models.schema.inputs import BatchProteinInput
from profuse.features.precomputed_store import (
    BaseEmbeddingStore,
    InMemoryEmbeddingStore,
    MemmapEmbeddingStore,
)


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
    max_seq_len: int = 1024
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
class PrecomputedEmbeddingConfig:
    enabled: bool = False
    feature_key: str = "hf"   # key in batch.features
    backend: Literal["in_memory", "memmap"] = "memmap"

    # HF dataset parameters (to build or load the store)
    hf_repo_id: Optional[str] = None
    hf_config_name: Optional[str] = None
    hf_split: str = "train"
    hf_cache_dir: Optional[str] = None

    # Local cache for memmap/index
    cache_dir: Optional[str] = None   # e.g. "cache/esm2_650m"
    base_name: str = "embeddings"     # embeddings.npy / embeddings_index.json
    overwrite: bool = False           # rebuild memmap if already exists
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
    precomputed_cfg: Optional[PrecomputedEmbeddingConfig] = None


class SequenceFeaturizer(BaseFeaturizer):
    def __init__(self, cfg: SequenceConfig, feature_key: str = "seq"):
        super().__init__()
        self.cfg = cfg
        self.feature_key = feature_key

    def forward(self, batch: BatchProteinInput) -> BatchProteinInput:
        if not batch.sequences:
            return batch

        device = None
        if batch.structures is not None and isinstance(batch.structures, Batch):
            device = batch.structures.x.device if hasattr(batch.structures, "x") else batch.structures.batch.device

        if self.cfg.amino_acid_one_hot:
            seq_feats = amino_acid_one_hot(batch, max_len=self.cfg.max_seq_len).float().to(device)
        else:
            return batch  # nothing to do

        if batch.features is None:
            batch.features = {}

        batch.features[self.feature_key] = seq_feats  # (something like total_residues, d)

        return batch

    

class StructureFeaturizer(BaseFeaturizer):
    def __init__(self, cfg: StructureConfig, feature_key: str = "struct"):
        super().__init__()
        self.cfg = cfg
        self.feature_key = feature_key

    def forward(self, batch: BatchProteinInput) -> BatchProteinInput:
        if batch.structures is None:
            return batch

        pyg = batch.structures

        # Scalar node features
        if self.cfg.scalar_node_features:
            scalar_nf = compute_scalar_node_features(pyg, list(self.cfg.scalar_node_features))
            if self.cfg.nan_to_num:
                scalar_nf = torch.nan_to_num(scalar_nf, nan=0.0, posinf=0.0, neginf=0.0)
            pyg.x = scalar_nf

        pyg = _transform_representation(pyg, self.cfg.representation)

        # Vector node features
        if self.cfg.vector_node_features:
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
            pyg = compute_vector_edge_features(pyg, list(self.cfg.vector_edge_features))

        if batch.features is None:
            batch.features = {}

        batch.features[self.feature_key] = pyg  # PyG Batch

        return batch
    

class PrecomputedEmbeddingFeaturizer(BaseFeaturizer):
    """
    Featurizer that attaches precomputed protein-level embeddings
    from an EmbeddingStore into batch.features[feature_key].

    It does *not* modify sequences/structures; it only adds a (B, d) tensor.
    """

    def __init__(self, cfg: PrecomputedEmbeddingConfig):
        super().__init__()
        self.cfg = cfg
        self.feature_key = cfg.feature_key
        self.store: BaseEmbeddingStore = self._init_store(cfg)

    def _init_store(self, cfg: PrecomputedEmbeddingConfig) -> BaseEmbeddingStore:
        # Sanity checks
        if cfg.backend not in ("in_memory", "memmap"):
            raise ValueError(f"Unknown precomputed backend: {cfg.backend}")

        if cfg.backend == "in_memory":
            # simplest: read directly from HF into RAM, optionally filtered
            if cfg.hf_repo_id is None:
                raise ValueError("hf_repo_id must be set for in_memory backend")
            return InMemoryEmbeddingStore.from_hf_dataset(
                hf_repo_id=cfg.hf_repo_id,
                hf_config_name=cfg.hf_config_name,
                hf_split=cfg.hf_split,
                hf_cache_dir=cfg.hf_cache_dir,
                filter_ids=None,
            )

        else:  # "memmap"
            if cfg.cache_dir is None:
                raise ValueError(
                    "cache_dir must be set for memmap backend "
                    "(where embeddings.npy + index.json will live)."
                )
            cache_dir = Path(cfg.cache_dir)
            try:
                # Try to reuse existing memmap/index
                store = MemmapEmbeddingStore.load_existing(
                    out_dir=cache_dir,
                    base_name=cfg.base_name,
                )
            except FileNotFoundError:
                if cfg.hf_repo_id is None:
                    raise ValueError(
                        "hf_repo_id must be set to build memmap from HF dataset"
                    )
                store = MemmapEmbeddingStore.build_from_hf_dataset(
                    hf_repo_id=cfg.hf_repo_id,
                    hf_config_name=cfg.hf_config_name,
                    hf_split=cfg.hf_split,
                    out_dir=cache_dir,
                    base_name=cfg.base_name,
                    hf_cache_dir=cfg.hf_cache_dir,
                    filter_ids=None,   # load all in the HF dataset
                    overwrite=cfg.overwrite,
                )
            return store

    def forward(self, batch: BatchProteinInput) -> BatchProteinInput:
        if batch.protein_ids is None:
            # nothing to do
            return batch

        if batch.features is None:
            batch.features = {}

        if self.feature_key in batch.features:
            # avoid silent overwrite
            raise ValueError(
                f"PrecomputedEmbeddingFeaturizer: features['{self.feature_key}'] "
                f"already exists in batch.features"
            )

        # Get (B, d) embeddings on CPU and move to same device as labels or struct
        embs = self.store.get_batch(batch.protein_ids)  # (B, d) on CPU
        # pick a/device: prefer structure device, then labels device, else keep CPU
        device = None
        if batch.structures is not None and isinstance(batch.structures, Batch):
            device = batch.structures.x.device if hasattr(batch.structures, "x") else batch.structures.batch.device
        elif batch.labels is not None:
            device = batch.labels.device

        if device is not None:
            embs = embs.to(device)

        batch.features[self.feature_key] = embs  # (B, d)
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
        if cfg.precomputed_cfg is not None and cfg.precomputed_cfg.enabled:
            self.precomputed_featurizer = PrecomputedEmbeddingFeaturizer(cfg.precomputed_cfg)
        else:
            self.precomputed_featurizer = None

    def forward(self, batch: BatchProteinInput) -> BatchProteinInput:
        if self.seq_featurizer is not None:
            batch = self.seq_featurizer(batch)
        if self.str_featurizer is not None:
            batch = self.str_featurizer(batch)
        if self.precomputed_featurizer is not None:
            batch = self.precomputed_featurizer(batch)

        if self.cfg.device is not None:
            if isinstance(batch.features, dict):
                for key in batch.features:
                    batch.features[key] = batch.features[key].to(self.cfg.device)
            else: 
                batch.features = batch.features.to(self.cfg.device)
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
    
