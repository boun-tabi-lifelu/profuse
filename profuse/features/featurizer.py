from __future__ import annotations
from typing import List, Literal, Optional, Sequence, Union
import torch
import torch.nn as nn
import logging
from torch.nn.utils.rnn import pad_sequence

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
)

from profuse.features.precomputed_config import (   
    PrecomputedEmbeddingConfig
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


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



@dataclass(frozen=True)
class _ResolvedSource:
    """
    Resolved, runtime version of a PrecomputedEmbeddingConfig.
    """
    name: str              # for error messages; we use feature_key
    feature_key: str
    level: str             # "protein" | "residue"
    store: BaseEmbeddingStore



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
    precomputed_cfg: Optional[Union[PrecomputedEmbeddingConfig, List[PrecomputedEmbeddingConfig]]] = None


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
    Attach one or more precomputed embedding sources to `batch.features`.

    Each source is defined by a `PrecomputedEmbeddingConfig` and resolved to
    a `_ResolvedSource` at construction time.

    Duplicate ``feature_key`` handling
    -----------------------------------
    - At **init**: if multiple configs share the same ``feature_key``, the
      *last* config wins (overwrite semantics) and a warning is logged.
    - At **forward**: if ``batch.features`` already contains a key, that
      source is **skipped** (trusted as upstream data) and a warning is
      emitted *once* per key per featurizer lifetime.  Remaining sources
      are still processed — the featurizer does **not** short-circuit.
    """

    def __init__(
        self,
        cfg: Union[PrecomputedEmbeddingConfig, Sequence[PrecomputedEmbeddingConfig]],
    ) -> None:
        super().__init__()

        # Normalize to list
        cfgs: List[PrecomputedEmbeddingConfig]
        if isinstance(cfg, PrecomputedEmbeddingConfig):
            cfgs = [cfg]
        else:
            cfgs = list(cfg)

        if not cfgs:
            raise ValueError("PrecomputedEmbeddingFeaturizer: got empty config list.")

        self._sources: List[_ResolvedSource] = []
        for c in cfgs:
            store = c.build_store()
            self._sources.append(
                _ResolvedSource(
                    name=c.feature_key,
                    feature_key=c.feature_key,
                    level=c.level,
                    store=store,
                )
            )

        # Deduplicate: keep last occurrence of each feature_key
        keys = [s.feature_key for s in self._sources]
        if len(keys) != len(set(keys)):
            dups = {k for k in keys if keys.count(k) > 1}
            for k in sorted(dups):
                logger.warning(
                    "PrecomputedEmbeddingFeaturizer: duplicate feature_key '%s' — "
                    "keeping last source, earlier ones will be overwritten.", k
                )
            seen: dict[str, _ResolvedSource] = {}
            for s in self._sources:
                seen[s.feature_key] = s
            self._sources = list(seen.values())

        # Track keys for which we've already warned (warn-once guard)
        self._warned_existing_keys: set = set()

    # ------------------------------------------------------------------ #
    # Forward
    # ------------------------------------------------------------------ #
    def forward(self, batch: BatchProteinInput) -> BatchProteinInput:
        if batch.protein_ids is None:
            return batch

        if batch.features is None:
            batch.features = {}

        device = self._infer_device(batch)
        ids = batch.protein_ids

        for src in self._sources:
            fk = src.feature_key

            # If feature already present, trust the upstream DataModule and
            # skip — but warn once so users notice potential mismatches.
            if fk in batch.features:
                if fk not in self._warned_existing_keys:
                    logger.warning(
                        "PrecomputedEmbeddingFeaturizer: features['%s'] already "
                        "present; skipping reload (using upstream DataModule "
                        "value).  If this is unexpected, check that your "
                        "DataModule and featuriser don't both populate '%s'.",
                        fk, fk,
                    )
                    self._warned_existing_keys.add(fk)
                continue  # process remaining sources — do NOT short-circuit

            embs = src.store.get_batch(ids)

            if src.level == "protein":
                # Expect Tensor[B, D]
                if not isinstance(embs, torch.Tensor):
                    raise TypeError(
                        f"Source '{src.name}' (feature_key='{fk}', level='protein') "
                        f"expected Tensor[B, D], got {type(embs)}."
                    )
                if embs.size(0) != len(ids):
                    raise ValueError(
                        f"Source '{src.name}' (feature_key='{fk}', level='protein') "
                        f"returned {embs.size(0)} rows for {len(ids)} ids."
                    )
                if device is not None:
                    embs = embs.to(device)
                batch.features[fk] = embs

            elif src.level == "residue":
                # Expect List[Tensor[L_i, D]]
                if isinstance(embs, torch.Tensor):
                    raise TypeError(
                        f"Source '{src.name}' (feature_key='{fk}', level='residue') "
                        f"expected List[Tensor[L_i, D]], got Tensor with shape={tuple(embs.shape)}."
                    )
                if len(embs) != len(ids):
                    raise ValueError(
                        f"Source '{src.name}' (feature_key='{fk}', level='residue') "
                        f"returned {len(embs)} embeddings for {len(ids)} ids."
                    )
                
                # pad + lengths ---
                lengths = torch.tensor(
                    [t.size(0) for t in embs],
                    dtype=torch.long,
                )

                # [B, L_max, D], batch_first=True
                padded = pad_sequence(embs, batch_first=True)
                if device is not None:
                    padded = padded.to(device)
                    lengths = lengths.to(device)

                batch.features[fk] = padded           # Tensor[B, L_max, D]
                batch.lengths = lengths               # Tensor[B]

            else:
                raise ValueError(
                    f"PrecomputedEmbeddingFeaturizer: unknown level='{src.level}' "
                    f"for source name='{src.name}', feature_key='{fk}'."
                )

        return batch

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _infer_device(batch: BatchProteinInput) -> Optional[torch.device]:
        """
        Heuristic to pick a target device:

          1. PyG Batch (structures.x or .batch),
          2. labels tensor,
          3. otherwise None (leave on CPU).
        """
        # 1) Graph structures
        if batch.structures is not None and isinstance(batch.structures, Batch):
            if getattr(batch.structures, "x", None) is not None:
                return batch.structures.x.device
            if hasattr(batch.structures, "batch"):
                return batch.structures.batch.device

        # 2) Labels
        if isinstance(batch.labels, torch.Tensor):
            return batch.labels.device

        return None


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
        if cfg.precomputed_cfg is not None:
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
    
