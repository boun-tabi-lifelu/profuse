from pathlib import Path
from typing import Dict, List, Optional, Union, Literal
import logging
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data
from profuse.data.structural_utils import protein_to_pyg
from profuse.data.dataset import ProteinRecord, StructureInfo
from profuse.models.schema.inputs import BatchProteinInput
from profuse.features.sequence import amino_acid_one_hot
from torch_geometric.data import Batch, Data

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)

# reuse your types
OntologyAspect = Literal["MFO", "BPO", "CCO"]
StructureSource = Literal["pdb", "afdb"]

def _infer_graph_name(si: "StructureInfo") -> str:
    """Infer a graph name from StructureInfo."""
    if si.source == "pdb":
        name = f"{si.structure_id.lower()}"
        if si.chain and si.chain != "all":
            name += f"_{si.chain}"
        return name
    elif si.source == "afdb":
        name = f"{si.structure_id}"
        # TODO: handle model versions
        return name
    else:
        raise ValueError(f"Unknown structure source: {si.source}")

def _find_raw_file(si: "StructureInfo", raw_dir: Optional[Path]) -> Optional[Path]:
    if si.path:
        p = Path(si.path)
        if p.suffix in {".cif", ".pdb"} or p.suffixes[-2:] in [[".cif", ".gz"], [".pdb", ".gz"]]:
            if p.exists():
                return p
    if not raw_dir:
        return None
        
    name = _infer_graph_name(si)
    
    candidates = [
        raw_dir / f"{name}.pdb",
        raw_dir / f"{name}.pdb.gz",
        raw_dir / f"{name}.cif",
        raw_dir / f"{name}.cif.gz",
    ]
    
    # Fallback for full PDB models downloaded from RCSB
    if si.source == "pdb":
        candidates.extend([
            raw_dir / f"{si.structure_id.lower()}.cif.gz",
            raw_dir / f"{si.structure_id.lower()}.cif",
            raw_dir / f"{si.structure_id.lower()}.pdb.gz",
            raw_dir / f"{si.structure_id.lower()}.pdb",
        ])
        
    return next((c for c in candidates if c.exists()), None)


def pyg_to_batch_input(
    graphs: List[Data],
    device: Optional[str] = None,
    #follow_batch: Optional[list[str]] = None,
    exclude_keys: Optional[list[str]] = ["hetatms"],
    ) -> BatchProteinInput:

    pyg_batch = Batch.from_data_list(
        graphs,
        # follow_batch=follow_batch,  # Lightning < 1.6
        exclude_keys=exclude_keys,  # Lightning < 1.6
    )


    # Collect protein IDs (try .id, fallback)
    protein_ids = []
    protein_sequences = []
    for i, g in enumerate(graphs):
        pid = getattr(g, "id", None) or getattr(g, "uid", None) or f"graph_{i}"
        protein_ids.append(pid)
        # Try to get sequence from graph; if not present, use empty string
        seq = getattr(g, "sequence", None) or getattr(g, "seq", None) or ""
        protein_sequences.append(seq)

    # Extract labels from individual graphs BEFORE Batch.from_data_list,
    # which concatenates graph_y along dim=0 (flat [B*C] instead of [B, C]).
    ys = []
    for g in graphs:
        y = getattr(g, "graph_y", None)
        if y is None:
            y = getattr(g, "y", None)
        if y is None:
            y = []
        ys.append(y)
    labels = torch.stack(ys, dim=0) if isinstance(ys[0], torch.Tensor) else torch.tensor(ys, dtype=torch.float32)

    # Move to device if requested
    if device is not None:
        pyg_batch = pyg_batch.to(device)
        labels = labels.to(device)

    # Wrap as BatchProteinInput (structures holds the PyG Batch)
    return BatchProteinInput(
        protein_ids=protein_ids,
        sequences=protein_sequences,
        structures=pyg_batch,   
        labels=labels,
    )

class StructureDataset(Dataset):
    """PyG-ready dataset from ProteinRecord list."""
    def __init__(
        self,
        records: List["ProteinRecord"],
        device: str = "cpu",
        raw_dir: Optional[Union[str, Path]] = None,       # where raw .cif/.pdb live (PDB/AFDB)
        processed_dir: Optional[Union[str, Path]] = None, # where .pt graphs live
        strict_paths: bool = True,                        # strict path resolution
        build_if_missing: bool = True,                    # build PyG graphs if .pt missing
        keep_insertions: bool = True,                     # whether to keep insertion codes in residue numbering
        store_het: bool = False,                          # whether to include HETATM residues in the graph
        max_sequence_length: Optional[int] = 1022,        # ESM-1b residue limit; None disables truncation
    ):
        """Dataset that loads structure graphs as PyG Data objects.

        Args:
            records: List of ProteinRecord objects.
            device: Device to load graphs onto.
            raw_dir: Directory containing raw structure files (.cif/.pdb).
            processed_dir: Directory containing processed graph files (.pt).
            build_if_missing: Whether to build graphs from raw files if .pt missing.
            keep_insertions: Whether to keep insertion codes in residue numbering.
            store_het: Whether to store HETATM residues in the graph.
            max_sequence_length: Maximum number of residues retained while
                building a graph. Defaults to the ESM-1b limit of 1022. Set to
                None to disable truncation.
        """

        self.records = records
        # Normalize device: "auto" and None are not valid torch device strings
        self.device = device if device and device != "auto" else "cpu"
        self.raw_dir = Path(raw_dir) if raw_dir else None
        self.processed_dir = Path(processed_dir) if processed_dir else None
        if self.processed_dir:
            self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.strict_paths = strict_paths
        self.build_if_missing = build_if_missing
        self.keep_insertions = keep_insertions
        self.store_het = store_het
        if max_sequence_length is not None and max_sequence_length <= 0:
            raise ValueError("max_sequence_length must be positive or None.")
        self.max_sequence_length = max_sequence_length

        if self.build_if_missing:
            if self.raw_dir is None or self.processed_dir is None:
                raise ValueError(
                    "build_if_missing=True requires both raw_dir and processed_dir."
                )
            if not self.raw_dir.exists() or not self.raw_dir.is_dir():
                raise FileNotFoundError(
                    f"raw_dir does not exist or is not a directory: {self.raw_dir}"
                )
            self.processed_dir.mkdir(parents=True, exist_ok=True)
        else:
            # building disabled: processed_dir is optional, but if provided, ensure it exists
            if self.processed_dir is not None:
                self.processed_dir.mkdir(parents=True, exist_ok=True)

        self.missing_labels = []
        
    def __len__(self):
        return len(self.records)

    def _get_cache_name(self, si: "StructureInfo") -> str:
        """Get deterministic cache name based on strictness."""
        if self.strict_paths:
            if getattr(si, "file_key", None):
                return si.file_key
            if si.path:
                return Path(si.path).stem
        # Fallback if strict mode somehow has no path or file_key
        return _infer_graph_name(si)

    def _require_raw(self, si: "StructureInfo", uid: str) -> Path:
        if not si.path:
            raise FileNotFoundError(
                f"Cannot build graph: missing structure file.\n"
                f"uid={uid} structure_id={si.structure_id} chain={si.chain}\n"
                f"expected path={si.path}\n"
                f"Fix: set StructureInfo.path in the dataset loader or run the prep step that canonicalizes raw files."
            )
        p = Path(si.path)
        if not p.exists():
            raise FileNotFoundError(
                f"Cannot build graph: missing structure file.\n"
                f"uid={uid} structure_id={si.structure_id} chain={si.chain}\n"
                f"expected path={si.path} (NOT FOUND)\n"
                f"Fix: set StructureInfo.path in the dataset loader or run the prep step that canonicalizes raw files."
            )
        return p

    def _build_graph(self, si: "StructureInfo", uid: str) -> Optional[Path]:
        # print(f"Attempting to build graph for {si.structure_id} (chain={si.chain})...")
        # print(f"build_if_missing={self.build_if_missing}, raw_dir={self.raw_dir}, processed_dir={self.processed_dir}")
        if not self.build_if_missing:
            return None
        if self.raw_dir is None or self.processed_dir is None:
            # should not happen due to __init__ validation, but keep defensive
            return None

        # If the record already points to an existing structure file, mention it (optional)
        # if si.path and Path(si.path).exists():
        #     logger.info(
        #         f"Graph .pt missing for {si.structure_id} (chain={si.chain}) "
        #         f"but a structure file exists at {si.path}; will try building from raw_dir."
        #     )


        if self.strict_paths:
            raw = self._require_raw(si, uid)
        else:
            raw = _find_raw_file(si, self.raw_dir)
            if raw is None: 
                if si.path and Path(si.path).exists():
                    raw = Path(si.path)
                else:
                    logger.warning(f"[SKIP] No raw structure file found for {si.structure_id} (chain={si.chain}) in {self.raw_dir}, and no valid path in StructureInfo. Cannot build graph.")
                    return None

        chain = si.chain if si.chain else ("all" if si.source == "pdb" else "all")

        try:
            g = protein_to_pyg(
                path=str(raw),
                pdb_code=si.structure_id.split("_")[0].lower() if si.source == "pdb" else si.structure_id,
                chain_selection=chain,
                keep_insertions=self.keep_insertions,
                store_het=self.store_het,
                max_sequence_length=self.max_sequence_length,
            )
        except TypeError as e:
            logger.warning(f"[SKIP] protein_to_pyg failed for {si.structure_id} ({raw}): {e}")
            return None
        except Exception as e:
            logger.warning(f"[SKIP] Unexpected build error for {si.structure_id} ({raw}): {e}")
            return None

        # The cache is keyed by structure only and shared across aspects/label spaces, so it
        # stores no labels; __getitem__ attaches the record's labels on load.
        cache_name = self._get_cache_name(si)
        out = self.processed_dir / f"{cache_name}.pt"
        g.id = cache_name 
        torch.save(g, out)
        return out


    def _batch_format(self, x: Data) -> Data:
        """Minimal preprocessing of a raw Graphein graph.

        The heavy lifting (edge construction, node features, representation
        transform) is done by the StructureFeaturizer during model forward.
        This method only ensures dtype compatibility.
        """

        if hasattr(x, "residue_type") and isinstance(x.residue_type, torch.Tensor):
            N = x.residue_type.size(0)
        elif hasattr(x, "chains") and isinstance(x.chains, torch.Tensor):
            N = x.chains.size(0)
        elif hasattr(x, "coords") and isinstance(x.coords, torch.Tensor):
            N = x.coords.size(0)
        else:
            raise ValueError("Cannot infer num_nodes (no residue_type/chains/coords).")

        x.num_nodes = int(N)

        # TODO: this will be removed when graph construction is fixed to produce consistent schema. For now, we just want to ensure that all graphs have the same keys for batching.
        if not hasattr(x, "hetatms"):
            x.hetatms = None 

        # already (N, 3)
        # Ensure edge_index is int64 if already present
        if hasattr(x, "edge_index") and x.edge_index is not None:
            x.edge_index = x.edge_index.long()
        return x
    
    def __getitem__(self, idx):
        r = self.records[idx]
        s_id = r.structures[r.preferred_structure_id] if r.preferred_structure_id else next(iter(r.structures.values()))

        # prefer preprocessed .pt if available
        cache_name = self._get_cache_name(s_id)
        gpath = None
        
        # Check explicit path
        if s_id.path:
            p = Path(s_id.path)
            if p.suffix == ".pt" and p.exists():
                gpath = p
                
        # Check cached path if not found
        if gpath is None and self.processed_dir:
            cand = self.processed_dir / f"{cache_name}.pt"
            if cand.exists():
                gpath = cand

        if gpath is None:
            gpath = self._build_graph(s_id, r.uid)

        if gpath is None or not gpath.exists():

            # return Data(graph_y=0)  # empty graph
            raise FileNotFoundError(
                f"Graph not found and could not be built for uid={r.uid} "
                f"(structure_id={s_id})"
                f"Provide StructureInfo.path/processed_dir or set build_if_missing=True with raw_dir."
            )

        g: Data = torch.load(gpath, weights_only=False, map_location="cpu")
        g.id = r.uid
        # Labels always come from the record. Graphs cached before the cache became label-free
        # may still carry the graph_y of whichever aspect/label space built them (e.g. MFO
        # graphs reused for BPO/CCO), so drop it first.
        if hasattr(g, "graph_y"):
            del g.graph_y
        # make labels optional
        if r.labels is not None:
            assert sum(r.labels) >= 0, f"Invalid labels for uid={r.uid} (structure_id={s_id}): {r.labels}"
            g.graph_y = torch.as_tensor(r.labels, dtype=torch.float32)
        return self._batch_format(g)

    def collate_fn(self, batch: List[Data], ) ->  BatchProteinInput:
        return pyg_to_batch_input(batch)


# if __name__ == "__main__":
#     # simple test
#     from profuse.data.io import load_pdbch
#     dataset = load_pdbch("data/benchmarks/PDBch")

#     ds = StructureDataset(
#         records=list(dataset.records.values()),
#         device="cpu",
#         raw_dir="data/benchmarks/PDBch/cif",
#         processed_dir="data/benchmarks/PDBch/graphs",
#         build_if_missing=True,
#     )
#     print(f"Dataset size: {len(ds)}")
#     for i in range(min(30, len(ds))):
#         g = ds[i]
#         print(f"Graph {i}: {g}")
