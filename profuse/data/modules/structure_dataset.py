from pathlib import Path
from typing import Dict, List, Optional, Union, Literal
import logging
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data
from graphein.protein.tensor.io import protein_to_pyg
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


def _find_existing_pt(si: "StructureInfo", processed_dir: Optional[Path]) -> Optional[Path]:
    # explicit path on the structure info
    if si.path:
        p = Path(si.path)
        if p.suffix == ".pt" and p.exists():
            return p
    # processed_dir/<name>.pt
    if processed_dir:
        cand = processed_dir / f"{_infer_graph_name(si)}.pt"
        if cand.exists():
            return cand
    return None

def _find_raw_file(si: "StructureInfo", raw_dir: Optional[Path]) -> Optional[Path]:
    if si.path:
        p = Path(si.path)
        if p.suffix in {".cif", ".pdb"} or p.suffixes[-2:] in [[".cif", ".gz"], [".pdb", ".gz"]]:
            if p.exists():
                return p
    if not raw_dir:
        return None
    stem = si.structure_id.split("_")[0].lower() if si.source == "pdb" else si.structure_id
    logger.info(f"Looking for raw files for {stem} in {raw_dir}")
    candidates = []
    if si.source == "pdb":
        # Chain-specific file names (e.g. "1a0h_A.pdb")
        chain_stem = f"{stem}_{si.chain}" if si.chain else None
        if chain_stem:
            candidates += [
                raw_dir / f"{chain_stem}.pdb",
                raw_dir / f"{chain_stem}.pdb.gz",
                raw_dir / f"{chain_stem}.cif",
                raw_dir / f"{chain_stem}.cif.gz",
            ]
        # Whole-structure file names (e.g. "1a0h.cif" from RCSB)
        candidates += [
            raw_dir / f"{stem}.cif.gz",
            raw_dir / f"{stem}.cif",
            raw_dir / f"{stem}.pdb.gz",
            raw_dir / f"{stem}.pdb",
        ]
        # Check static candidates first
        result = next((c for c in candidates if c.exists()), None)
        if result:
            return result
        # Glob fallback: Zenodo PDBch naming "{PDB}-{CHAIN}_*.pdb" in subdirs
        if si.chain:
            glob_pattern = f"{stem.upper()}-{si.chain}_*.pdb"
            matches = list(raw_dir.rglob(glob_pattern))
            if matches:
                return matches[0]
        return None
    else:  # afdb
        # TODO: implement AFDB file finding more robustly
        candidates = [
            raw_dir / f"{stem}.cif.gz",
            raw_dir / f"{stem}.cif",
            # permissive AFDB naming
            raw_dir / f"{stem}-model_v6.cif.gz",
            raw_dir / f"{stem}-model_v6.cif",
        ]
        return next((c for c in candidates if c.exists()), None)


def pyg_to_batch_input(
    graphs: List[Data],
    device: Optional[str] = None,
    #follow_batch: Optional[list[str]] = None,
    #exclude_keys: Optional[list[str]] = None,
    ) -> BatchProteinInput:
    # Build a PyG Batch (supports follow_batch/exclude_keys in PyG >= 2.3)
    # print(graphs[0])
    pyg_batch = Batch.from_data_list(
        graphs,
        # follow_batch=follow_batch,  # Lightning < 1.6
        # exclude_keys=exclude_keys,  # Lightning < 1.6
    )

    # Collect protein IDs (try .id, fallback)
    protein_ids = []
    for i, g in enumerate(graphs):
        pid = getattr(g, "id", None) or getattr(g, "uid", None) or f"graph_{i}"
        protein_ids.append(pid)

    # Labels: prefer per-graph 'graph_y'; otherwise stack from each item
    if hasattr(pyg_batch, "graph_y"):
        labels = pyg_batch.graph_y
    else:
        ys = []
        for g in graphs:
            y = getattr(g, "graph_y", None)
            if y is None:
                y = getattr(g, "y", None)
            if y is None:
                raise ValueError("Structure graph missing labels: set `graph_y` (or `y`).")
            ys.append(y)
        labels = torch.stack(ys, dim=0) if isinstance(ys[0], torch.Tensor) else torch.tensor(ys, dtype=torch.float32)

    # Move to device if requested
    if device is not None:
        pyg_batch = pyg_batch.to(device)
        labels = labels.to(device)

    # Wrap as BatchProteinInput (structures holds the PyG Batch)
    return BatchProteinInput(
        protein_ids=protein_ids,
        sequences=None,
        structures=pyg_batch,   # <— single batched graph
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
        build_if_missing: bool = False,                   # build PyG graphs if .pt missing
        keep_insertions: bool = True,
        store_het: bool = True,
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
        """

        self.records = records
        # Normalize device: "auto" and None are not valid torch device strings
        self.device = device if device and device != "auto" else "cpu"
        self.raw_dir = Path(raw_dir) if raw_dir else None
        self.processed_dir = Path(processed_dir) if processed_dir else None
        if self.processed_dir:
            self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.build_if_missing = build_if_missing
        self.keep_insertions = keep_insertions
        self.store_het = store_het

    def __len__(self):
        return len(self.records)

    def _build_graph(self, si: "StructureInfo", labels: Optional[List[int]]) -> Optional[Path]:
        if not self.build_if_missing or not self.raw_dir or not self.processed_dir:
            return None
        raw = _find_raw_file(si, self.raw_dir)
        logger.info(f"Found raw file for {si.structure_id}: {raw}")
        logger.info(f"Building graph for {si.structure_id} from raw file: {raw}")
        if raw is None:
            return None
        chain = si.chain if si.chain else ("all" if si.source == "pdb" else "all")
        g = protein_to_pyg(
            path=str(raw),
            pdb_code=si.structure_id.split("_")[0].lower() if si.source == "pdb" else si.structure_id,
            chain_selection=chain,
            keep_insertions=self.keep_insertions,
            store_het=self.store_het,
        )
        # labels
        if labels is not None:
            g.graph_y = torch.as_tensor(labels, dtype=torch.float32)
        out = self.processed_dir / f"{_infer_graph_name(si)}.pt"
        g.id = out.stem if chain == 'all' else out.stem + '_' + chain
        torch.save(g, out)
        return out

    def _batch_format(self, x: Data) -> Data:
        """Prepare a raw Graphein graph for GNN consumption.

        Sets:
          - x.x = amino-acid one-hot encoding  (N, 23)
          - x.edge_weight from Cα distances    (E,)   if coords available
          - x.seq_pos = sequence position      (N, 1)
        """
        print(x)
        print(x.x)
        print(x.edge_index)
        print(x.edge_index.shape)
        print(x.residue_type)
        # Ensure edge_index is int64 (required by PyG MessagePassing)
        if hasattr(x, "edge_index") and x.edge_index is not None:
            x.edge_index = x.edge_index.long()

        # Node features: amino-acid one-hot  (N, 23)
        x.amino_acid_one_hot = amino_acid_one_hot(x)
        x.x = x.amino_acid_one_hot  # GNNEncoder reads b.x

        # Edge weights: Euclidean distance between Cα atoms
        if hasattr(x, "coords") and x.coords is not None and hasattr(x, "edge_index") and x.edge_index is not None:
            coords = x.coords
            ca_coords = None
            if coords.ndim == 3 and coords.shape[1] > 1:
                ca_coords = coords[:, 1, :]  # Cα is index 1 in graphein (N, CA, C, O)
            elif coords.ndim == 2 and coords.shape[1] == 3:
                ca_coords = coords  # CA-only: already (N, 3)
            if ca_coords is not None:
                src, dst = x.edge_index
                dists = torch.norm(ca_coords[src] - ca_coords[dst], dim=-1)
                x.edge_weight = dists

        x.seq_pos = torch.arange(x.amino_acid_one_hot.shape[0]).unsqueeze(-1)
        return x
    
    def __getitem__(self, idx):
        r = self.records[idx]
        s_id = r.structures[r.preferred_structure_id] if r.preferred_structure_id else next(iter(r.structures.values()))

        # prefer preprocessed .pt if available
        gpath = _find_existing_pt(s_id, self.processed_dir)
        if gpath is None:
            gpath = self._build_graph(s_id, r.labels)

        if gpath is None or not gpath.exists():

            # return Data(graph_y=0)  # empty graph
            raise FileNotFoundError(
                f"Graph not found and could not be built for uid={r.uid} "
                f"(structure_id={s_id})"
                f"Provide StructureInfo.path/processed_dir or set build_if_missing=True with raw_dir."
            )

        g: Data = torch.load(gpath, weights_only=False, map_location=self.device)
        # make labels optional
        if r.labels is not None:
            assert r.labels is not None and sum(r.labels) >= 0, f"Invalid labels for uid={r.uid} (structure_id={s_id}): {r.labels}"
            if (not hasattr(g, "graph_y")) and (r.labels is not None):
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