"""
profuse.features.structure.edges

Edge construction utilities for protein structure graphs.
- Spatial edges from coordinates (`coords`).
- Sequence edges with proper batch & chain boundary handling.

Utilities for computing scalar and vector edge features on protein graphs.

Assumptions:
- Node coordinates live in `x.coords` with shape [N, 3].
- Edges live in `x.edge_index` with shape [2, E].
- Optional:
  - Node features in `x.x` ([N, F])
  - Edge type ids in `x.edge_type` ([E] or [E, 1])
  - Chain ids in `x.chains` ([N]) if needed upstream

Adapted from 
https://github.com/a-r-j/ProteinWorkshop/blob/main/proteinworkshop/features/edges.py
https://github.com/a-r-j/ProteinWorkshop/blob/main/proteinworkshop/features/edge_features.py
"""


from __future__ import annotations

from typing import List, Literal, Optional, Sequence, Tuple, Union
import numpy as np

import torch
from torch_geometric.data import Batch, Data
from torch_geometric.nn import knn_graph, radius_graph
from graphein.protein.tensor.types import CoordTensor, EdgeTensor  
from profuse.data.features.structural.node import _normalize

EDGE_FEATURES: List[str] = [
    "edge_distance",
    "node_features",
    "edge_type",
    "sequence_distance",
    "pos_emb",
]

def _require_coords(x: Union[Data, Batch]) -> CoordTensor:
    if not hasattr(x, "coords"):
        raise ValueError("Input graph is missing `coords` (expected shape [N, 3]).")
    return x.coords

def _require_edge_index(x: Union[Data, Batch]) -> EdgeTensor:
    if not hasattr(x, "edge_index"):
        raise ValueError("Graph is missing `edge_index` (expected shape [2, E]).")
    return x.edge_index

def _get_batch_vec(x: Union[Data, Batch]) -> Optional[torch.Tensor]:
    return getattr(x, "batch", None) if isinstance(x, Batch) else None

def _parse_knn(spec: str) -> int:
    # "knn_16" -> 16
    try:
        return int(spec.split("_", 1)[1])
    except Exception:
        raise ValueError(f"Malformed KNN spec '{spec}'. Expected 'knn_<k>'.")

def _parse_eps(spec: str) -> float:
    # "eps_8.0" -> 8.0
    try:
        return float(spec.split("_", 1)[1])
    except Exception:
        raise ValueError(f"Malformed EPS spec '{spec}'. Expected 'eps_<radius>'.")

def compute_edges(
    x: Union[Data, Batch],
    edge_types: Union[Sequence[str], List[str]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build edges for the requested `edge_types` and return a single concatenated
    edge_index and a parallel vector of edge-type ids.

    Supported edge types:
      - "knn_<k>"     : k-nearest neighbors by Euclidean distance on `coords`
      - "eps_<r>"     : radius graph with cutoff r on `coords`
      - "seq_forward" : (i -> i+1) per chain/per graph
      - "seq_backward": (i+1 -> i) per chain/per graph

    Args
    ----
    x : Data | Batch
        Must have `.coords : [N,3]`. If batched, `.batch` and `.ptr` expected.
        If chain-aware sequence edges are desired, include `.chains : [N]` (int).
    edge_types : list[str]
        Sequence of edge-type specifiers as above.

    Returns
    -------
    edge_index : LongTensor [2, |E|]
    edge_type_ids : LongTensor [|E|]  (0..len(edge_types)-1)
    """
    coords = _require_coords(x)
    batch_vec = _get_batch_vec(x)

    built: List[torch.Tensor] = []
    for spec in edge_types:
        if spec.startswith("knn_"):
            k = _parse_knn(spec)
            eidx = knn_graph(coords, k=k, batch=batch_vec, loop=False)
            built.append(eidx)

        elif spec.startswith("eps_"):
            r = _parse_eps(spec)
            eidx = radius_graph(coords, r=r, batch=batch_vec, loop=False, max_num_neighbors=2**31-1)
            built.append(eidx)

        elif spec in ("seq_forward", "seq_backward"):
            chains = getattr(x, "chains", None)  # Optional [N] tensor of chain ids
            eidx = sequence_edges(x, chains=chains, direction="forward" if spec == "seq_forward" else "backward")
            built.append(eidx)

        else:
            raise NotImplementedError(f"Edge type '{spec}' not implemented.")

    if not built:
        # no edges requested
        device = coords.device
        return torch.empty(2, 0, dtype=torch.long, device=device), torch.empty(0, dtype=torch.long, device=device)

    # Concatenate all edge sets
    edge_index = torch.cat(built, dim=1)

    # Build a parallel type vector: each edge block gets its id
    type_ids = []
    for idx, eidx in enumerate(built):
        type_ids.append(torch.full((eidx.size(1),), idx, device=eidx.device, dtype=torch.long))
    edge_type_ids = torch.cat(type_ids, dim=0)

    return edge_index, edge_type_ids


def sequence_edges(
    b: Union[Data, Batch],
    chains: Optional[torch.Tensor] = None,  # [N], int chain id per residue (optional)
    direction: Literal["forward", "backward"] = "forward",
) -> torch.Tensor:
    """
    Edges between adjacent residues along the sequence for each graph & chain.

    - Respects batch boundaries (for `Batch`, uses `ptr`).
    - If `chains` is provided, removes edges that cross chain boundaries.

    Returns
    -------
    edge_index : LongTensor [2, |E|]
    """
    # Build index pairs (i, i+1) per graph item
    if isinstance(b, Batch):
        # ptr: [0, n1, n1+n2, ..., N], last item is total N
        N_total = int(b.ptr[-1].item())
        idx_a = torch.arange(0, N_total - 1, device=b.ptr.device)
        idx_b = torch.arange(1, N_total, device=b.ptr.device)

        # Remove edges that cross graph boundaries:
        # The last index of each graph is (ptr[1:-1] - 1)
        boundary_last = (b.ptr[1:-1] - 1).to(idx_a.device)  # indices in idx_a that end a graph
        mask = torch.ones_like(idx_a, dtype=torch.bool)
        mask[boundary_last] = False
        idx_a = idx_a[mask]
        idx_b = idx_b[mask]

    elif isinstance(b, Data):
        N = b.coords.shape[0]
        idx_a = torch.arange(0, N - 1, device=b.coords.device)
        idx_b = torch.arange(1, N, device=b.coords.device)

    else:
        raise ValueError("sequence_edges: input must be torch_geometric Data or Batch")

    e_index = torch.stack([idx_a, idx_b], dim=0)
    if direction == "backward":
        e_index = torch.stack([idx_b, idx_a], dim=0)

    # Remove edges that cross chain boundaries (if chains given)
    if chains is None and isinstance(b, Batch):
        chains = getattr(b, "chains", None)

    if chains is not None:
        # keep only edges where chain IDs match
        csrc = chains[e_index[0]]
        cdst = chains[e_index[1]]
        keep = (csrc == cdst)
        e_index = e_index[:, keep]

    return e_index



def compute_scalar_edge_features(
    x: Union[Data, Batch],
    features: Union[Sequence[str], List[str]],
) -> torch.Tensor:
    """
    Compute (and concatenate) scalar edge features for a given graph/batch.

    Supported features:
      - "edge_distance"     : Euclidean distance between edge endpoints → [E, 1]
      - "node_features"     : Concatenate node features of endpoints → [E, 2*F]
      - "edge_type"         : Edge-type ids (as column) → [E, 1]  (requires x.edge_type)
      - "sequence_distance" : (dst - src) index difference → [E, 1] (signed int/float)
      - "pos_emb"           : sinusoidal pos encoding of (src - dst) → [E, 2 * num_pos_emb/2]

    Returns:
      Tensor of shape [E, F_total].
    """
    coords = _require_coords(x)
    edge_index = _require_edge_index(x)

    feats: List[torch.Tensor] = []

    for feature in features:
        if feature == "edge_distance":
            feats.append(compute_edge_distance(coords, edge_index).unsqueeze(-1))  # [E,1]

        elif feature == "node_features":
            if not hasattr(x, "x") or x.x is None:
                raise ValueError("`node_features` requested but graph has no `x`.")
            n1, n2 = x.x[edge_index[0]], x.x[edge_index[1]]  # [E,F], [E,F]
            feats.append(torch.cat([n1, n2], dim=1))         # [E,2F]

        elif feature == "edge_type":
            if not hasattr(x, "edge_type"):
                raise ValueError("`edge_type` requested but graph has no `edge_type`.")
            et = x.edge_type
            if et.dim() == 1:
                et = et.unsqueeze(-1)                        # [E,1]
            feats.append(et)

        elif feature == "sequence_distance":
            sd = (edge_index[1] - edge_index[0]).to(torch.long).unsqueeze(-1)  # [E,1]
            feats.append(sd)

        elif feature == "pos_emb":
            feats.append(pos_emb(edge_index))                # [E, D_pe]

        else:
            raise ValueError(f"Unknown edge feature '{feature}'")

    # unify 1D to column vectors
    feats = [f.unsqueeze(1) if f.ndim == 1 else f for f in feats]
    return torch.cat(feats, dim=1) if feats else torch.zeros(edge_index.size(1), 0, device=coords.device)


def compute_vector_edge_features(
    x: Union[Data, Batch],
    features: Union[Sequence[str], List[str]],
) -> Union[Data, Batch]:
    """
    Compute vector-valued edge features and attach as `x.edge_vector_attr`.

    Supported:
      - "edge_vectors" : normalized direction vectors (src - dst) → [E, 1, 3]
                         (stored with an extra singleton axis for future stacking)
    """
    coords = _require_coords(x)
    edge_index = _require_edge_index(x)

    vec_feats: List[torch.Tensor] = []

    for feature in features:
        if feature == "edge_vectors":
            e_vec = coords[edge_index[0]] - coords[edge_index[1]]  # [E,3]
            vec_feats.append(_normalize(e_vec).unsqueeze(-2))      # [E,1,3]
        else:
            raise ValueError(f"Unknown vector edge feature '{feature}'")

    if vec_feats:
        x.edge_vector_attr = torch.cat(vec_feats, dim=1)           # [E, K, 3] if multiple
    else:
        x.edge_vector_attr = torch.empty(0, 0, 3, device=coords.device)

    return x


def compute_edge_distance(
    coords: CoordTensor,
    edge_index: EdgeTensor,
) -> torch.Tensor:
    """
    Euclidean distance per edge.

    Args:
      coords: [N, 3]
      edge_index: [2, E]

    Returns:
      distances: [E]
    """
    return torch.pairwise_distance(
        coords[edge_index[0]],
        coords[edge_index[1]],
    )

def pos_emb(edge_index: EdgeTensor, num_pos_emb: int = 16) -> torch.Tensor:
    """
    Sinusoidal positional encoding of signed index differences (src - dst).

    From (adapted): https://github.com/jingraham/neurips19-graph-protein-design

    Args:
      edge_index: [2, E]
      num_pos_emb: even integer; produces [E, num_pos_emb]

    Returns:
      Tensor [E, num_pos_emb] with cos/sin interleaved.
    """
    if num_pos_emb % 2 != 0:
        raise ValueError("num_pos_emb must be even.")
    d = (edge_index[0] - edge_index[1]).to(torch.float32)  # [E]
    device = edge_index.device
    # frequencies: [num_pos_emb/2]
    freq = torch.exp(
        torch.arange(0, num_pos_emb, 2, dtype=torch.float32, device=device)
        * (-(np.log(10000.0) / num_pos_emb))
    )  # [D/2]
    angles = d.unsqueeze(-1) * freq  # [E, D/2]
    return torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1)  # [E, D]
