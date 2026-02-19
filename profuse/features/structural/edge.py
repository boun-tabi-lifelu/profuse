"""Edge construction and featurisation utils.

Uses graphein's ``compute_edges`` for spatial edges (knn, radius)
which has sane ``max_num_neighbors`` defaults (32 for radius graphs).

Adapted from
https://github.com/a-r-j/ProteinWorkshop/blob/main/proteinworkshop/features/edges.py
https://github.com/a-r-j/ProteinWorkshop/blob/main/proteinworkshop/features/edge_features.py
"""

import functools
from typing import List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import graphein.protein.tensor.edges as gp
import torch
from torch_geometric.data import Batch, Data
from graphein.protein.tensor.types import CoordTensor, EdgeTensor
from profuse.features.structural.node import _normalize

try:
    from graphein.protein.tensor.data import Protein, ProteinBatch
except ImportError:
    Protein = Data
    ProteinBatch = Batch

try:
    from omegaconf import ListConfig
except ImportError:
    ListConfig = list

EDGE_FEATURES: List[str] = [
    "edge_distance",
    "node_features",
    "edge_type",
    "sequence_distance",
    "pos_emb",
]


def _require_coords(x: Union[Data, Batch]) -> CoordTensor:
    if hasattr(x, "coords") and x.coords is not None:
        return x.coords
    if hasattr(x, "pos") and x.pos is not None:
        return x.pos
    raise ValueError("Input graph is missing `coords`/`pos` (expected shape [N, 3]).")

def _require_edge_index(x: Union[Data, Batch]) -> EdgeTensor:
    if not hasattr(x, "edge_index") or x.edge_index is None:
        raise ValueError("Graph is missing `edge_index` (expected shape [2, E]).")
    return x.edge_index


# ------------------------------------------------------------------ #
# Edge construction (delegates to graphein)
# ------------------------------------------------------------------ #

def compute_edges(
    x: Union[Data, Batch, "Protein", "ProteinBatch"],
    edge_types: Union["ListConfig", List[str]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Orchestrates the computation of edges for a given data object.

    Returns a tuple ``(edge_index, edge_type_ids)`` where:
    - ``edge_index`` has shape ``[2, |E|]``
    - ``edge_type_ids`` has shape ``[1, |E|]`` (one id per edge type)

    Uses graphein's ``gp.compute_edges`` for spatial edges which has
    ``max_num_neighbors=32`` for radius graphs (avoiding OOM).

    :param x: Input data/batch. Must have ``.pos`` or ``.coords`` of shape ``[N, 3]``.
    :param edge_types: List of edge type specs: ``knn_{k}``, ``eps_{r}``,
        ``seq_forward``, ``seq_backward``
    """
    # Ensure pos is set (graphein uses x.pos)
    if not hasattr(x, "pos") or x.pos is None:
        if hasattr(x, "coords") and x.coords is not None:
            x.pos = x.coords

    # Handle batch
    if isinstance(x, Batch):
        edge_fn = functools.partial(gp.compute_edges, batch=x.batch)
    elif isinstance(x, Data):
        edge_fn = gp.compute_edges
    else:
        raise ValueError("x must be a torch_geometric Data or Batch object")

    # Iterate over edge types
    edges = []
    for edge_type in edge_types:
        if edge_type.startswith("knn") or edge_type.startswith("eps"):
            edges.append(edge_fn(x.pos, edge_type))
        elif edge_type == "seq_forward":
            edges.append(
                sequence_edges(x, chains=getattr(x, "chains", None), direction="forward")
            )
        elif edge_type == "seq_backward":
            edges.append(
                sequence_edges(x, chains=getattr(x, "chains", None), direction="backward")
            )
        else:
            raise NotImplementedError(f"Edge type {edge_type} not implemented")

    # Compute edge type ids
    indxs = torch.cat(
        [
            torch.ones_like(e_idx[0, :]) * idx
            for idx, e_idx in enumerate(edges)
        ],
        dim=0,
    ).unsqueeze(0)

    dev = x.pos.device if hasattr(x, "pos") and x.pos is not None else x.coords.device
    edges = edges.to(dev)
    indxs = indxs.to(dev)

    return edges, indxs


def sequence_edges(
    b: Union[Data, Batch, "Protein", "ProteinBatch"],
    chains: Optional[torch.Tensor] = None,
    direction: Literal["forward", "backward"] = "forward",
) -> torch.Tensor:
    """Computes edges between adjacent residues in a sequence.

    Respects batch boundaries and optionally chain boundaries.

    :param b: Input data object
    :param chains: Tensor of shape ``(N,)`` with chain IDs per node
    :param direction: ``"forward"`` or ``"backward"``
    :returns: Edge index tensor of shape ``(2, |E|)``
    """
    if isinstance(b, Batch):
        idx_a = torch.arange(0, b.ptr[-1] - 1, device=b.ptr.device)
        idx_b = torch.arange(1, b.ptr[-1], device=b.ptr.device)
    elif isinstance(b, Data):
        coords = b.coords if hasattr(b, "coords") and b.coords is not None else b.pos
        idx_a = torch.arange(0, coords.shape[0] - 1, device=coords.device)
        idx_b = torch.arange(1, coords.shape[0], device=coords.device)
    else:
        raise ValueError(f"Unknown type: {type(b)}. Must be Data or Batch.")

    if direction == "forward":
        e_index = torch.stack([idx_a, idx_b], dim=0)
    elif direction == "backward":
        e_index = torch.stack([idx_b, idx_a], dim=0)
    else:
        raise ValueError(
            f"Unknown direction: {direction}. Must be 'forward' or 'backward'"
        )

    # Remove edges that cross batch boundaries
    if isinstance(b, Batch):
        mask = torch.ones_like(idx_a, device=idx_a.device).bool()
        mask[b.ptr[1:-1] - 1] = False
        e_index = e_index[:, mask]

    # Remove edges that cross chain boundaries
    if chains is None and isinstance(b, Batch):
        chains = getattr(b, "chains", None)
    if chains is not None:
        e_mask = chains[e_index]
        e_mask = (e_mask[0, :] - e_mask[1, :]) == 0
        e_index = e_index[:, e_mask]

    return e_index


# ------------------------------------------------------------------ #
# Scalar edge features
# ------------------------------------------------------------------ #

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


# ------------------------------------------------------------------ #
# Vector edge features
# ------------------------------------------------------------------ #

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


# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #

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
