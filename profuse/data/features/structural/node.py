# profuse/features/structure_features.py
"""
Adapted from https://github.com/a-r-j/ProteinWorkshop/blob/main/proteinworkshop/features/node_features.py
"""
from __future__ import annotations
from typing import Any, Iterable, List, Sequence, Union, Optional

import torch
import torch.nn.functional as F
from torch_geometric.data import Data, Batch

from graphein.protein.tensor.angles import alpha, dihedrals, kappa, sidechain_torsion
from graphein.protein.tensor.data import Protein, ProteinBatch  # type: ignore

from profuse.models.schema.inputs import BatchProteinInput  
from profuse.features.sequence_features import amino_acid_one_hot


ScalarNodeFeature = str
OrientationTensor = torch.Tensor

def _flatten_list(x: Iterable[Iterable[Any]]) -> List[Any]:
    return [e for it in x for e in it]

def _as_graph(x: Union[Batch, Data, Protein, ProteinBatch, BatchProteinInput]
              ) -> Union[Batch, Data, Protein, ProteinBatch]:
    """Allow passing BatchProteinInput; otherwise pass x through."""
    if isinstance(x, BatchProteinInput):
        if x.structures is None:
            raise ValueError("BatchProteinInput.structures is None for structure features.")
        return x.structures
    return x

def _get_res_types(g: Any) -> Optional[List[str]]:
    """
    Best-effort extraction of residue types for sidechain torsions.
    Looks for common fields that datasets may provide.
    """
    if hasattr(g, "residues"):  # graphein Protein usually stores a nested list
        try:
            return _flatten_list(g.residues)
        except Exception:
            pass
    if hasattr(g, "residue_type"):  # many PyG graphs save a flat list
        rt = getattr(g, "residue_type")
        if isinstance(rt, (list, tuple)):
            return list(rt)
        if torch.is_tensor(rt):
            return [str(int(i)) for i in rt]  # crude fallback
    return None

def compute_scalar_node_features(
    x: Union[Batch, Data, Protein, ProteinBatch, BatchProteinInput],
    node_features: Union[List[ScalarNodeFeature], None],
) -> torch.Tensor:
    """
    Returns concatenated scalar node features (N, F). If no features requested,
    returns x.x if present, else zeros with shape (N,0).
    Supported feature names:
        - "amino_acid_one_hot" (23-d one hot)
        - "alpha" / "kappa" / "dihedrals" (backbone geometry; requires x.coords and x.batch)
        - "sidechain_torsions" (requires res types; best-effort lookup)
    """
    g = _as_graph(x)
    feats: List[torch.Tensor] = []

    if node_features is None:
        node_features = []

    for feature in list(node_features):
        if feature == "amino_acid_one_hot":
            feats.append(amino_acid_one_hot(g, num_classes=23))
        elif feature == "alpha":
            feats.append(alpha(g.coords, g.batch, rad=True, embed=True))
        elif feature == "kappa":
            feats.append(kappa(g.coords, g.batch, rad=True, embed=True))
        elif feature == "dihedrals":
            feats.append(dihedrals(g.coords, g.batch, rad=True, embed=True))
        elif feature == "sidechain_torsions":
            res_types = _get_res_types(g)
            if res_types is None:
                raise ValueError("sidechain_torsions requested but residue types not found on graph.")
            feats.append(sidechain_torsion(g.coords, res_types=res_types, rad=True, embed=True))
        elif feature == "sequence_positional_encoding":
            # handled elsewhere (sequence pipeline); skip in structure path
            continue
        else:
            raise ValueError(f"Unknown scalar node feature: {feature}")

    feats = [f.unsqueeze(1) if f.ndim == 1 else f for f in feats]
    if feats:
        return torch.cat(feats, dim=1)

    # Fallback: return existing node features if present, else zeros
    if hasattr(g, "x") and g.x is not None:
        return g.x
    N = int(g.coords.shape[0])
    return torch.zeros((N, 0), device=g.coords.device, dtype=torch.float32)

# ---------------------------------------------------------------------
# Vector node features (orientation etc.)
# ---------------------------------------------------------------------
def compute_vector_node_features(
    x: Union[Batch, Data, Protein, ProteinBatch, BatchProteinInput],
    vector_features: Union[List[str], None],
) -> Union[Batch, Data, Protein, ProteinBatch]:
    """
    Attaches vector-valued node features to the graph batch.
    Supported:
        - "orientation": returns forward/backward unit vectors per residue (N, 2, 3)
    Stores result in `x.x_vector_attr` (concatenated if multiple).
    """
    g = _as_graph(x)
    if vector_features is None:
        return g

    outs: List[torch.Tensor] = []
    for feature in list(vector_features):
        if feature == "orientation":
            if not isinstance(g, Batch):
                # Build a fake slice index for single-graph Data/Protein
                coords = g.coords
                slice_idx = torch.tensor([0, coords.shape[0]], device=coords.device, dtype=torch.long)
            else:
                coords = g.coords
                slice_idx = g._slice_dict["coords"]
            outs.append(orientations(coords, slice_idx))
        elif feature == "virtual_cb_vector":
            raise NotImplementedError("virtual_cb_vector not implemented.")
        else:
            raise ValueError(f"Unknown vector node feature: {feature}")

    g.x_vector_attr = torch.cat(outs, dim=0) if len(outs) > 1 else outs[0]
    return g

def orientations(
    X: torch.Tensor, coords_slice_index: torch.Tensor, ca_idx: int = 1
) -> OrientationTensor:
    """
    Compute forward/backward unit vectors per residue for a batched coordinate tensor.
    X: (N,3) or (N, A, 3) with CA at index `ca_idx` if 3D.
    coords_slice_index: torch.LongTensor like g._slice_dict["coords"] (for Batch),
                        or torch.tensor([0, N]) for single graph.
    Returns: (N, 2, 3)
    """
    if X.ndim == 3:
        X = X[:, ca_idx, :]

    # coords_slice_index: [0, n1, n1+n2, ..., sum]
    N = X.shape[0]
    slice_index = coords_slice_index[1:] - 1
    last_idx = slice_index[:-1]
    first_idx = slice_index[:-1] + 1

    fwd = X[1:] - X[:-1]       # (N-1,3)
    bwd = X[:-1] - X[1:]       # (N-1,3)

    mask = torch.zeros(N - 1, dtype=torch.bool, device=X.device)
    fwd_mask = mask.clone()
    bwd_mask = mask.clone()

    fwd_mask[last_idx] = True          # zero out forward at last residue of each graph
    bwd_mask[first_idx - 1] = True     # zero out backward at first residue of each graph

    fwd[fwd_mask] = 0.0
    bwd[bwd_mask] = 0.0

    fwd = _normalize(fwd)
    bwd = _normalize(bwd)

    fwd = F.pad(fwd, [0, 0, 0, 1])     # pad to N
    bwd = F.pad(bwd, [0, 0, 1, 0])

    return torch.cat((fwd.unsqueeze(-2), bwd.unsqueeze(-2)), dim=-2)

def _normalize(tensor: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """
    Safely normalize a Tensor. Adapted from:
    https://github.com/drorlab/gvp-pytorch.

    :param tensor: Tensor of any shape.
    :type tensor: Tensor
    :param dim: The dimension over which to normalize the input Tensor.
    :type dim: int, optional
    :return: The normalized Tensor.
    :rtype: torch.Tensor
    """
    return torch.nan_to_num(
        torch.div(tensor, torch.norm(tensor, dim=dim, keepdim=True))
    )
