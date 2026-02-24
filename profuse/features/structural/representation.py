from typing import Literal
from torch_geometric.data import Batch


# TODO: Consider supporting other representations
StrRepType = Literal["ca", "bb", "fa", "bb_sc", "ca_sc"]

def _transform_representation(
    x: Batch, representation_type: StrRepType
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
        # Also set pos for graphein compatibility (compute_edges uses x.pos)
        x.pos = x.coords
        return x

    if representation_type in ["bb", "fa", "bb_sc", "ca_sc"]:
        raise NotImplementedError(f"{representation_type} not implemented")

    raise ValueError(
        f"Unsupported representation: {representation_type}. "
        f"Must be one of ['ca', 'bb', 'fa', 'bb_sc', 'ca_sc']."
    )