from typing import Union, Optional, Sequence
import math
from torch import Tensor
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch, Data

"""
https://github.com/a-r-j/ProteinWorkshop/blob/main/proteinworkshop/features/sequence_features.py
"""
# --- Amino-acid vocab (23 classes) -------------------------------------------
# 20 canonical + B (Asx), Z (Glx), X (unknown). X is the UNK index.
AA_VOCAB = "ACDEFGHIKLMNPQRSTVWY" + "BZX"
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_VOCAB)}
UNK_IDX = AA_TO_IDX["X"]
NUM_AAS = len(AA_VOCAB)  # = 23

# --- Helpers -----------------------------------------------------------------
def _to_device(x, device: Optional[torch.device] = None) -> torch.device:
    if device is not None:
        return device
    if isinstance(x, torch.Tensor):
        return x.device
    return torch.device("cpu")

def encode_sequences(
    sequences: Sequence[str],
    max_len: Optional[int] = None,
    device: Union[str, torch.device] = "cpu",
) -> torch.Tensor:
    """
    Convert a list of AA strings to a padded LongTensor of indices: (B, Lmax).
    Unknown or out-of-vocab characters map to UNK ('X').
    """
    device = torch.device(device)
    if max_len is None:
        max_len = max(len(s) for s in sequences) if sequences else 0

    B = len(sequences)
    idx = torch.full((B, max_len), fill_value=UNK_IDX, dtype=torch.long, device=device)

    for i, seq in enumerate(sequences):
        # Normalize: uppercase, strip spaces
        s = str(seq).upper().replace(" ", "")
        for j, aa in enumerate(s[:max_len]):
            idx[i, j] = AA_TO_IDX.get(aa, UNK_IDX)

    return idx

def one_hot_aa(
    sequences: Union[Sequence[str], torch.Tensor],
    num_classes: int = NUM_AAS,
    max_len: Optional[int] = None,
    device: Union[str, torch.device] = "cpu",
) -> torch.Tensor:
    """
    One-hot encode sequences into (B, Lmax, num_classes) float tensor.
    Accepts list[str] or tensor[int] of shape (B, L).
    """
    device = torch.device(device)

    if isinstance(sequences, torch.Tensor):
        if sequences.dtype != torch.long:
            sequences = sequences.long()
        idx_tensor = sequences.to(device)
    else:
        # sequences is likely a List[str]
        idx_tensor = encode_sequences(sequences, device=device, max_len=max_len)

    return F.one_hot(idx_tensor, num_classes=num_classes).float()


def _node_one_hot_from_sequence_graph(
    x: Union["Batch", "Data"],
    num_classes: int,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Build per-node amino-acid features for structure graphs."""
    if not hasattr(x, "sequence") or not hasattr(x, "residue_idx"):
        return None

    residue_idx = getattr(x, "residue_idx")
    if not isinstance(residue_idx, torch.Tensor):
        return None

    sequences = getattr(x, "sequence")
    if isinstance(sequences, str):
        sequences = [sequences]
    elif not isinstance(sequences, Sequence):
        return None

    residue_idx = residue_idx.to(device=device, dtype=torch.long)
    node_aa_idx = torch.full(
        residue_idx.shape,
        fill_value=UNK_IDX,
        dtype=torch.long,
        device=device,
    )

    if hasattr(x, "batch") and isinstance(getattr(x, "batch"), torch.Tensor):
        batch = getattr(x, "batch").to(device=device, dtype=torch.long)
    elif hasattr(x, "ptr") and isinstance(getattr(x, "ptr"), torch.Tensor):
        ptr = getattr(x, "ptr").to(device=device, dtype=torch.long)
        counts = ptr[1:] - ptr[:-1]
        batch = torch.repeat_interleave(
            torch.arange(len(counts), device=device, dtype=torch.long),
            counts,
        )
    else:
        batch = torch.zeros_like(residue_idx)

    encoded = encode_sequences(sequences, device=device)
    for graph_idx, seq in enumerate(sequences):
        seq_len = len(str(seq))
        mask = (batch == graph_idx) & (residue_idx >= 0) & (residue_idx < seq_len)
        if mask.any():
            node_aa_idx[mask] = encoded[graph_idx, residue_idx[mask]]

    return F.one_hot(node_aa_idx, num_classes=num_classes).float()

# --- Public API used by your code -------------------------------------------
def amino_acid_one_hot(
    x: Union["Batch", "Data", torch.Tensor, Sequence[str]],
    num_classes: int = NUM_AAS, max_len: Optional[int] = None,
) -> torch.Tensor:
    """
    Returns one-hot encoding of amino acid sequence.

    Accepts:
      - PyG Batch/Data with .sequences (list[str] or LongTensor) or .residue_types (LongTensor),
      - a LongTensor of indices shaped (B, L),
      - a list of AA strings.

    Output: (B, Lmax, num_classes) float tensor.
    """
    device = _to_device(x if isinstance(x, torch.Tensor) else getattr(x, "x", None))

    graph_node_features = _node_one_hot_from_sequence_graph(x, num_classes, device)
    if graph_node_features is not None:
        return graph_node_features

    # PyG objects with sequences as list[str]
    if hasattr(x, "sequences"):
        seqs = getattr(x, "sequences")
        return one_hot_aa(seqs, num_classes=num_classes, max_len=max_len, device=device)

    # PyG Data objects may carry a single full protein sequence as `sequence`.
    if hasattr(x, "sequence"):
        seq = getattr(x, "sequence")
        return one_hot_aa(
            [seq] if isinstance(seq, str) else seq,
            num_classes=num_classes,
            max_len=max_len,
            device=device,
        )

    # PyG objects with residue types as LongTensor
    if hasattr(x, "residue_types"):
        rt = getattr(x, "residue_types")
        return one_hot_aa(rt, num_classes=num_classes, max_len=max_len, device=device)

    # Graphein's protein_to_pyg uses "residue_type" (singular)
    if hasattr(x, "residue_type"):
        rt = getattr(x, "residue_type")
        return one_hot_aa(rt, num_classes=num_classes, max_len=max_len, device=device)

    # Direct tensor input (indices) or list[str]
    if isinstance(x, torch.Tensor) or isinstance(x, Sequence):
        return one_hot_aa(x, num_classes=num_classes, device=device)

    raise ValueError("Sequence or residue types not found for one-hot encoding!")

def _sinusoidal_positional_encoding(length: int, dim: int, device: Optional[torch.device]=None) -> Tensor:
    """Standard transformer-style sinusoidal encodings: [length, dim]."""
    pe = torch.zeros(length, dim, device=device)
    position = torch.arange(0, length, dtype=torch.float, device=device).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, dim, 2, device=device).float() * (-math.log(10000.0) / dim))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe
