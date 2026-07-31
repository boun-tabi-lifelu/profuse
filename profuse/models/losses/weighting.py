"""Dataset-level weighting utilities for classification objectives."""


from collections.abc import Sequence
from typing import Optional

import torch


def compute_pos_weight_from_records(records: Sequence) -> Optional[torch.Tensor]:
    """Compute stable per-class positive weights from labelled records."""
    label_rows = [
        torch.as_tensor(record.labels, dtype=torch.float32)
        for record in records
        if record.labels is not None
    ]
    if not label_rows:
        return None

    labels = torch.stack(label_rows)
    if labels.ndim != 2:
        raise ValueError(
            "Expected train labels to be a 2D multi-hot matrix for pos_weight computation."
        )

    num_pos = labels.sum(dim=0)
    num_neg = labels.shape[0] - num_pos
    ratio = num_neg.clamp_min(1.0) / num_pos.clamp_min(1.0)
    weight = torch.log1p(ratio)
    weight = weight / weight.median().clamp_min(1e-8)
    return weight.pow(2.0).clamp(min=0.5, max=3.0).detach()
