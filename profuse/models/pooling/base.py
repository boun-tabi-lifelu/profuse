"""Pooling/readout modules for protein encoders.

This module provides various pooling strategies for aggregating
residue-level representations to protein-level representations.
"""

"""Pooling/readout modules for protein encoders.

This module provides pooling strategies for aggregating
residue-level representations to protein-level representations.
"""

import torch
import torch.nn as nn
from typing import Optional, List, Any, Dict
from dataclasses import dataclass
from ..schema.outputs import BatchResidueEmbeddingOutput, BatchProteinEmbeddingOutput
try:
    from torch_scatter import scatter_reduce  # torch-scatter >= 2.1
    _HAS_SCATTER = True
except Exception:
    _HAS_SCATTER = False

class BasePooling(nn.Module):
    """Base class for pooling operations."""
    
    def __init__(self):
        super().__init__()

    def forward(self, residue_embeddings: BatchResidueEmbeddingOutput, **kwargs) -> BatchProteinEmbeddingOutput:
        raise NotImplementedError("Pooling strategy must implement the forward method.")


@dataclass
class ReducePoolingConfig:
    reduce_fn: str = "mean"  # "mean", "sum", "max"
    def to_kwargs(self) -> Dict[str, Any]:
        return {"reduce_fn": self.reduce_fn}


class ReducePooling(BasePooling):
    """Generic pooling via a reduction function: mean, sum, max."""
    
    def __init__(self, reduce_fn: str):
        super().__init__()
        assert reduce_fn in ["mean", "sum", "max"]
        self.reduce_fn = reduce_fn

    def forward(
        self,
        residue_embeddings: BatchResidueEmbeddingOutput
    ) -> BatchProteinEmbeddingOutput:
        batch_info = getattr(residue_embeddings, "batch_info", None)
        residue_indices = getattr(residue_embeddings, "residue_indices", None)

        def reduce(emb: torch.Tensor) -> torch.Tensor:
            # Padded encoders (e.g. PrecomputedProteinEncoder) report lengths
            # via residue_indices rather than a batch_info mask.
            if batch_info is None and residue_indices is not None and emb.dim() == 3:
                return self._reduce(emb, self._lengths_mask(residue_indices, emb))
            return self._reduce(emb, batch_info)

        if isinstance(residue_embeddings.embeddings, torch.Tensor):
            pooled = reduce(residue_embeddings.embeddings)
        else:
            pooled = [reduce(emb) for emb in residue_embeddings.embeddings]

        return BatchProteinEmbeddingOutput(
            embeddings=pooled,
            sources=residue_embeddings.sources,
        )

    @staticmethod
    def _lengths_mask(residue_indices: List[Optional[List[int]]], embeddings: torch.Tensor) -> torch.Tensor:
        """(B, L) mask from per-protein residue counts; None entries mean unpadded."""
        B, L = embeddings.shape[:2]
        if len(residue_indices) != B:
            raise ValueError(
                f"residue_indices has {len(residue_indices)} entries but embeddings "
                f"have batch size {B}."
            )
        lengths = torch.tensor(
            [len(idx) if idx is not None else L for idx in residue_indices],
            device=embeddings.device,
        )
        return torch.arange(L, device=embeddings.device).unsqueeze(0) < lengths.unsqueeze(1)

    # def _reduce(self, embeddings: torch.Tensor, batch_info: Optional[torch.Tensor]) -> torch.Tensor:
    #     if batch_info is None:
    #         if self.reduce_fn == "max":
    #             return embeddings.max(dim=1)[0]
    #         elif self.reduce_fn == "mean":
    #             return embeddings.mean(dim=1)
    #         elif self.reduce_fn == "sum":
    #             return embeddings.sum(dim=1)
    #         else:
    #             raise ValueError(f"Invalid reduction function: {self.reduce_fn}")
    #     batch_size = batch_info.max().item() + 1
    #     d = embeddings.shape[-1]
    #     reduce_map = {"sum": "sum", "mean": "mean", "max": "amax"}  # naming in scatter_reduce
    #     if _HAS_SCATTER:
    #         op = reduce_map[self.reduce_fn]
    #         out = scatter_reduce(src=embeddings, index=batch_info, dim=0, dim_size=batch_size, reduce=op)
    #         return out
      
    #     pooled = torch.zeros(batch_size, d, device=embeddings.device)
    #     for i in range(batch_size):
    #         mask = batch_info == i
    #         if mask.any():
                  
    #             x = embeddings[mask]
    #             if self.reduce_fn == "max":
    #                 pooled[i] = x.max(dim=0)[0]
    #             elif self.reduce_fn == "mean":
    #                 pooled[i] = x.mean(dim=0)
    #             elif self.reduce_fn == "sum":
    #                 pooled[i] = x.sum(dim=0)
    #             else:
    #                 raise ValueError(f"Invalid reduction function: {self.reduce_fn}")

    #     return pooled
    def _reduce(self, embeddings: torch.Tensor, batch_info: Optional[torch.Tensor]) -> torch.Tensor:
        """
        Supported inputs:
        - Sequence batch: embeddings (B, L, D)
            - if batch_info is None: unmasked reduce over L
            - if batch_info is (B, L) or (B, L, 1): masked reduce over L
        - Graph batch: embeddings (N, D) with batch_info (N,) giving graph indices in [0..B-1]
        Returns:
        - (B, D)
        """

        if embeddings.dim() == 3:
            # (B, L, D)
            B, L, D = embeddings.shape

            if batch_info is None:
                if self.reduce_fn == "max":
                    return embeddings.max(dim=1).values
                if self.reduce_fn == "sum":
                    return embeddings.sum(dim=1)
                if self.reduce_fn == "mean":
                    return embeddings.mean(dim=1)
                raise ValueError(f"Invalid reduction function: {self.reduce_fn}")

            # Masked sequence pooling: batch_info is mask
            if batch_info.dim() == 2:
                mask = batch_info.unsqueeze(-1)  # (B, L, 1)
            elif batch_info.dim() == 3:
                mask = batch_info
            else:
                raise ValueError(
                    f"For (B,L,D) embeddings, batch_info must be (B,L) or (B,L,1). "
                    f"Got {tuple(batch_info.shape)}"
                )

            if mask.shape[0] != B or mask.shape[1] != L:
                raise ValueError(
                    f"Mask shape {tuple(mask.shape)} incompatible with embeddings {tuple(embeddings.shape)}"
                )

            mask = mask.to(dtype=embeddings.dtype)

            if self.reduce_fn == "max":
                valid = mask > 0
                masked = embeddings.masked_fill(~valid, torch.finfo(embeddings.dtype).min)
                # Proteins with no residues pool to zeros, matching mean/sum.
                return masked.max(dim=1).values.masked_fill(~valid.any(dim=1), 0.0)

            summed = (embeddings * mask).sum(dim=1)  # (B, D)
            if self.reduce_fn == "sum":
                return summed

            # mean
            denom = mask.sum(dim=1).clamp_min(1.0)  # (B, 1)
            return summed / denom

        if embeddings.dim() != 2:
            raise ValueError(f"Unsupported embeddings dim={embeddings.dim()} with shape {tuple(embeddings.shape)}")

        # Graph-style: (N, D) + batch_info (N,)
        if batch_info is None:
            raise ValueError(
                f"ReducePooling received graph-style 2D embeddings {tuple(embeddings.shape)} "
                f"but batch_info is None. Pass residue-to-graph indices (e.g., PyG Batch.batch)."
            )

        if batch_info.dim() != 1:
            batch_info = batch_info.view(-1)

        N, D = embeddings.shape
        if batch_info.numel() != N:
            raise ValueError(
                f"batch_info length ({batch_info.numel()}) must match N residues ({N})."
            )

        # Derive B
        B = int(batch_info.max().item()) + 1 if N > 0 else 0
        device = embeddings.device
        dtype = embeddings.dtype

        if self.reduce_fn in ("sum", "mean"):
            out = torch.zeros(B, D, device=device, dtype=dtype)
            out.index_add_(0, batch_info, embeddings)  # sum per graph

            if self.reduce_fn == "sum":
                return out

            counts = torch.bincount(batch_info, minlength=B).to(device=device, dtype=dtype).clamp_min(1.0)
            return out / counts.unsqueeze(-1)

        # max
        # Prefer fast scatter_reduce_ if available
        out = torch.full((B, D), -torch.inf, device=device, dtype=dtype)

        if hasattr(out, "scatter_reduce_"):
            idx = batch_info.unsqueeze(-1).expand(-1, D)  # (N, D)
            out.scatter_reduce_(0, idx, embeddings, reduce="amax", include_self=True)
            return out

        # Fallback loop (correct but slower)
        for i in range(B):
            m = (batch_info == i)
            if m.any():
                out[i] = embeddings[m].max(dim=0).values
        return out


class MeanPooling(ReducePooling):
    def __init__(self): super().__init__("mean")

class SumPooling(ReducePooling):
    def __init__(self): super().__init__("sum")

class MaxPooling(ReducePooling):
    def __init__(self): super().__init__("max")


if __name__ == "__main__":
    from ...schema.inputs import ProteinInput, BatchProteinInput
    from ...schema.outputs import BatchResidueEmbeddingOutput
    from ...encoders.sequence.esm import ESMProteinEncoder
    from ...architectures.pooling.base import MeanPooling

    encoder = ESMProteinEncoder(path="~/.cache/profuse/esm", model="ESM-2-8M")
    protein_input = ProteinInput(sequence="MALWMRLLPLLALLALWGPDPAAA")
    residue_embeddings = encoder(protein_input)
    print('single protein')
    print(residue_embeddings.embeddings.shape)
    pooling = MeanPooling()
    protein_embeddings = pooling(residue_embeddings)
    print('single protein pooling')
    print(protein_embeddings.embeddings.shape)
    protein_input = BatchProteinInput(
        sequences=["MALWMRLLPLLALLALWGPDPAAA", "MALWMRLLPLLALLALWGPDPAAA"]
    )
    residue_embeddings = encoder(protein_input)
    print('batch')
    print(residue_embeddings.embeddings.shape)
    protein_embeddings = pooling(residue_embeddings)
    print('batch pooling')
    print(protein_embeddings.embeddings.shape)
    print(protein_embeddings.embeddings[0].shape)
    print(protein_embeddings.embeddings[1].shape)

    # run python -m profuse.models.architectures.pooling.base