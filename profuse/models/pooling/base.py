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
        if hasattr(residue_embeddings, "batch_info") and residue_embeddings.batch_info is not None:
            batch_info = residue_embeddings.batch_info
        else:
            batch_info = None
     
        if isinstance(residue_embeddings.embeddings, torch.Tensor):
            pooled = self._reduce(residue_embeddings.embeddings, batch_info)
        else:
            pooled = [
                self._reduce(emb, batch_info)
                for emb in residue_embeddings.embeddings
            ]

        return BatchProteinEmbeddingOutput(
            embeddings=pooled,
            sources=residue_embeddings.sources,
        )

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
        # embeddings can be:
        # - (B, L, D): batch of sequences
        # - (N, D) + batch_info as group indices (legacy / scatter case)
        if batch_info is None:
            # No masking: reduce over sequence dimension (dim=1) for (B, L, D)
            if embeddings.dim() == 3:
                if self.reduce_fn == "max":
                    return embeddings.max(dim=1)[0]
                elif self.reduce_fn == "mean":
                    return embeddings.mean(dim=1)
                elif self.reduce_fn == "sum":
                    return embeddings.sum(dim=1)
                else:
                    raise ValueError(f"Invalid reduction function: {self.reduce_fn}")
            # 2D + no batch_info: cannot scatter-reduce without group indices
            raise ValueError(
                f"ReducePooling received 2D embeddings {tuple(embeddings.shape)} "
                f"but batch_info is None. For scatter-style reduction, pass "
                f"batch_info (e.g. PyG Batch.batch) in BatchResidueEmbeddingOutput."
            )

        # ---- Case 1: attention mask of shape (B, L) or (B, L, 1) ----
        if embeddings.dim() == 3 and batch_info.dim() in (2, 3):
            B, L, D = embeddings.shape
            # Normalize mask shape to (B, L, 1)
            if batch_info.dim() == 2:
                mask = batch_info.unsqueeze(-1)  # (B, L, 1)
            else:
                mask = batch_info  # (B, L, 1) already

            # Convert to float for math
            mask = mask.to(embeddings.dtype)

            if self.reduce_fn == "max":
                # Same logic as in the test: pad positions -> very negative
                masked_embeddings = embeddings * mask + (1.0 - mask) * -1e9
                # Max over sequence dimension
                return masked_embeddings.max(dim=1)[0]  # (B, D)

            elif self.reduce_fn in ("mean", "sum"):
                masked_embeddings = embeddings * mask  # (B, L, D)
                summed = masked_embeddings.sum(dim=1)   # (B, D)

                if self.reduce_fn == "sum":
                    return summed

                # mean: divide by number of valid tokens per sequence
                lengths = mask.sum(dim=1).clamp_min(1.0)  # (B, 1)
                return summed / lengths

            else:
                raise ValueError(f"Invalid reduction function: {self.reduce_fn}")

        # ---- Case 2: legacy group-index behavior (scatter-style) ----
        # Expect embeddings (N, D) and batch_info (N,) of group indices [0..B-1]
        if embeddings.dim() != 2:
            raise ValueError(
                f"Unsupported combination for grouped pooling: "
                f"embeddings.shape={embeddings.shape}, batch_info.shape={batch_info.shape}"
            )

        # Flatten batch_info if needed
        if batch_info.dim() != 1:
            batch_info = batch_info.view(-1)

        batch_size = int(batch_info.max().item()) + 1
        d = embeddings.shape[-1]
        reduce_map = {"sum": "sum", "mean": "mean", "max": "amax"}  # naming in scatter_reduce

        if _HAS_SCATTER:
            op = reduce_map[self.reduce_fn]
            out = scatter_reduce(
                src=embeddings,
                index=batch_info,
                dim=0,
                dim_size=batch_size,
                reduce=op,
            )
            return out

        # Manual grouped reduction
        pooled = torch.zeros(batch_size, d, device=embeddings.device)
        for i in range(batch_size):
            mask = batch_info == i
            if mask.any():
                x = embeddings[mask]
                if self.reduce_fn == "max":
                    pooled[i] = x.max(dim=0)[0]
                elif self.reduce_fn == "mean":
                    pooled[i] = x.mean(dim=0)
                elif self.reduce_fn == "sum":
                    pooled[i] = x.sum(dim=0)
                else:
                    raise ValueError(f"Invalid reduction function: {self.reduce_fn}")

        return pooled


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