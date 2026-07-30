from typing import Optional, List
import torch
import torch.nn as nn
from ..schema.outputs import EmbeddingOutput
from .base import BaseFusion

class WithinModalityFusion(BaseFusion):
    """
    Within-modality fusion of multiple embeddings.
    Supports sum, mean, max, concat.

    Args:
        input_keys: List of input keys to be fused.
        projection_dim: Optional output dimension after fusion. Uses
            nn.LazyLinear so the parameter is registered at construction
            time and will be picked up by the optimizer.
        method: Fusion method — "sum", "mean", "max", or "concat".
    """
    def __init__(self, input_keys: List[str], projection_dim: Optional[int] = None, method: str = "sum", **kwargs):
        super().__init__()
        self.input_keys = input_keys
        self.method = method
        self.projection_dim = projection_dim
        self.projection: Optional[nn.Module] = (
            nn.LazyLinear(projection_dim) if projection_dim is not None else None
        )

    def forward(
        self,
        embeddings: EmbeddingOutput,
    ) -> EmbeddingOutput:
        self.validate_inputs(
            required=["embeddings"],
            embeddings=embeddings,
        )

        if not embeddings.sources:
            raise ValueError("Expected multiple embeddings in 'sources'")
        
        tensors = [embeddings.embeddings[i] for i in range(len(embeddings.sources)) if embeddings.sources[i] in self.input_keys]
        if not tensors:
            raise ValueError(f"No valid embeddings found in: {self.input_keys}")
        
        def _check_shapes(tensors):
            ref_shape = tensors[0].shape
            return all(t.shape == ref_shape for t in tensors)
        
        # Perform fusion
        if self.method in {"sum", "mean", "max"}:
            if not _check_shapes(tensors):
                raise ValueError(f"Cannot apply '{self.method}' fusion: tensor shapes do not match.")

            stacked = torch.stack(tensors, dim=0)
            if self.method == "sum":
                fused = stacked.sum(dim=0)
            elif self.method == "mean":
                fused = stacked.mean(dim=0)
            else:  # max
                fused, _ = stacked.max(dim=0)

        elif self.method == "concat":
            fused = torch.cat(tensors, dim=-1)

        elif self.method == "linear":
            raise NotImplementedError("Linear fusion is not implemented yet.")

        fused = self.projection(fused) if self.projection is not None else fused

        return EmbeddingOutput(
            embeddings=fused,
        )

if __name__ == "__main__":
    fusion = WithinModalityFusion(input_keys=["ESM2-650M-L33", "GVP"], method="sum")
    embeddings = EmbeddingOutput(
        embeddings=[torch.randn(10, 128), torch.randn(10, 128)],
        sources=["ESM2-650M-L33", "GVP"],
    )
    print(embeddings)
    for i in range(len(embeddings.embeddings)):
        print(embeddings.embeddings[i].shape)
    fused = fusion(embeddings)
    print(fused)
    print(fused.embeddings.shape)
    assert fused.embeddings.shape == (10, 128)
    # run python -m profuse.models.components.fusion.within_modality