from typing import Optional, List
import torch
import torch.nn as nn
from ..schema.outputs import EmbeddingOutput
from .base import BaseFusion

class WithinModalityFusion(BaseFusion):
    """
    Within-modality fusion of multiple embeddings. 
    Support sum, mean, max, concat, linear.
    Args:
        input_keys: List of input keys to be fused.
        projection_dim: Dimension of the projected embedding.
        method: Method of fusion.
        - sum: Sum of embeddings.
        - mean: Mean of embeddings.
        - max: Max of embeddings.
        - concat: Concatenate embeddings.
        - linear: Linear fusion.
        **kwargs: Additional arguments.
    """
    def __init__(self, input_keys: List[str], projection_dim: Optional[int] = None, method: str = "sum", **kwargs):
        super().__init__()
        self.input_keys = input_keys
        self.method = method
        self.projection = None
        self.projection_dim = projection_dim
        self.input_dim = None  # Will be set on first forward pass
        self.kwargs = kwargs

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

        if self.projection_dim and self.projection is None:
            self.input_dim = fused.size(-1)
            self.projection = nn.Linear(self.input_dim, self.projection_dim).to(fused.device)

        fused = self.projection(fused) if self.projection else fused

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