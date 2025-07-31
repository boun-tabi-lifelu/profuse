
from typing import List, Optional
import torch
import torch.nn as nn
from .within_modality import WithinModalityFusion
from ..schema.outputs import EmbeddingOutput

# TODO: might be moved to architectures 
class AdaAFBlock(nn.Module):
    """
    Core adaptive augmentation block for adaAF fusion.
    Reference: 
    Tan, Y., Li, M., Zhou, B., Zhong, B., Zheng, L., Tan, P., ... & Hong, L. (2024). Simple, efficient, and scalable structure-aware adapter boosts protein language models. Journal of Chemical Information and Modeling, 64(16), 6338-6349.
    """
    def __init__(self, dim_in: int, dim_out: int, delta1: float = 0.5):
        """
        Args:
            dim_in: Input dimension.
            dim_out: Output dimension.
            delta1: Delta1 parameter.
        """
        super().__init__()
        self.norm = nn.LayerNorm(dim_in)
        self.aug1 = nn.Sequential(nn.Linear(dim_in, dim_out), nn.ReLU(), nn.Linear(dim_out, dim_out))
        self.aug2 = nn.Sequential(nn.Linear(dim_in, dim_out), nn.ReLU(), nn.Linear(dim_out, dim_out))
        self.attn = nn.Sequential(nn.Linear(dim_out, dim_out), nn.Sigmoid())
        self.delta1 = nn.Parameter(torch.tensor(delta1))

    def forward(self, fused: torch.Tensor) -> torch.Tensor:
        # Normalize and get residual
        normed = self.norm(fused)
        residual = fused - normed
        # Two-path augmentation
        aug = self.aug1(residual) + self.aug2(residual)
        # Attention-weighted augmentation
        weighted_aug = self.attn(aug) * aug
        # Weighted sum of original fused + individualized augmented
        delta2 = 1.0 - self.delta1
        return self.delta1 * fused + delta2 * weighted_aug


class AdaAFFusion(WithinModalityFusion):
    """
    Adaptive Augmentation Fusion (adaAF). Reference: 
    Tan, Y., Li, M., Zhou, B., Zhong, B., Zheng, L., Tan, P., ... & Hong, L. (2024). Simple, efficient, and scalable structure-aware adapter boosts protein language models. Journal of Chemical Information and Modeling, 64(16), 6338-6349.
    Inherits from WithinModalityFusion but overrides forward logic with adaAF block.
    
    Args:
        input_keys: List of input sources to fuse.
        projection_dim: Optional projection output dimension.
        delta1: Delta1 parameter.
    """
    def __init__(self, input_keys: List[str], projection_dim: Optional[int] = None, delta1: float = 0.5, **kwargs):
        super().__init__(input_keys=input_keys, projection_dim=projection_dim, method="adaaf", **kwargs)
        self.adaaf_block: Optional[AdaAFBlock] = None
        self.delta1 = delta1

    def forward(self, embeddings: EmbeddingOutput) -> EmbeddingOutput:
        self.validate_inputs(required=["embeddings"], embeddings=embeddings)

        if not embeddings.sources:
            raise ValueError("Expected multiple embeddings in 'sources'")

        tensors = [
            embeddings.embeddings[i]
            for i, src in enumerate(embeddings.sources)
            if src in self.input_keys
        ]

        if not tensors:
            raise ValueError(f"No valid embeddings found for: {self.input_keys}")

        def _check_shapes(tensors):
            ref_shape = tensors[0].shape
            return all(t.shape == ref_shape for t in tensors)

        if not _check_shapes(tensors):
            raise ValueError("All embeddings must have the same shape for adaAF.")

        # Base fusion: simple mean
        fused = torch.stack(tensors, dim=0).mean(dim=0)

        # Lazy initialization of adaAF block
        if self.adaaf_block is None:
            self.adaaf_block = AdaAFBlock(dim_in=fused.shape[-1], dim_out=fused.shape[-1], delta1=self.delta1).to(fused.device)

        fused = self.adaaf_block(fused)

        # Optional projection
        if self.projection_dim and self.projection is None:
            self.input_dim = fused.size(-1)
            self.projection = nn.Linear(self.input_dim, self.projection_dim).to(fused.device)

        fused = self.projection(fused) if self.projection else fused

        return EmbeddingOutput(embeddings=fused)
    
if __name__ == "__main__":
    fusion = AdaAFFusion(input_keys=["ESM2-650M-L33", "GVP"])
    embeddings = EmbeddingOutput(
        embeddings=[torch.randn(10, 128), torch.randn(10, 128)],
        sources=["ESM2-650M-L33", "GVP"],
    )
    fused = fusion(embeddings)
    print(fused)
    # run python -m profuse.models.fusion.adaaf