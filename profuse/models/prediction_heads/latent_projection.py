from typing import Dict, Any, Optional, Union
import torch
import torch.nn as nn
from .base import BasePredictionHead
from ..schema.outputs import BatchAnnotationOutput, BatchEmbeddingOutput

class LatentProjectionHead(BasePredictionHead):
    """
    A generic prediction head that projects protein embeddings and label (GO term) embeddings 
    into a shared latent space to compute compatibility scores.
    """
    def __init__(self,
                 input_dim: int = 1280,
                 label_dim: int = 768,
                 latent_dim: int = 768,
                 hidden_dim: int = 1280,
                 dropout: float = 0.2,
                 **kwargs
                 ):
        super().__init__()
        
        self.input_dim = input_dim
        self.label_dim = label_dim
        self.latent_dim = latent_dim
        
        self.protein_projector = self._init_projector(
            input_dim, latent_dim, hidden_dim, hidden_dim, dropout
        )
        
        self.label_projector = nn.Linear(label_dim, latent_dim)

    def _init_projector(self, in_dim, out_dim, temp_dim=1024, norm_dim=1024, drop=0.):
        return nn.Sequential(
            nn.Linear(in_dim, temp_dim),
            nn.BatchNorm1d(norm_dim),
            nn.ReLU(),
            nn.Dropout(drop),
            nn.Linear(temp_dim, out_dim),
        )

    def forward(self, embeddings: BatchEmbeddingOutput, go_embeddings: Optional[BatchEmbeddingOutput] = None, **kwargs) -> BatchAnnotationOutput:
        if go_embeddings is None:
            raise ValueError("LatentProjectionHead requires 'go_embeddings' to be passed.")

        # x: (B, input_dim)
        x_emb = embeddings.embeddings 
        if isinstance(x_emb, list):
             x_emb = x_emb if torch.is_tensor(x_emb) else torch.stack(x_emb)
             
        # y: (C, label_dim) OR (B, N, label_dim)
        y_emb = go_embeddings.embeddings
        if isinstance(y_emb, list):
             y_emb = y_emb if torch.is_tensor(y_emb) else torch.stack(y_emb)
        
        # Project proteins: (B, latent_dim)
        x = self.protein_projector(x_emb)
        
        # Project labels: (C, latent_dim) OR (B, N, latent_dim)
        y = self.label_projector(y_emb)
        
        if y.dim() == 2:
            # Global candidates: (B, latent) @ (latent, C) -> (B, C)
            scores = torch.matmul(x, y.T)
        elif y.dim() == 3:
            # Per-sample candidates: (B, latent) vs (B, N, latent)
            # We want dot product for each n in N for corresponding b in B.
            # (B, 1, latent) * (B, N, latent) -> (B, N, latent) --sum--> (B, N)
            # x.unsqueeze(1): (B, 1, latent)
            # y: (B, N, latent)
            # elementwise mult -> sum over latent
            scores = torch.sum(x.unsqueeze(1) * y, dim=-1)
        else:
            raise ValueError(f"Unexpected shape for label embeddings: {y.shape}")
        
        return BatchAnnotationOutput(
            logits=scores,
            probabilities=torch.sigmoid(scores)
        )

    def get_config(self) -> Dict[str, Any]:
        return {
            "input_dim": self.input_dim,
            "label_dim": self.label_dim,
            "latent_dim": self.latent_dim,
        }