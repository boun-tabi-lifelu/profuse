from typing import Dict, Any, Optional
import torch
import torch.nn as nn
from profuse.models.encoders.base import BaseGOEncoder
from profuse.models.schema.inputs import BatchGOInput
from profuse.models.schema.outputs import BatchGOEmbeddingOutput

class PretrainedGOEncoder(BaseGOEncoder):
    """
    A GO encoder that uses a pretrained embedding matrix.
    Useful when you have precomputed embeddings for all GO terms (e.g., from Node2Vec).
    """

    def __init__(self, embeddings: torch.Tensor, freeze: bool = True, **kwargs):
        """
        Args:
            embeddings: Tensor of shape (num_embeddings, embedding_dim)
            freeze: Whether to freeze the embeddings
        """
        super().__init__(**kwargs)
        self.embedding = nn.Embedding.from_pretrained(embeddings, freeze=freeze)
        self.num_embeddings = embeddings.shape[0]
        self.embedding_dim = embeddings.shape[1]

    def forward(self, go_input: BatchGOInput) -> BatchGOEmbeddingOutput:
        # Similar logic to SimpleGOEncoder, expecting integer IDs in go_terms
        
        batch_size = len(go_input.go_terms)
        max_len = max(len(x) for x in go_input.go_terms)
        
        device = self.embedding.weight.device
        padded_indices = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
        # We can use a mask if we want to return it or use it for pooling later
        
        for i, go_list in enumerate(go_input.go_terms):
            idx = [int(x) for x in go_list]
            l = len(idx)
            if l > 0:
                padded_indices[i, :l] = torch.tensor(idx, dtype=torch.long, device=device)
        
        embeddings = self.embedding(padded_indices) # (B, L, D)

        return BatchGOEmbeddingOutput(
            embeddings=embeddings,
            sources=["pretrained_go_embedding"]
        )

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        # Not saving the huge embedding tensor in config, maybe just shape
        config.update({
            "num_embeddings": self.num_embeddings,
            "embedding_dim": self.embedding_dim,
            "freeze": not self.embedding.weight.requires_grad
        })
        return config
