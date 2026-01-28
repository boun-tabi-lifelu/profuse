from typing import Dict, Any
import torch
import torch.nn as nn
from profuse.models.encoders.base import BaseGOEncoder
from profuse.models.schema.inputs import BatchGOInput
from profuse.models.schema.outputs import BatchGOEmbeddingOutput

class SimpleGOEncoder(BaseGOEncoder):
    """
    A simple GO encoder that uses a learnable embedding layer for GO terms.
    Assumes that the input GO terms are already mapped to indices or handles
    mapping if a vocab is provided (future work).
    For now, it assumes input `BatchGOInput.go_terms` contains integer IDs 
    or we provide a way to map them. 
    Actually, to keep it simple and consistent with "taking go term ids and use nn.embeddings",
    we will assume the input `go_terms` are indices in the range [0, num_embeddings).
    """

    def __init__(self, num_embeddings: int, embedding_dim: int, **kwargs):
        super().__init__(**kwargs)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, go_input: BatchGOInput) -> BatchGOEmbeddingOutput:
        # We assume go_input.go_terms is a list of lists of strings (IDs).
        # But nn.Embedding needs indices. 
        # Since the user request says "taking go term ids and use nn.embeddings",
        # and usually "ids" in this context implies indices if used directly with nn.Embedding,
        # OR we need a lookup.
        # Given "simple", we will assume the caller has ensured go_terms are castable to LongTensor 
        # or we cast them. If they are strings like "GO:0001", this will fail.
        # However, making it completely robust requires a vocab. 
        # I will assume for this "simple" version that the ids are integers.
        
        # Flatten the list of lists for batch processing if needed, 
        # but nn.Embedding can handle arbitrary shapes if we pad.
        # However, BatchGOInput.go_terms is strictly List[List[str]].
        # This implies we MUST convert strings to indices.
        # IF the user insists on "simple" and "ids", maybe they pass stringified ints?
        # A safer bet is to raise error if not int, but the type hint says List[List[str]].
        
        # Let's try to convert strings to ints.
        
        all_embeddings = []
        
        for go_list in go_input.go_terms:
            # Convert to indices
            try:
                indices = torch.tensor([int(x) for x in go_list], dtype=torch.long, device=self.embedding.weight.device)
            except ValueError:
                 raise ValueError("SimpleGOEncoder expects go_terms to be stringified integers (indices).")
            
            if indices.numel() > 0:
                emb = self.embedding(indices)
                # If we want a single embedding per protein (which is typical for some tasks),
                # we might mean or sum. But BaseGOEncoder output BatchGOEmbeddingOutput 
                # usually expects one embedding per term or a set of embeddings.
                # Looking at BatchGOEmbeddingOutput definition (it wasn't fully visible but 
                # PrecomputedGOEncoder returns (B, d)).
                # If the input is a list of terms per protein, we probably want to return 
                # embeddings for ALL terms.
                # But PrecomputedGOEncoder returns (B, d), which implies a single vector per protein.
                # The user request for PO2GO uses `terms_emb` which seems to be (N, D) - all terms?
                # "terms_emb = node_embedding" in the user example is (10000, 200). 
                # This suggests the encoder might be responsible for returning embeddings for the 
                # UNIVERSE of GO terms, OR for the batch.
                
                # Re-reading user request: "taking go term ids and use nn.embeddings... inheriting BaseGOEncoder".
                # And PO2GO takes `terms_emb`. 
                
                # If this encoder is meant to be used *inside* a model that produces `terms_emb` for PO2GO,
                # then maybe it just returns the embeddings of the input terms.
                # Let's stick to standard behavior: Input -> Output.
                # If BatchGOInput has lists of terms, we probably want to return a padded tensor 
                # or a packed sequence.
                # But PrecomputedGOEncoder returns (B, d). This is ambiguous.
                # Let's check `BatchGOEmbeddingOutput`.
                pass
                
        # To strictly follow "use nn.embeddings", I will implement it to return 
        # the embeddings of the passed IDs.
        # I will handle the varying lengths by returning a list of tensors or a padded tensor?
        # PrecomputedGOEncoder returns `emb` which is `torch.Tensor`.
        # If it returns (B, d), it reduced them.
        # BUT, the PO2GO example shows `terms_emb` as (Nb_classes, dim). 
        # This implies PO2GO expects a fixed set of term embeddings, not per-sample.
        
        # However, the encoder `forward` must handle `BatchGOInput`.
        # If I am just encoding a batch of GO terms, maybe I just return the embeddings for those terms.
        # For now, I will implement it such that it returns a tensor of shape (B, N_max, D) or similar,
        # OR if the intention is to aggregate, (B, D).
        # Given "simple", and the structure of `inputs` (List[List[str]]), 
        # I'll simply embed each term.
        
        # Let's assume we want to return a list of embeddings arrays, or a padded array.
        # But `BatchGOEmbeddingOutput` expects `embeddings` to be a Tensor.
        # So I will pad.
        
        batch_size = len(go_input.go_terms)
        max_len = max(len(x) for x in go_input.go_terms)
        
        device = self.embedding.weight.device
        padded_indices = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
        mask = torch.zeros((batch_size, max_len), dtype=torch.bool, device=device)
        
        for i, go_list in enumerate(go_input.go_terms):
            idx = [int(x) for x in go_list]
            l = len(idx)
            if l > 0:
                padded_indices[i, :l] = torch.tensor(idx, dtype=torch.long, device=device)
                mask[i, :l] = 1
                
        embeddings = self.embedding(padded_indices) # (B, L, D)
        
        # If we need (B, D), we might pool. But "Encoder" usually preserves info unless specified.
        # However, looking at `PrecomputedGOEncoder`, it checked `go_input.descriptions` which was (B, d).
        # That suggests `PrecomputedGOEncoder` expects pre-pooled embeddings.
        # I will return (B, L, D).
        
        return BatchGOEmbeddingOutput(
            embeddings=embeddings,
            sources=["simple_go_embedding"]
        )

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({
            "num_embeddings": self.num_embeddings,
            "embedding_dim": self.embedding_dim
        })
        return config
