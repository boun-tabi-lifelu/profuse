import torch
import pytest
from profuse.models.prediction_heads.latent_projection import LatentProjectionHead
from profuse.models.schema.outputs import BatchEmbeddingOutput

def test_latent_projection_head():
    nb_classes = 5
    term_dim = 16
    protein_dim = 32
    latent_dim = 8
    
    terms_emb = torch.randn(nb_classes, term_dim)
    
    head = LatentProjectionHead(
        input_dim=protein_dim,
        label_dim=term_dim,
        latent_dim=latent_dim,
        hidden_dim=16
    )
    
    batch_size = 3
    protein_embeddings = torch.randn(batch_size, protein_dim)
    input_embeddings = BatchEmbeddingOutput(embeddings=protein_embeddings)
    label_input = BatchEmbeddingOutput(embeddings=terms_emb)
    
    # Forward
    output = head(input_embeddings, go_embeddings=label_input)
    assert output.logits.shape == (batch_size, nb_classes)
    assert output.probabilities.shape == (batch_size, nb_classes)
    
    # Forward with labels
    labels = torch.randint(0, 2, (batch_size, nb_classes)).float()
    # Note: labels arg in forward is optional and currently implemented to ignore or use if passed.
    # My implementation returns logits/probs regardless.
    output_with_labels = head(input_embeddings, labels=labels)
    assert output_with_labels.logits.shape == (batch_size, nb_classes)
