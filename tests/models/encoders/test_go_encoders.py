import torch
import pytest
from profuse.models.encoders.go.simple import SimpleGOEncoder
from profuse.models.encoders.go.pretrained import PretrainedGOEncoder
from profuse.models.schema.inputs import BatchGOInput

def test_simple_go_encoder():
    num_embeddings = 10
    embedding_dim = 5
    encoder = SimpleGOEncoder(num_embeddings=num_embeddings, embedding_dim=embedding_dim)
    
    # Simulate what OneHotGOFeaturizer would produce:
    # features["indices"] = LongTensor of GO term indices
    batch_input = BatchGOInput(
        go_terms=[["1", "3"], ["2"]],
        features={"indices": torch.tensor([1, 2, 3], dtype=torch.long)},  # 3 unique terms
    )
    
    output = encoder(batch_input)
    
    # Output shape: (num_unique_terms, embedding_dim)
    assert output.embeddings.shape == (3, embedding_dim)
    assert output.sources == ["simple_go_embedding"]

def test_pretrained_go_encoder():
    embeddings = torch.randn(10, 5)
    encoder = PretrainedGOEncoder(embeddings=embeddings, freeze=True)
    
    go_terms = [["0", "9"], ["5"]]
    batch_input = BatchGOInput(go_terms=go_terms)
    
    output = encoder(batch_input)
    
    assert torch.allclose(output.embeddings[0, 0], embeddings[0])
    assert torch.allclose(output.embeddings[0, 1], embeddings[9])
    assert torch.allclose(output.embeddings[1, 0], embeddings[5])
    
    assert output.embeddings.shape == (2, 2, 5)
    assert output.sources == ["pretrained_go_embedding"]
