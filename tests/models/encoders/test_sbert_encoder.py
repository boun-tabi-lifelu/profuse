import torch
import pytest
from profuse.models.encoders.go.sbert import SBertGOEncoder
from profuse.models.schema.inputs import BatchGOInput

def test_sbert_go_encoder_mock():
    # We mock SBERT/Transformers because we don't want to download models in CI/Test
    # However, for local dev, user might want to run it.
    # We can skip if dependencies not found or mock.
    
    # Let's mock the internal model
    encoder = SBertGOEncoder(model_name="dummy", use_sbert=False) # Helper to avoid loading real SBERT
    
    # Mocking attributes manually for test
    encoder.use_sbert = False
    class MockTokenizer:
        def __call__(self, text, **kwargs):
            return {"input_ids": torch.zeros(len(text), 5), "attention_mask": torch.ones(len(text), 5)}
    
    class MockModel(torch.nn.Module):
        def forward(self, input_ids, **kwargs):
            return type('Output', (), {'last_hidden_state': torch.randn(len(input_ids), 5, 10)})()
    
    encoder.tokenizer = MockTokenizer()
    encoder.model = MockModel()
    
    # Input
    descriptions = [["desc1", "desc2"], ["desc3", "desc1"]] # Repeated desc1
    go_input = BatchGOInput(go_terms=[[], []], descriptions=descriptions)
    
    # First pass
    output1 = encoder(go_input)
    assert output1.embeddings.shape == (2, 2, 10)
    
    # Check cache
    assert "desc1" in encoder._cache
    
    # Check that repeated "desc1" points to same value (conceptually)
    # Since we mocked the model, actual values might be random if we recalled forward.
    # But with cache, it should use the stored one.
