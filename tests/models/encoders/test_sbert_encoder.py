import torch
import pytest
from profuse.models.encoders.go.sbert import SBertGOEncoder
from profuse.models.schema.inputs import BatchGOInput

def test_sbert_go_encoder_mock():
    # Skip if SBert loads fail — the real test is the API contract.
    # SBertGOEncoder requires a valid model_name for AutoTokenizer/AutoModel.
    # We mock the internals after construction.
    try:
        encoder = SBertGOEncoder(model_name="bert-base-uncased", freeze=True)
    except Exception:
        pytest.skip("Could not load bert-base-uncased model for testing")
    
    # Input
    descriptions = [["desc1", "desc2"], ["desc3", "desc1"]]  # Repeated desc1
    go_input = BatchGOInput(go_terms=[[], []], descriptions=descriptions)
    
    # First pass
    output1 = encoder(go_input)
    assert output1.embeddings.shape[0] == 2  # batch=2
    assert output1.embeddings.shape[1] == 2  # max 2 descriptions per sample
    
    # Check cache
    assert "desc1" in encoder._cache
