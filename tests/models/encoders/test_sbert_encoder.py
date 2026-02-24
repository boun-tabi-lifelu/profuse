import torch
import pytest
from types import SimpleNamespace
from profuse.models.encoders.go.sbert import SBertGOEncoder
import profuse.models.encoders.go.sbert as sbert_module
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


class _DummyTokenizer:
    def __call__(
        self,
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512,
    ):
        batch_size = len(texts)
        seq_len = 4
        return {
            "input_ids": torch.ones((batch_size, seq_len), dtype=torch.long),
            "attention_mask": torch.ones((batch_size, seq_len), dtype=torch.long),
        }


class _DummyModel(torch.nn.Module):
    def __init__(self, hidden_size=6):
        super().__init__()
        self.hidden_size = hidden_size
        # Keep at least one parameter so encoder device detection works as expected.
        self.anchor = torch.nn.Parameter(torch.zeros(1))

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        batch_size, seq_len = input_ids.shape
        hidden = torch.arange(
            batch_size * seq_len * self.hidden_size,
            device=input_ids.device,
            dtype=torch.float32,
        ).reshape(batch_size, seq_len, self.hidden_size)
        return SimpleNamespace(last_hidden_state=hidden)


def test_sbert_go_encoder_builds_descriptions_from_go_terms(monkeypatch):
    monkeypatch.setattr(
        sbert_module.AutoTokenizer,
        "from_pretrained",
        lambda *args, **kwargs: _DummyTokenizer(),
    )
    monkeypatch.setattr(
        sbert_module.AutoModel,
        "from_pretrained",
        lambda *args, **kwargs: _DummyModel(hidden_size=6),
    )

    encoder = SBertGOEncoder(
        model_name="dummy-sbert",
        freeze=True,
        use_cache=True,
        term2desc={"GO:0001": "desc-one", "GO:0002": "desc-two"},
    )
    go_input = BatchGOInput(
        go_terms=[["GO:0001", "GO:0002"], ["GO:0002"]],
        descriptions=None,
    )

    output = encoder(go_input)

    assert output.embeddings.shape == (2, 2, 6)
    assert set(encoder._cache) == {"desc-one", "desc-two"}
