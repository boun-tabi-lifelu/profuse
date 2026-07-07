"""Shared fixtures for model tests."""

import pytest


@pytest.fixture(autouse=True)
def _patch_external_loaders_for_model_parity(request, monkeypatch):
    if request.node.get_closest_marker("model_parity") is None:
        return

    import torch

    class _DummyESMAlphabet:
        def get_batch_converter(self):
            def _converter(data):
                return None, None, torch.zeros(len(data), 4, dtype=torch.long)

            return _converter

    class _DummyESMModel(torch.nn.Module):
        def forward(self, *args, **kwargs):
            return {"representations": {6: torch.zeros(1, 4, 320)}}

    class _DummyTokenizer:
        def __call__(self, texts, **kwargs):
            return {
                "input_ids": torch.zeros(len(texts), 4, dtype=torch.long),
                "attention_mask": torch.ones(len(texts), 4, dtype=torch.long),
            }

    class _DummyHFModel(torch.nn.Module):
        def forward(self, input_ids=None, attention_mask=None, **kwargs):
            batch = input_ids.shape[0] if input_ids is not None else 1
            seq_len = input_ids.shape[1] if input_ids is not None else 4
            hidden = torch.zeros(batch, seq_len, 768)
            return type("_DummyOutput", (), {"last_hidden_state": hidden})()

    monkeypatch.setattr(
        "profuse.models.encoders.sequence.esm.ESMArchitecture._load_esm_model",
        lambda self: (_DummyESMModel(), _DummyESMAlphabet()),
    )
    monkeypatch.setattr(
        "profuse.models.encoders.go.sbert.AutoTokenizer.from_pretrained",
        lambda *args, **kwargs: _DummyTokenizer(),
    )
    monkeypatch.setattr(
        "profuse.models.encoders.go.sbert.AutoModel.from_pretrained",
        lambda *args, **kwargs: _DummyHFModel(),
    )
