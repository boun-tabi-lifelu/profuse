from types import SimpleNamespace

import pytest
import torch

from profuse.models.encoders.go.sbert import SBertGOEncoder
import profuse.models.encoders.go.sbert as sbert_module
from profuse.models.schema.inputs import BatchGOInput


class _DummyTokenizer:
    def __init__(self, masks=None):
        self.masks = masks
        self.calls = []

    def __call__(
        self,
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512,
    ):
        self.calls.append(list(texts))
        batch_size = len(texts)
        masks = self.masks or [[1, 1, 1, 1] for _ in range(batch_size)]
        seq_len = max(len(mask) for mask in masks)
        attention_mask = torch.zeros((batch_size, seq_len), dtype=torch.long)
        for i, mask in enumerate(masks):
            attention_mask[i, : len(mask)] = torch.tensor(mask, dtype=torch.long)
        return {
            "input_ids": torch.ones((batch_size, seq_len), dtype=torch.long),
            "attention_mask": attention_mask,
        }


class _DummyModel(torch.nn.Module):
    def __init__(self, hidden_size=6, hidden_states=None):
        super().__init__()
        self.hidden_size = hidden_size
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.hidden_states = hidden_states
        # Keep at least one parameter so encoder device detection works as expected.
        self.anchor = torch.nn.Parameter(torch.zeros(1))

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        batch_size, seq_len = input_ids.shape
        if self.hidden_states is not None:
            return SimpleNamespace(last_hidden_state=self.hidden_states.to(input_ids.device))
        hidden = torch.arange(
            batch_size * seq_len * self.hidden_size,
            device=input_ids.device,
            dtype=torch.float32,
        ).reshape(batch_size, seq_len, self.hidden_size)
        return SimpleNamespace(last_hidden_state=hidden)


@pytest.fixture
def install_dummy_hf(monkeypatch):
    created = {}

    def _install(tokenizer=None, model=None):
        tokenizer = tokenizer or _DummyTokenizer()
        model = model or _DummyModel(hidden_size=6)
        created["tokenizer"] = tokenizer
        created["model"] = model
        monkeypatch.setattr(
            sbert_module.AutoTokenizer,
            "from_pretrained",
            lambda *args, **kwargs: tokenizer,
        )
        monkeypatch.setattr(
            sbert_module.AutoModel,
            "from_pretrained",
            lambda *args, **kwargs: model,
        )
        return created

    return _install


def test_mean_pool_discards_padding_tokens():
    encoder = SBertGOEncoder.__new__(SBertGOEncoder)
    hidden_states = torch.tensor(
        [
            [[1.0, 10.0], [3.0, 30.0], [1000.0, 1000.0]],
            [[2.0, 20.0], [1000.0, 1000.0], [1000.0, 1000.0]],
        ]
    )
    attention_mask = torch.tensor([[1, 1, 0], [1, 0, 0]])

    pooled = encoder._mean_pool(hidden_states, attention_mask)

    assert torch.allclose(pooled[0], torch.tensor([2.0, 20.0]))
    assert torch.allclose(pooled[1], torch.tensor([2.0, 20.0]))


def test_forward_uses_attention_mask_when_pooling_tokenized_descriptions(install_dummy_hf):
    tokenizer = _DummyTokenizer(masks=[[1, 1, 0], [1, 0, 0]])
    model = _DummyModel(
        hidden_size=2,
        hidden_states=torch.tensor(
            [
                [[1.0, 10.0], [3.0, 30.0], [999.0, 999.0]],
                [[2.0, 20.0], [999.0, 999.0], [999.0, 999.0]],
            ]
        ),
    )
    install_dummy_hf(tokenizer=tokenizer, model=model)
    encoder = SBertGOEncoder(
        model_name="dummy-sbert",
        model_type="bert",
        freeze=True,
        use_cache=False,
    )

    output = encoder(
        BatchGOInput(
            go_terms=[["GO:0001", "GO:0002"]],
            descriptions=[["first description", "second description"]],
        )
    )

    assert output.embeddings.shape == (1, 2, 2)
    assert torch.allclose(output.embeddings[0, 0], torch.tensor([2.0, 20.0]))
    assert torch.allclose(output.embeddings[0, 1], torch.tensor([2.0, 20.0]))


def test_sbert_go_encoder_builds_descriptions_from_go_terms(monkeypatch):
    tokenizer = _DummyTokenizer()
    monkeypatch.setattr(sbert_module.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: tokenizer)
    monkeypatch.setattr(sbert_module.AutoModel, "from_pretrained", lambda *args, **kwargs: _DummyModel(hidden_size=6))

    encoder = SBertGOEncoder(
        model_name="dummy-sbert",
        model_type="bert",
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
    assert tokenizer.calls == [["desc-one", "desc-two", "desc-two"]]


def test_sbert_go_encoder_loads_descriptions_from_obo_path(monkeypatch, install_dummy_hf):
    install_dummy_hf()
    calls = []

    def fake_load_term2desc(obo_path):
        calls.append(obo_path)
        return {"GO:0008150": "biological_process", "GO:0003674": "molecular_function"}

    monkeypatch.setattr(sbert_module, "load_term2desc_from_obo", fake_load_term2desc)
    encoder = SBertGOEncoder(
        model_name="dummy-sbert",
        model_type="bert",
        freeze=True,
        use_cache=True,
        obo_path="/tmp/go-basic.obo",
    )

    output = encoder(
        BatchGOInput(
            go_terms=[["GO:0008150", "GO:0003674"], ["GO:9999999"]],
            descriptions=None,
        )
    )

    assert calls == ["/tmp/go-basic.obo"]
    assert output.embeddings.shape == (2, 2, 6)
    assert set(encoder._cache) == {
        "biological_process",
        "molecular_function",
        "unknown",
    }


def test_sbert_go_encoder_prefers_explicit_descriptions_over_term_lookup(install_dummy_hf):
    created = install_dummy_hf()
    encoder = SBertGOEncoder(
        model_name="dummy-sbert",
        model_type="bert",
        freeze=True,
        use_cache=True,
        term2desc={"GO:0001": "from-term-map"},
    )

    encoder(
        BatchGOInput(
            go_terms=[["GO:0001"]],
            descriptions=[["explicit description"]],
        )
    )

    assert created["tokenizer"].calls == [["explicit description"]]
    assert set(encoder._cache) == {"explicit description"}


def test_sbert_go_encoder_deduplicate_prefers_explicit_descriptions(install_dummy_hf):
    created = install_dummy_hf()
    encoder = SBertGOEncoder(
        model_name="dummy-sbert",
        model_type="bert",
        freeze=True,
        use_cache=True,
        term2desc={"GO:0001": "from-term-map"},
        deduplicate_terms=True,
    )

    output = encoder(
        BatchGOInput(
            go_terms=[["GO:0001"], ["GO:0001"]],
            descriptions=[["explicit description"], ["ignored duplicate description"]],
        )
    )

    assert output.embeddings.shape == (1, 6)
    assert output.term_ids == [["GO:0001"]]
    assert created["tokenizer"].calls == [["explicit description"]]
    assert set(encoder._cache) == {"explicit description"}


def test_sbert_go_encoder_deduplicates_shared_candidate_terms(monkeypatch):
    tokenizer = _DummyTokenizer()
    monkeypatch.setattr(sbert_module.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: tokenizer)
    monkeypatch.setattr(sbert_module.AutoModel, "from_pretrained", lambda *args, **kwargs: _DummyModel(hidden_size=6))

    encoder = SBertGOEncoder(
        model_name="dummy-sbert",
        model_type="bert",
        freeze=True,
        use_cache=True,
        term2desc={"GO:0001": "desc-one", "GO:0002": "desc-two"},
        deduplicate_terms=True,
    )
    go_input = BatchGOInput(
        go_terms=[["GO:0001", "GO:0002"], ["GO:0001", "GO:0002"]],
        descriptions=None,
    )

    output = encoder(go_input)

    assert output.embeddings.shape == (2, 6)
    assert set(encoder._cache) == {"desc-one", "desc-two"}
    assert output.term_ids == [["GO:0001", "GO:0002"]]
    assert tokenizer.calls == [["desc-one", "desc-two"]]
