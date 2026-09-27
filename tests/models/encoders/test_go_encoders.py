import torch
import pytest
from profuse.models.encoders.go.simple import SimpleGOEncoder
from profuse.models.encoders.go.pretrained import PretrainedGOEncoder
from profuse.models.encoders.go.transformer_go import TransformerGOEncoder
from profuse.models.encoders.base import PrecomputedGOEncoder
from profuse.models.architectures.transformer import (
    TransformerEncoderArchitecture,
    TransformerDecoderArchitecture,
)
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


def test_pretrained_go_encoder_loads_parquet_archive_in_term2id_order(monkeypatch, tmp_path):
    from profuse.features.precomputed_store import BaseEmbeddingStore

    def fake_collect_dense_embeddings(**kwargs):
        assert kwargs["local_dir"] == tmp_path
        assert kwargs["id_column"] == "go_id"
        assert kwargs["embedding_column"] == "embedding"
        return (
            ["GO:0002", "GO:0001"],
            [torch.tensor([2.0, 2.0]), torch.tensor([1.0, 1.0])],
        )

    monkeypatch.setattr(
        BaseEmbeddingStore,
        "collect_dense_embeddings",
        staticmethod(fake_collect_dense_embeddings),
    )

    encoder = PretrainedGOEncoder(
        local_dir=tmp_path,
        term2id={"GO:0001": 0, "GO:0002": 1},
        id_column="go_id",
        embedding_column="embedding",
        freeze=True,
    )

    output = encoder(BatchGOInput(go_terms=[["GO:0001", "GO:0002"]]))

    assert output.embeddings.shape == (1, 2, 2)
    assert torch.allclose(output.embeddings[0, 0], torch.tensor([1.0, 1.0]))
    assert torch.allclose(output.embeddings[0, 1], torch.tensor([2.0, 2.0]))


def test_precomputed_go_encoder_reads_feature_tensor():
    encoder = PrecomputedGOEncoder(
        source_name="anc2vec",
        feature_key="anc2vec",
        output_dim=2,
    )
    embeddings = torch.tensor([[1.0, 1.0], [2.0, 2.0]])

    output = encoder(
        BatchGOInput(
            go_terms=[["GO:0001", "GO:0002"]],
            features={"anc2vec": embeddings},
        )
    )

    assert torch.equal(output.embeddings, embeddings)
    assert output.sources == ["anc2vec"]
    assert encoder.get_config() == {
        "feature_key": "anc2vec",
        "source_name": "anc2vec",
        "output_dim": 2,
    }


def test_precomputed_go_encoder_defaults_source_name_to_feature_key():
    encoder = PrecomputedGOEncoder(feature_key="go_vectors")

    assert encoder.source_name == "go_vectors"
    assert encoder.output_dim is None


def test_precomputed_go_embedding_featurizer_loads_features_in_term_order():
    from profuse.features.go_featurizer import PrecomputedGOEmbeddingFeaturizer

    class FakeStore:
        embedding_dim = 2

        def get_batch(self, ids):
            assert ids == ["GO:0001", "GO:0002"]
            return torch.tensor([[1.0, 1.0], [2.0, 2.0]])

    featurizer = PrecomputedGOEmbeddingFeaturizer(
        term2id={"GO:0001": 0, "GO:0002": 1},
        feature_key="anc2vec",
        deduplicate=True,
        store=FakeStore(),
    )
    go_input = BatchGOInput(go_terms=[["GO:0001", "GO:0002"], ["GO:0002"]])

    output = featurizer(go_input)

    assert output.descriptions is None
    assert output.features["term_order"] == ["GO:0001", "GO:0002"]
    assert torch.equal(
        output.features["anc2vec"],
        torch.tensor([[1.0, 1.0], [2.0, 2.0]]),
    )


# ── Transformer architecture tests ──────────────────────────────────────

def test_transformer_encoder_architecture():
    enc = TransformerEncoderArchitecture(
        input_dim=16, output_dim=32, num_heads=2, num_layers=1,
        dim_feedforward=64, dropout=0.0,
    )
    x = torch.randn(2, 5, 16)  # (B=2, L=5, D=16)
    out = enc(x)
    assert out.shape == (2, 5, 32)

def test_transformer_encoder_with_mask():
    enc = TransformerEncoderArchitecture(
        input_dim=16, output_dim=16, num_heads=2, num_layers=1,
        dim_feedforward=64, dropout=0.0,
    )
    x = torch.randn(2, 5, 16)
    mask = torch.tensor([[False, False, False, True, True],
                         [False, False, True, True, True]])  # True = ignored
    out = enc(x, src_key_padding_mask=mask)
    assert out.shape == (2, 5, 16)

def test_transformer_decoder_architecture():
    dec = TransformerDecoderArchitecture(
        input_dim=16, output_dim=32, memory_dim=24,
        num_heads=2, num_layers=1, dim_feedforward=64, dropout=0.0,
    )
    tgt = torch.randn(2, 4, 16)     # (B=2, T=4, D=16)
    memory = torch.randn(2, 6, 24)  # (B=2, S=6, D=24)
    out = dec(tgt, memory)
    assert out.shape == (2, 4, 32)

def test_transformer_encoder_gradient_flow():
    enc = TransformerEncoderArchitecture(
        input_dim=16, output_dim=16, num_heads=2, num_layers=1,
        dim_feedforward=32, dropout=0.0,
    )
    x = torch.randn(1, 3, 16, requires_grad=True)
    out = enc(x)
    assert out.requires_grad, "Output should be part of computation graph"
    loss = out.sum()
    loss.backward()
    # Check transformer internal parameters received gradients
    has_grad = any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in enc.parameters()
    )
    assert has_grad, "Encoder parameters should have non-zero gradients"


# ── TransformerGOEncoder tests ──────────────────────────────────────────

def test_transformer_go_encoder_basic():
    """Basic shape and source check for 1-D index input."""
    encoder = TransformerGOEncoder(
        num_embeddings=20, embedding_dim=16,
        num_heads=2, num_layers=1, dim_feedforward=32, dropout=0.0,
    )
    go_input = BatchGOInput(
        go_terms=[["a", "b", "c"]],
        features={"indices": torch.tensor([0, 5, 10], dtype=torch.long)},
    )
    output = encoder(go_input)
    assert output.embeddings.shape == (3, 16)  # (C, D)
    assert output.sources == ["transformer_go_embedding"]

def test_transformer_go_encoder_batched():
    """2-D (B, N) index input."""
    encoder = TransformerGOEncoder(
        num_embeddings=20, embedding_dim=16,
        num_heads=2, num_layers=1, dim_feedforward=32, dropout=0.0,
    )
    indices = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.long)  # (B=2, N=3)
    go_input = BatchGOInput(
        go_terms=[["a", "b", "c"], ["d", "e", "f"]],
        features={"indices": indices},
    )
    output = encoder(go_input)
    assert output.embeddings.shape == (2, 3, 16)  # (B, N, D)

def test_transformer_go_encoder_with_output_projection():
    """Verify output_dim projection works."""
    encoder = TransformerGOEncoder(
        num_embeddings=20, embedding_dim=16, output_dim=32,
        num_heads=2, num_layers=1, dim_feedforward=32, dropout=0.0,
    )
    go_input = BatchGOInput(
        go_terms=[["a"]],
        features={"indices": torch.tensor([0, 1], dtype=torch.long)},
    )
    output = encoder(go_input)
    assert output.embeddings.shape == (2, 32)  # (C, output_dim)
    assert encoder.output_dim == 32

def test_transformer_go_encoder_gradient_flow():
    """Verify gradients flow through the transformer encoder."""
    encoder = TransformerGOEncoder(
        num_embeddings=10, embedding_dim=8,
        num_heads=2, num_layers=1, dim_feedforward=16, dropout=0.0,
    )
    go_input = BatchGOInput(
        go_terms=[["a", "b"]],
        features={"indices": torch.tensor([0, 1], dtype=torch.long)},
    )
    output = encoder(go_input)
    assert output.embeddings.requires_grad, "Output should be part of computation graph"

    loss = output.embeddings.sum()
    loss.backward()

    # Check that transformer internal parameters received gradients
    has_grad = any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in encoder.transformer.parameters()
    )
    assert has_grad, "Transformer parameters should have non-zero gradients"
