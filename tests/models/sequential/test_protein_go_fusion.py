import torch
import pytest
import torch.nn as nn
from omegaconf import OmegaConf
from profuse.models.sequential.protein_go_fusion import ProteinGOFusion
from profuse.models.fusion.latent_fusion import LatentFusion
from profuse.models.prediction_heads.classifier import FunctionPredictionHead
from profuse.models.encoders.base import (
    BaseProteinEncoder,
    BaseGOEncoder,
    PrecomputedGOEncoder,
    PrecomputedProteinEncoder,
)
from profuse.models.pooling.base import ReducePooling
from profuse.models.schema.inputs import BatchProteinInput, BatchGOInput
from profuse.models.schema.outputs import BatchResidueEmbeddingOutput, BatchGOEmbeddingOutput


class MockProteinEncoder(BaseProteinEncoder):
    """Produces fake residue embeddings of shape (B, L=10, output_dim)."""
    def __init__(self, output_dim=32):
        super().__init__()
        self.output_dim = output_dim
        self.dummy = nn.Linear(1, 1)  # needs at least one param

    def forward(self, protein_input):
        B = len(protein_input.sequences)
        seq_len = 10
        emb = torch.randn(B, seq_len, self.output_dim)
        return BatchResidueEmbeddingOutput(embeddings=emb)

    def get_config(self):
        return {"output_dim": self.output_dim}


class MockGOEncoder(BaseGOEncoder):
    """Produces fake GO term embeddings of shape (C, output_dim) for unique candidates."""
    def __init__(self, output_dim=16):
        super().__init__()
        self.output_dim = output_dim
        self.dummy = nn.Linear(1, 1)

    def forward(self, go_input):
        # Deduplicate GO terms across the batch → global candidate set
        unique_terms = list(dict.fromkeys(
            t for terms in go_input.go_terms for t in terms
        ))
        C = len(unique_terms)
        emb = torch.randn(C, self.output_dim)
        return BatchGOEmbeddingOutput(embeddings=emb)

    def get_config(self):
        return {"output_dim": self.output_dim}


class MarkingProteinFeaturiser(nn.Module):
    def forward(self, protein_input):
        protein_input.features = {"featurised": True}
        return protein_input


def test_protein_go_fusion_integration():
    """Test end-to-end ProteinGOFusion: encoders → LatentFusion → FunctionPredictionHead."""
    protein_dim = 32
    label_dim = 16
    latent_dim = 8
    num_candidates = 5

    protein_encoder = MockProteinEncoder(output_dim=protein_dim)
    go_encoder = MockGOEncoder(output_dim=label_dim)

    fusion = LatentFusion(
        latent_dim=latent_dim,
        hidden_dims=[24],
        dropout=0.1,
        protein_dim=protein_dim,
        label_dim=label_dim,
    )

    head = FunctionPredictionHead(
        input_dim=num_candidates,
        output_dim=num_candidates,
        hidden_dims=[16],
    )

    model = ProteinGOFusion(
        protein_encoder=protein_encoder,
        go_encoder=go_encoder,
        fusion=fusion,
        head=head,
    )

    # Forward pass
    p_input = BatchProteinInput(sequences=["ACDEFGHIKLM", "NOPQRSTVWY"])
    go_terms = [["GO:0001", "GO:0002", "GO:0003", "GO:0004", "GO:0005"]] * 2
    descs = [["d1", "d2", "d3", "d4", "d5"]] * 2
    g_input = BatchGOInput(go_terms=go_terms, descriptions=descs)

    output = model(protein_input=p_input, go_input=g_input)

    assert output.logits.shape == (2, num_candidates), (
        f"Expected (2, {num_candidates}), got {output.logits.shape}"
    )


def test_protein_go_fusion_accepts_protein_featuriser():
    protein_dim = 32
    label_dim = 16
    num_candidates = 5

    class FeatureCheckingProteinEncoder(MockProteinEncoder):
        def forward(self, protein_input):
            assert protein_input.features == {"featurised": True}
            return super().forward(protein_input)

    model = ProteinGOFusion(
        protein_encoder=FeatureCheckingProteinEncoder(output_dim=protein_dim),
        go_encoder=MockGOEncoder(output_dim=label_dim),
        fusion=LatentFusion(
            latent_dim=8,
            hidden_dims=[24],
            protein_dim=protein_dim,
            label_dim=label_dim,
            pre_norm="ln",
        ),
        head=FunctionPredictionHead(
            input_dim=num_candidates,
            output_dim=num_candidates,
            hidden_dims=[16],
        ),
        featuriser=MarkingProteinFeaturiser(),
    )

    p_input = BatchProteinInput(sequences=["ACDEFGHIKLM"])
    g_input = BatchGOInput(go_terms=[[f"GO:{i:04d}" for i in range(num_candidates)]])

    output = model(protein_input=p_input, go_input=g_input)
    assert output.logits.shape == (1, num_candidates)


def test_latent_fusion_standalone():
    """Test LatentFusion in isolation with 2D and 3D label shapes."""
    from profuse.models.schema.outputs import EmbeddingOutput

    protein_dim, label_dim, latent_dim = 32, 16, 8
    B, C = 4, 10

    fusion = LatentFusion(
        latent_dim=latent_dim,
        hidden_dims=[24],
        protein_dim=protein_dim,
        label_dim=label_dim,
    )

    # 2D labels: (C, label_dim) — global candidates
    prot = EmbeddingOutput(embeddings=torch.randn(B, protein_dim))
    labels = EmbeddingOutput(embeddings=torch.randn(C, label_dim))
    out = fusion(prot, label_embeddings=labels)
    assert out.embeddings.shape == (B, C)

    # 3D labels: (B, N, label_dim) — per-sample candidates
    N = 5
    labels_3d = EmbeddingOutput(embeddings=torch.randn(B, N, label_dim))
    out_3d = fusion(prot, label_embeddings=labels_3d)
    assert out_3d.embeddings.shape == (B, N)


def test_onehot_go_featurizer():
    """Test OneHotGOFeaturizer maps string GO terms to index tensor."""
    from profuse.features.go_featurizer import OneHotGOFeaturizer

    term2id = {"GO:0001": 0, "GO:0002": 1, "GO:0003": 2, "GO:0004": 3, "GO:0005": 4}
    featurizer = OneHotGOFeaturizer(term2id=term2id)

    go_input = BatchGOInput(
        go_terms=[["GO:0001", "GO:0002", "GO:0003"], ["GO:0003", "GO:0004", "GO:0005"]],
    )
    result = featurizer(go_input)

    assert result.features is not None
    assert "indices" in result.features
    assert "term_order" in result.features
    # 5 unique terms across the batch
    assert result.features["indices"].shape == (5,)
    assert len(result.features["term_order"]) == 5
    # Check values match the vocab
    expected_terms = ["GO:0001", "GO:0002", "GO:0003", "GO:0004", "GO:0005"]
    assert result.features["term_order"] == expected_terms
    assert result.features["indices"].tolist() == [0, 1, 2, 3, 4]


def test_simple_go_encoder_with_features():
    """Test SimpleGOEncoder reads from features['indices']."""
    from profuse.models.encoders.go.simple import SimpleGOEncoder

    num_terms, emb_dim = 10, 16
    encoder = SimpleGOEncoder(num_embeddings=num_terms, embedding_dim=emb_dim)

    # Simulate what OneHotGOFeaturizer produces
    go_input = BatchGOInput(
        go_terms=[["0", "1", "2"]],  # not used by encoder
        features={"indices": torch.tensor([0, 3, 7], dtype=torch.long)},
    )
    output = encoder(go_input)
    assert output.embeddings.shape == (3, emb_dim)


def test_protein_go_fusion_with_go_featuriser():
    """Full integration: ProteinGOFusion with OneHotGOFeaturizer + SimpleGOEncoder + LatentFusion."""
    from profuse.features.go_featurizer import OneHotGOFeaturizer
    from profuse.models.encoders.go.simple import SimpleGOEncoder

    protein_dim = 32
    embedding_dim = 16
    latent_dim = 8
    num_candidates = 5

    term2id = {f"GO:{i:04d}": i for i in range(num_candidates)}

    protein_encoder = MockProteinEncoder(output_dim=protein_dim)
    go_featuriser = OneHotGOFeaturizer(term2id=term2id)
    go_encoder = SimpleGOEncoder(num_embeddings=num_candidates, embedding_dim=embedding_dim)

    fusion = LatentFusion(
        latent_dim=latent_dim,
        hidden_dims=[24],
        protein_dim=protein_dim,
        label_dim=embedding_dim,
    )

    head = FunctionPredictionHead(
        input_dim=num_candidates,
        output_dim=num_candidates,
        hidden_dims=[16],
    )

    model = ProteinGOFusion(
        protein_encoder=protein_encoder,
        go_encoder=go_encoder,
        go_featuriser=go_featuriser,
        fusion=fusion,
        head=head,
    )

    p_input = BatchProteinInput(sequences=["ACDEFGHIKLM", "NOPQRSTVWY"])
    go_terms = [[f"GO:{i:04d}" for i in range(num_candidates)]] * 2
    g_input = BatchGOInput(go_terms=go_terms)

    output = model(protein_input=p_input, go_input=g_input)

    assert output.logits.shape == (2, num_candidates), (
        f"Expected (2, {num_candidates}), got {output.logits.shape}"
    )


def test_protein_go_fusion_auto_go_input_uses_go_featuriser_vocab():
    from profuse.features.go_featurizer import OneHotGOFeaturizer
    from profuse.models.encoders.go.simple import SimpleGOEncoder

    protein_dim = 32
    embedding_dim = 16
    num_candidates = 5
    term2id = {f"GO:{i:04d}": i for i in range(num_candidates)}

    model = ProteinGOFusion(
        protein_encoder=MockProteinEncoder(output_dim=protein_dim),
        go_encoder=SimpleGOEncoder(num_embeddings=num_candidates, embedding_dim=embedding_dim),
        go_featuriser=OneHotGOFeaturizer(term2id=term2id),
        fusion=LatentFusion(
            latent_dim=8,
            hidden_dims=[24],
            protein_dim=protein_dim,
            label_dim=embedding_dim,
            pre_norm="ln",
        ),
        head=FunctionPredictionHead(
            input_dim=num_candidates,
            output_dim=num_candidates,
            hidden_dims=[16],
        ),
    )

    output = model(BatchProteinInput(sequences=["ACDEFGHIKLM"]))

    assert output.logits.shape == (1, num_candidates)
    assert model.label2id == term2id


def test_protein_go_fusion_default_refinement_head_defaults():
    """ProteinGOFusion should expose explicit defaults for the refinement head."""
    protein_dim = 32
    label_dim = 16
    latent_dim = 8
    num_candidates = 5

    protein_encoder = MockProteinEncoder(output_dim=protein_dim)
    go_encoder = MockGOEncoder(output_dim=label_dim)
    fusion = LatentFusion(
        latent_dim=latent_dim,
        hidden_dims=[24],
        dropout=0.1,
        protein_dim=protein_dim,
        label_dim=label_dim,
    )

    model = ProteinGOFusion(
        protein_encoder=protein_encoder,
        go_encoder=go_encoder,
        fusion=fusion,
        head=None,
        candidate_go_terms=[f"GO:{i:04d}" for i in range(num_candidates)],
    )

    head_cfg = model.heads[0].get_config()
    assert head_cfg["input_dim"] == num_candidates
    assert head_cfg["output_dim"] == num_candidates
    assert head_cfg["hidden_dims"] == [512]
    assert head_cfg["dropout"] == 0.1
    assert head_cfg["activation"] == "relu"
    assert head_cfg["residual"] is False


def test_protein_go_fusion_accepts_hydra_dictconfig_targets():
    cfg = OmegaConf.create(
        {
            "protein_encoder": {
                "_target_": "profuse.models.encoders.base.PrecomputedProteinEncoder",
                "feature_key": "esm1b",
            },
            "go_encoder": {
                "_target_": "profuse.models.encoders.base.PrecomputedGOEncoder",
                "feature_key": "anc2vec",
                "source_name": "anc2vec",
                "embedding_dim": 256,
            },
            "fusion": {
                "_target_": "profuse.models.fusion.latent_fusion.LatentFusion",
                "protein_dim": 1280,
                "label_dim": 256,
                "latent_dim": 64,
                "learn_term_bias": True,
                "term_bias_num_terms": 3,
            },
            "head": {
                "_target_": "profuse.models.prediction_heads.classifier.FunctionPredictionHead",
                "input_dim": None,
                "output_dim": 3,
                "hidden_dims": [8],
            },
            "label2id": {"GO:0001": 0, "GO:0002": 1, "GO:0003": 2},
        }
    )

    model = ProteinGOFusion(**cfg)

    assert isinstance(model.protein_encoder, PrecomputedProteinEncoder)
    assert model.protein_encoder.feature_key == "esm1b"
    assert isinstance(model.go_encoder, PrecomputedGOEncoder)
    assert model.go_encoder.feature_key == "anc2vec"
    assert model.heads[0].get_config()["output_dim"] == 3
