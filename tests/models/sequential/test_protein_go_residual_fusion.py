import torch

from profuse.models.encoders.base import PrecomputedGOEncoder, PrecomputedProteinEncoder
from profuse.models.fusion.latent_fusion import LatentFusion
from profuse.models.prediction_heads.classifier import FunctionPredictionHead
from profuse.models.schema.inputs import BatchGOInput, BatchProteinInput
from profuse.models.schema.outputs import BatchProteinEmbeddingOutput
from profuse.models.sequential.protein_go_residual_fusion import ProteinGOResidualFusion


def test_residual_fusion_outputs_match_num_terms():
    terms = {f"GO:{i:07d}": i for i in range(5)}
    model = ProteinGOResidualFusion(
        protein_encoder=PrecomputedProteinEncoder(feature_key="esm"),
        protein_head=FunctionPredictionHead(
            input_dim=4,
            output_dim=5,
            hidden_dims=[],
            dropout=0.0,
        ),
        go_encoder=PrecomputedGOEncoder(feature_key="go", embedding_dim=3),
        fusion=LatentFusion(
            latent_dim=4,
            hidden_dims=[],
            protein_dim=4,
            label_dim=3,
            scoring="cosine",
            learn_term_bias=True,
            term_bias_num_terms=5,
        ),
        label2id=terms,
    )

    batch = BatchProteinInput(
        protein_ids=["p0", "p1"],
        features={"esm": torch.randn(2, 4)},
    )
    go_input = BatchGOInput(
        go_terms=[list(terms)] * 2,
        features={"go": torch.randn(5, 3)},
    )

    out = model(batch, go_input)
    assert out.logits.shape == (2, 5)
    assert out.protein_ids == ["p0", "p1"]


def test_zero_fusion_scale_returns_protein_head_logits():
    terms = {f"GO:{i:07d}": i for i in range(5)}
    model = ProteinGOResidualFusion(
        protein_encoder=PrecomputedProteinEncoder(feature_key="esm"),
        protein_head=FunctionPredictionHead(
            input_dim=4,
            output_dim=5,
            hidden_dims=[],
            dropout=0.0,
        ),
        go_encoder=PrecomputedGOEncoder(feature_key="go", embedding_dim=3),
        fusion=LatentFusion(
            latent_dim=4,
            hidden_dims=[],
            protein_dim=4,
            label_dim=3,
            scoring="cosine",
            learn_term_bias=True,
            term_bias_num_terms=5,
        ),
        label2id=terms,
        fusion_scale_init=0.0,
        learn_fusion_scale=False,
    )

    features = torch.randn(2, 4)
    batch = BatchProteinInput(features={"esm": features})
    go_input = BatchGOInput(
        go_terms=[list(terms)] * 2,
        features={"go": torch.randn(5, 3)},
    )

    out = model(batch, go_input)
    protein_repr = BatchProteinEmbeddingOutput(embeddings=features, sources=["esm"])
    expected = model.heads[0](protein_repr).logits
    assert torch.allclose(out.logits, expected)
