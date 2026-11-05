import math

import pytest
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from profuse.models.fusion.cross_attn_fusion import CrossAttnFusionDecoderLayer, CrossAttnFusion
from profuse.models.prediction_heads.classifier import IdentityPredictionHead
from profuse.models.schema.inputs import BatchGOInput, BatchProteinInput
from profuse.models.schema.outputs import BatchGOEmbeddingOutput, BatchResidueEmbeddingOutput
from profuse.models.sequential.protein_go_fusion import ProteinGOFusion


PROTEIN_DIM = 12
LABEL_DIM = 16
NUM_TERMS = 7


def _fusion(**kwargs) -> CrossAttnFusion:
    params = dict(
        num_terms=NUM_TERMS,
        protein_dim=PROTEIN_DIM,
        label_dim=LABEL_DIM,
        num_layers=2,
        num_heads=4,
        ff_dim=32,
        residue_hidden_dims=[20],
    )
    params.update(kwargs)
    return CrossAttnFusion(**params)


def _inputs(lengths, max_len=9, dtype=torch.float32):
    torch.manual_seed(0)
    x = torch.randn(len(lengths), max_len, PROTEIN_DIM, dtype=dtype)
    y = torch.randn(NUM_TERMS, LABEL_DIM, dtype=dtype)
    residues = BatchResidueEmbeddingOutput(
        embeddings=x,
        residue_indices=[list(range(n)) for n in lengths],
    )
    return x, y, residues, BatchGOEmbeddingOutput(embeddings=y)


def _reference_pfresgo(fusion: CrossAttnFusion, x, y, lengths):
    """PFresGO's TF forward (PFresGO.py, PFresGO_decoder.py, PFresGO_util.py), eval mode."""
    b, l, _ = x.shape
    # inputs_padding_mask = (padding == 0), added to the logits as mask * -1e9
    padding = (torch.arange(l)[None, :] >= torch.tensor(lengths)[:, None]).to(x.dtype)
    padding = padding[:, None, None, :]
    enc = fusion.residue_projection(x)
    go = y.unsqueeze(0).repeat(b, 1, 1)  # tf.tile(label_embedding, [batch_size, 1, 1])

    def mha(m, v, k, q, mask):
        def split(t):
            return t.view(b, -1, m.num_heads, m.depth).permute(0, 2, 1, 3)

        q, k, v = split(m.wq(q)), split(m.wk(k)), split(m.wv(v))
        logits = q @ k.transpose(-1, -2) / math.sqrt(k.shape[-1])
        if mask is not None:
            logits = logits + mask * -1e9
        out = torch.softmax(logits, dim=-1) @ v
        return m.dense(out.permute(0, 2, 1, 3).reshape(b, -1, m.num_heads * m.depth))

    for layer in fusion.layers:
        out1 = layer.norm1(mha(layer.self_attn, go, go, go, None) + go)
        out2 = layer.norm2(mha(layer.cross_attn, enc, enc, out1, padding) + out1)
        go = layer.norm3(layer.ffn(out2) + out2)

    scores = (fusion.group_linear.weight.unsqueeze(0) * go).sum(-1) + fusion.group_linear.bias
    return fusion.term_mixing(scores)


@pytest.mark.parametrize(
    ("lengths", "tol"),
    # With no residues, every reference logit carries -1e9, which costs ~1e-7 of float64 precision.
    [([9, 4, 1], 1e-9), ([9, 0, 3], 1e-6)],
    ids=["padded", "empty-protein"],
)
def test_matches_pfresgo_reference(lengths, tol):
    fusion = _fusion().double().eval()
    x, y, residues, go = _inputs(lengths, dtype=torch.float64)

    with torch.no_grad():
        out = fusion(residues, go).embeddings
        expected = _reference_pfresgo(fusion, x, y, lengths)

    assert out.shape == (len(lengths), NUM_TERMS)
    torch.testing.assert_close(out, expected, rtol=tol, atol=tol)


def test_padded_residues_do_not_change_scores():
    fusion = _fusion().eval()
    x, _, residues, go = _inputs([5, 3])
    padded = BatchResidueEmbeddingOutput(
        embeddings=torch.cat([x, 100 * torch.randn(2, 4, PROTEIN_DIM)], dim=1),
        residue_indices=residues.residue_indices,
    )

    with torch.no_grad():
        torch.testing.assert_close(fusion(padded, go).embeddings, fusion(residues, go).embeddings)


def test_first_layer_self_attention_dropout_is_per_protein():
    torch.manual_seed(0)
    layer = CrossAttnFusionDecoderLayer(d_model=8, num_heads=2, ff_dim=16, dropout=0.5).train()
    layer.dropout2.p = 0.0
    layer.dropout3.p = 0.0
    go = torch.randn(1, 5, 8)
    residues = torch.randn(1, 6, 8).expand(2, -1, -1)

    out = layer(go, residues)

    assert out.shape == (2, 5, 8)
    assert not torch.allclose(out[0], out[1])


def test_go_projection_only_when_d_model_differs():
    assert isinstance(_fusion().go_projection, torch.nn.Identity)
    assert _fusion().d_model == LABEL_DIM

    fusion = _fusion(d_model=8, num_heads=2).eval()
    assert isinstance(fusion.go_projection, torch.nn.Linear)
    _, _, residues, go = _inputs([4, 2])
    assert fusion(residues, go).embeddings.shape == (2, NUM_TERMS)


def test_label_mixing_is_optional():
    with_mixing = sum(p.numel() for p in _fusion().parameters())
    fusion = _fusion(label_mixing=False)
    assert fusion.term_mixing is None
    assert with_mixing - sum(p.numel() for p in fusion.parameters()) == NUM_TERMS**2 + NUM_TERMS


def test_residue_input_norm_is_optional():
    assert not any(isinstance(m, torch.nn.LayerNorm) for m in _fusion().residue_projection)

    fusion = _fusion(residue_input_norm=True).eval()
    assert isinstance(fusion.residue_projection[0], torch.nn.LayerNorm)
    x, _, residues, go = _inputs([5, 3])
    # Per-residue normalisation: rescaling and shifting a residue's input leaves the scores unchanged.
    scaled = BatchResidueEmbeddingOutput(embeddings=7 * x + 3, residue_indices=residues.residue_indices)
    with torch.no_grad():
        torch.testing.assert_close(fusion(scaled, go).embeddings, fusion(residues, go).embeddings, rtol=1e-4, atol=1e-4)
    assert instantiate(fusion.get_config()).residue_input_norm


def test_rejects_label_space_mismatch():
    fusion = _fusion()
    _, _, residues, _ = _inputs([3])
    with pytest.raises(ValueError, match="Expected GO embeddings"):
        fusion(residues, BatchGOEmbeddingOutput(embeddings=torch.randn(NUM_TERMS + 1, LABEL_DIM)))


def test_requires_dims_at_construction():
    with pytest.raises(ValueError, match="protein_dim and label_dim"):
        CrossAttnFusion(num_terms=NUM_TERMS, label_dim=LABEL_DIM)


def test_get_config_round_trips_state_dict():
    fusion = _fusion(label_mixing=False, d_model=8, num_heads=2)
    rebuilt = instantiate(fusion.get_config())
    rebuilt.load_state_dict(fusion.state_dict())
    assert rebuilt.get_config() == fusion.get_config()


def test_protein_go_fusion_with_precomputed_encoders():
    terms = [f"GO:{i:07d}" for i in range(NUM_TERMS)]
    cfg = OmegaConf.create(
        {
            "protein_encoder": {
                "_target_": "profuse.models.encoders.base.PrecomputedProteinEncoder",
                "feature_key": "esm1b",
                "level": "residue",
                "output_dim": PROTEIN_DIM,
            },
            "pooling": None,
            "go_encoder": {
                "_target_": "profuse.models.encoders.base.PrecomputedGOEncoder",
                "feature_key": "anc2vec",
                "output_dim": LABEL_DIM,
            },
            "fusion": {
                "_target_": "profuse.models.fusion.cross_attn_fusion.CrossAttnFusion",
                "num_terms": NUM_TERMS,
                "num_layers": 1,
                "num_heads": 4,
                "ff_dim": 32,
            },
            "head": {"_target_": "profuse.models.prediction_heads.classifier.IdentityPredictionHead"},
            "label2id": {term: i for i, term in enumerate(terms)},
        }
    )
    model = ProteinGOFusion(**cfg).eval()

    fusion = model.fusions["crossmodal"]
    assert isinstance(fusion, CrossAttnFusion)
    assert (fusion.protein_dim, fusion.label_dim, fusion.d_model) == (PROTEIN_DIM, LABEL_DIM, LABEL_DIM)
    assert isinstance(model.heads[0], IdentityPredictionHead)

    x = torch.randn(2, 6, PROTEIN_DIM)
    protein_input = BatchProteinInput(
        protein_ids=["P1", "P2"],
        features={"esm1b": x, "esm1b__lengths": torch.tensor([6, 3])},
    )
    go_input = BatchGOInput(go_terms=[terms] * 2, features={"anc2vec": torch.randn(NUM_TERMS, LABEL_DIM)})

    with torch.no_grad():
        logits = model(protein_input, go_input).logits

    assert logits.shape == (2, NUM_TERMS)
    assert torch.isfinite(logits).all()
