"""Tests for the ESM2 + sparse-autoencoder encoders (InterPLM, InterProt)."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from profuse.models.encoders.sequence.interplm import AutoEncoder, InterPLMEncoder
from profuse.models.encoders.sequence.interprot import InterProtProteinEncoder, SparseAutoencoder
from profuse.models.pooling.base import MaxPooling, MeanPooling
from profuse.models.schema.inputs import BatchProteinInput
from profuse.models.schema.outputs import BatchResidueEmbeddingOutput

LAYER, D_MODEL = 2, 4


def _mock_architecture(sae_model):
    """HF-style tokenizer/ESM mocks: CLS + residues + EOS, right-padded."""
    torch.manual_seed(0)
    hidden = torch.randn(2, 10, D_MODEL)  # longest sequence: 8 residues + CLS + EOS
    attention_mask = torch.tensor([[1] * 10, [1] * 5 + [0] * 5])  # second: 3 residues
    arch = MagicMock()
    arch.tokenizer.return_value.to.return_value = {
        "input_ids": torch.zeros(2, 10, dtype=torch.long),
        "attention_mask": attention_mask,
    }
    arch.esm_model.return_value = SimpleNamespace(hidden_states=[None] * LAYER + [hidden])
    arch.sae_model = sae_model
    arch.device = torch.device("cpu")
    arch.layer = LAYER
    return arch, hidden


def _interplm_sae():
    sae = AutoEncoder(activation_dim=D_MODEL, dict_size=6)
    with torch.no_grad():
        sae.encoder.bias.fill_(1.0)  # padding tokens would get nonzero codes
    return sae, sae.encode


def _interprot_sae():
    sae = SparseAutoencoder(d_model=D_MODEL, d_hidden=8, k=3)
    with torch.no_grad():
        sae.b_enc.fill_(1.0)
    return sae, sae.get_acts


@pytest.mark.parametrize(
    "module, encoder_cls, make_sae",
    [
        ("interplm", InterPLMEncoder, _interplm_sae),
        ("interprot", InterProtProteinEncoder, _interprot_sae),
    ],
)
def test_cls_eos_and_padding_are_excluded(module, encoder_cls, make_sae):
    sae, sae_fn = make_sae()
    arch, hidden = _mock_architecture(sae)
    arch_cls = "InterPLMArchitecture" if module == "interplm" else "InterProtArchitecture"
    with patch(f"profuse.models.encoders.sequence.{module}.{arch_cls}", return_value=arch):
        encoder = encoder_cls(layer=LAYER)
        out = encoder(BatchProteinInput(sequences=["MKTAYIAK", "MKV"]))

    assert isinstance(out, BatchResidueEmbeddingOutput)
    assert [len(idx) for idx in out.residue_indices] == [8, 3]
    assert out.embeddings.shape[:2] == (2, 8)
    with torch.no_grad():
        torch.testing.assert_close(out.embeddings[0], sae_fn(hidden[0, 1:9]))
        torch.testing.assert_close(out.embeddings[1, :3], sae_fn(hidden[1, 1:4]))
        assert torch.count_nonzero(out.embeddings[1, 3:]) == 0

        short_codes = sae_fn(hidden[1, 1:4])
        torch.testing.assert_close(MeanPooling()(out).embeddings[1], short_codes.mean(0))
        torch.testing.assert_close(MaxPooling()(out).embeddings[1], short_codes.max(0).values)
