"""Tests for schema dataclasses (inputs and outputs)."""

import pytest
import torch

from profuse.models.schema.inputs import (
    ProteinInput,
    BatchProteinInput,
    GOInput,
    BatchGOInput,
)
from profuse.models.schema.outputs import (
    EmbeddingOutput,
    ResidueEmbeddingOutput,
    ProteinEmbeddingOutput,
    GOEmbeddingOutput,
    BatchResidueEmbeddingOutput,
    BatchProteinEmbeddingOutput,
    BatchGOEmbeddingOutput,
    BatchAnnotationOutput,
)


# ── Inputs ───────────────────────────────────────────────────────────────────

class TestProteinInput:

    def test_defaults(self):
        p = ProteinInput()
        assert p.sequence is None
        assert p.structure is None
        assert p.features is None

    def test_with_sequence(self):
        p = ProteinInput(protein_id="P12345", sequence="MALWMRLLPLL")
        assert p.sequence == "MALWMRLLPLL"
        assert p.protein_id == "P12345"


class TestBatchProteinInput:

    def test_minimal(self):
        b = BatchProteinInput(protein_ids=["p1", "p2"])
        assert len(b.protein_ids) == 2
        assert b.sequences is None

    def test_with_sequences_and_labels(self):
        b = BatchProteinInput(
            protein_ids=["p1", "p2"],
            sequences=["AAA", "GGG"],
            labels=torch.zeros(2, 5),
        )
        assert len(b.sequences) == 2
        assert b.labels.shape == (2, 5)

    @pytest.mark.xfail(
        reason="Source bug: BatchProteinInput.from_list accesses inp.labels, "
               "but ProteinInput has no 'labels' field.",
        strict=True,
    )
    def test_from_list(self):
        inputs = [
            ProteinInput(sequence="AAA", protein_id="p1"),
            ProteinInput(sequence="GGG", protein_id="p2"),
        ]
        batch = BatchProteinInput.from_list(inputs)
        assert batch.sequences == ["AAA", "GGG"]
        assert len(batch.sequences) == 2


class TestGOInput:

    def test_construction(self):
        g = GOInput(go_terms=["GO:0001", "GO:0002"])
        assert len(g.go_terms) == 2

    def test_with_descriptions(self):
        g = GOInput(go_terms=["GO:0001"], descriptions=["foo"])
        assert g.descriptions == ["foo"]


class TestBatchGOInput:

    def test_construction(self):
        bg = BatchGOInput(go_terms=[["GO:0001"], ["GO:0002", "GO:0003"]])
        assert len(bg.go_terms) == 2


# ── Outputs ──────────────────────────────────────────────────────────────────

class TestEmbeddingOutput:

    def test_tensor_embeddings(self):
        e = EmbeddingOutput(embeddings=torch.randn(10, 64), sources=["esm"])
        assert e.embeddings.shape == (10, 64)

    def test_list_embeddings(self):
        e = EmbeddingOutput(
            embeddings=[torch.randn(10, 32), torch.randn(10, 64)],
            sources=["layer1", "layer2"],
        )
        assert len(e.embeddings) == 2


class TestResidueEmbeddingOutput:

    def test_construction(self):
        r = ResidueEmbeddingOutput(embeddings=torch.randn(50, 128), sources=["enc"])
        assert r.embeddings.shape == (50, 128)
        assert r.residue_indices is None


class TestBatchResidueEmbeddingOutput:

    def test_with_batch_info(self):
        emb = torch.randn(100, 64)
        bi = torch.zeros(100, dtype=torch.long)
        bi[50:] = 1
        out = BatchResidueEmbeddingOutput(embeddings=emb, batch_info=bi, sources=["gnn"])
        assert out.batch_info.shape == (100,)


class TestBatchProteinEmbeddingOutput:

    def test_construction(self):
        out = BatchProteinEmbeddingOutput(embeddings=torch.randn(4, 128), sources=["pool"])
        assert out.embeddings.shape == (4, 128)


class TestBatchGOEmbeddingOutput:

    def test_construction(self):
        out = BatchGOEmbeddingOutput(
            embeddings=torch.randn(10, 64),
            term_ids=[["GO:0001"] * 10],
            sources=["sbert"],
        )
        assert out.embeddings.shape == (10, 64)


class TestBatchAnnotationOutput:

    def test_construction(self):
        out = BatchAnnotationOutput(
            logits=torch.randn(4, 100),
            protein_ids=["p1", "p2", "p3", "p4"],
        )
        assert out.logits.shape == (4, 100)
        assert out.probabilities is None
