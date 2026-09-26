"""Tests for ensemble member adapters."""

import json

import pytest
import torch

from profuse.data.dataset import ProteinRecord
from profuse.models.ensemble.base import BaselineEnsembleMember, NeuralEnsembleMember
from profuse.models.schema.inputs import BatchProteinInput
from profuse.models.schema.outputs import BatchAnnotationOutput


class _DummyNeuralModel(torch.nn.Module):
    def __init__(self, logits, id2label=None):
        super().__init__()
        self.logits = torch.as_tensor(logits, dtype=torch.float32)
        if id2label is not None:
            self.id2label = id2label

    def predict(self, protein_input, go_input=None):
        batch_size = len(protein_input.protein_ids)
        return BatchAnnotationOutput(
            logits=self.logits[:batch_size],
            protein_ids=list(protein_input.protein_ids),
        )


class _ScoreBaseline:
    def __init__(self):
        self.calls = []

    def predict_with_scores(self, protein_id, record=None):
        self.calls.append((protein_id, record))
        return [("GO:0001", 0.75)]


class _TermBaseline:
    def predict(self, protein_id, record=None):
        return ["GO:0001", "GO:0002"]


class _BatchBaseline:
    """Alignment-style baseline exposing the batch API (one search per call)."""

    def __init__(self):
        self.batch_calls = []

    def predict_with_scores(self, protein_id, record=None):
        raise AssertionError("per-protein path should not be used when a batch API exists")

    def predict_batch_with_scores(self, items):
        self.batch_calls.append([(pid, rec.sequence) for pid, rec in items])
        return [(rec.uid, "GO:0001", 0.5) for _, rec in items]


def _batch(*protein_ids, sequences=None):
    if sequences is None:
        sequences = ["AAA"] * len(protein_ids)
    return BatchProteinInput(protein_ids=list(protein_ids), sequences=sequences)


class TestNeuralEnsembleMember:
    def test_accepts_model_id_to_label_mapping(self):
        model = _DummyNeuralModel(
            [[0.2, 0.7]],
            id2label={0: "GO:0001", 1: "GO:0002"},
        )
        member = NeuralEnsembleMember(
            "neural",
            model,
            id2label=None,
            use_probabilities=False,
        )

        triples = member.predict_triples(_batch("P1"), go_input=None)

        assert [(t.protein_id, t.go_term_id, pytest.approx(t.score), t.member_name) for t in triples] == [
            ("P1", "GO:0001", pytest.approx(0.2), "neural"),
            ("P1", "GO:0002", pytest.approx(0.7), "neural"),
        ]

    def test_accepts_label_to_id_json_and_applies_sigmoid(self, tmp_path):
        label_map_path = tmp_path / "go_terms_to_ids.json"
        label_map_path.write_text(json.dumps({"GO:0001": 0, "GO:0002": 1}))
        model = _DummyNeuralModel([[0.0, torch.logit(torch.tensor(0.8)).item()]])
        member = NeuralEnsembleMember(
            "neural",
            model,
            id2label=str(label_map_path),
            use_probabilities=True,
        )

        triples = member.predict_triples(_batch("P1"), go_input=None)

        scores = {t.go_term_id: t.score for t in triples}
        assert scores["GO:0001"] == pytest.approx(0.5)
        assert scores["GO:0002"] == pytest.approx(0.8)

    def test_rejects_ambiguous_label_mapping(self):
        model = _DummyNeuralModel([[0.2, 0.7]])

        with pytest.raises(ValueError, match="GO->index mapping or an index->GO mapping"):
            NeuralEnsembleMember(
                "neural",
                model,
                id2label={"0": 1, "1": 0},
                use_probabilities=False,
            )

    def test_dimension_mismatch_raises(self):
        model = _DummyNeuralModel([[0.2, 0.7, 0.9]])
        member = NeuralEnsembleMember(
            "neural",
            model,
            id2label={"GO:0001": 0, "GO:0002": 1},
            use_probabilities=False,
        )

        with pytest.raises(ValueError, match="logits dim 3 != id2label len 2"):
            member.predict_triples(_batch("P1"), go_input=None)


class TestBaselineEnsembleMember:
    def test_predict_triples_uses_id_to_record_when_sequences_absent(self):
        baseline = _ScoreBaseline()
        record = ProteinRecord(uid="P1", sequence="MPEPTIDE")
        member = BaselineEnsembleMember(
            "diamond",
            baseline,
            id_to_record={"P1": record},
        )

        triples = member.predict_triples(
            BatchProteinInput(protein_ids=["P1"], sequences=None),
            go_input=None,
        )

        assert baseline.calls == [("P1", record)]
        assert [(t.protein_id, t.go_term_id, t.score, t.member_name) for t in triples] == [
            ("P1", "GO:0001", 0.75, "diamond")
        ]

    def test_predict_fallback_assigns_rank_scores(self):
        member = BaselineEnsembleMember("baseline", _TermBaseline())

        triples = member.predict_triples(_batch("P1"), go_input=None)

        assert [(t.go_term_id, t.score) for t in triples] == [
            ("GO:0001", 1.0),
            ("GO:0002", 0.5),
        ]

    def test_sequence_length_mismatch_raises(self):
        member = BaselineEnsembleMember("baseline", _TermBaseline())

        with pytest.raises(ValueError, match="sequences length 1 != protein_ids length 2"):
            member.predict_triples(
                BatchProteinInput(protein_ids=["P1", "P2"], sequences=["AAA"]),
                go_input=None,
            )


class TestBaselineBatchPath:
    def test_uses_one_batch_call_and_skips_proteins_without_sequence(self):
        baseline = _BatchBaseline()
        member = BaselineEnsembleMember("diamond", baseline)

        triples = member.predict_triples(_batch("P1", "P2", "P3", sequences=["MKV", None, "MAA"]))

        assert baseline.batch_calls == [[("P1", "MKV"), ("P3", "MAA")]]
        assert [(t.protein_id, t.go_term_id, t.score, t.member_name) for t in triples] == [
            ("P1", "GO:0001", 0.5, "diamond"),
            ("P3", "GO:0001", 0.5, "diamond"),
        ]

    def test_falls_back_to_id_to_record_sequences(self):
        baseline = _BatchBaseline()
        member = BaselineEnsembleMember(
            "diamond", baseline, id_to_record={"P2": ProteinRecord(uid="P2", sequence="MKK")}
        )

        member.predict_triples(_batch("P2", sequences=[None]))

        assert baseline.batch_calls == [[("P2", "MKK")]]
