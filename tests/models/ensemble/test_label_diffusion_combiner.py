"""Tests for the SPROF-GO ensemble combiner (LabelDiffusionCombiner)."""

import shutil

import numpy as np
import pandas as pd
import pytest
import torch

from profuse.models.baselines.diamond import DiamondBaseline
from profuse.models.baselines.label_diffusion import LabelDiffusionBaseline
from profuse.models.ensemble.base import (
    EnsembleCombiner,
    EnsembleMember,
    EnsembleModel,
    GlobalFixedLabelSpace,
    LabelDiffusionCombiner,
    MemberPrediction,
    WeightedSumCombiner,
)
from profuse.models.schema.inputs import BatchProteinInput

SEQ_A = (
    "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLY"
    "THMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRER"
)
SEQ_B = (
    "MSDNGPQNQRNAPRITFGGPSDSTGSNQNGERSGARSKQRRPQGLPNNTASWFTALTQHGKEDLKFPRGQGVPINTNSSPDDQIGYYRRATRRI"
    "RGGDGKMKDLSPRWYFYYLGTGPEAGLPYGANKDGIIWVATEGALNTPKDHIGTRNPANNAAIVLQLPQGTTLPKGFYAEGSRGGSQASSRSSS"
)
Q1_SEQ = SEQ_A[:90] + "W" + SEQ_A[91:]   # near-copy of R1
Q2_SEQ = "MAAAAGGGGPPPPSSSS" * 3          # no homologs
LABELS = ["GO:A", "GO:B"]


class SimpleRecord:
    def __init__(self, uid, sequence, terms=()):
        self.uid = uid
        self.sequence = sequence
        self._terms = list(terms)

    def get_go_terms(self, aspect=None):
        return list(self._terms)


class SimpleDataset:
    def __init__(self, records):
        self.records = records


class _NoDiffusion:
    """Stand-in that fails if the combiner tries to diffuse."""

    def diffuse_scores(self, *args, **kwargs):
        raise AssertionError("diffuse_scores should not be called")


class _StaticMember(EnsembleMember):
    def __init__(self, name, triples, weight=1.0):
        super().__init__(name=name, weight=weight)
        self._triples = triples

    def predict_triples(self, protein_input, *, go_input=None):
        ids = set(protein_input.protein_ids)
        return [MemberPrediction(p, g, s, self.name) for p, g, s in self._triples if p in ids]


class _RecordingCombiner(EnsembleCombiner):
    def __init__(self):
        super().__init__()
        self.seen = {}

    def forward(self, member_scores, member_weights, *, member_names=None, label_ids=None,
                protein_ids=None, sequences=None):
        self.seen = dict(label_ids=label_ids, protein_ids=protein_ids, sequences=sequences)
        return member_scores[0]


def _diamond(tmp_path):
    return DiamondBaseline(work_dir=str(tmp_path / "work"), db_basename="database", k=25,
                           sensitivity="very-sensitive", evalue_threshold=1e-3)


def _trained_baseline(tmp_path, prior_csv=None):
    baseline = LabelDiffusionBaseline(aligner=_diamond(tmp_path), prior_predictions=prior_csv)
    baseline.train(SimpleDataset({
        "R1": SimpleRecord("R1", SEQ_A, ["GO:A"]),
        "R2": SimpleRecord("R2", SEQ_B, ["GO:B"]),
    }))
    return baseline


def test_requires_protein_ids_and_labels():
    comb = LabelDiffusionCombiner(diffusion=_NoDiffusion())
    with pytest.raises(ValueError):
        comb([torch.zeros(1, 2)], [1.0], member_names=["m"], label_ids=LABELS)


def test_proteins_without_sequence_keep_prior():
    comb = LabelDiffusionCombiner(diffusion=_NoDiffusion())
    prior = torch.tensor([[0.2, 0.7], [0.0, 0.4]])
    out = comb([prior], [1.0], member_names=["m"], label_ids=LABELS, protein_ids=["P1", "P2"], sequences=None)
    assert torch.equal(out, prior)


def test_prior_is_weighted_mean_of_members():
    captured = {}

    class _Capture:
        def diffuse_scores(self, items, initial, label2id, num_threads=0):
            captured["initial"] = initial
            return initial

    comb = LabelDiffusionCombiner(diffusion=_Capture())
    a, b = torch.tensor([[0.2, 0.6]]), torch.tensor([[0.4, 0.0]])
    out = comb([a, b], [1.0, 3.0], member_names=["a", "b"], label_ids=LABELS, protein_ids=["P1"], sequences=["MKT"])
    expected = (a * 1.0 + b * 3.0) / 4.0
    assert np.allclose(captured["initial"], expected.numpy())
    assert torch.allclose(out, expected)


def test_ensemble_model_passes_proteins_to_combiners_that_take_them():
    comb = _RecordingCombiner()
    model = EnsembleModel(
        [_StaticMember("m", [("P1", "GO:A", 0.5)])],
        combiner=comb,
        label_space=GlobalFixedLabelSpace({"GO:A": 0, "GO:B": 1}),
    )
    model(BatchProteinInput(sequences=["MKT", "MAA"], protein_ids=["P1", "P2"]))
    assert comb.seen["protein_ids"] == ["P1", "P2"]
    assert comb.seen["sequences"] == ["MKT", "MAA"]
    assert comb.seen["label_ids"] == ["GO:A", "GO:B"]


def test_weighted_sum_combiner_signature_unchanged():
    # Existing combiners do not declare protein_ids/sequences and keep working inside EnsembleModel.
    model = EnsembleModel(
        [_StaticMember("m", [("P1", "GO:A", 0.5)])],
        combiner=WeightedSumCombiner(),
        label_space=GlobalFixedLabelSpace({"GO:A": 0, "GO:B": 1}),
    )
    out = model(BatchProteinInput(sequences=["MKT"], protein_ids=["P1"]))
    assert out.tolist() == [[0.5, 0.0]]


@pytest.mark.alignment
def test_combiner_matches_label_diffusion_baseline(tmp_path):
    if shutil.which("diamond") is None:
        pytest.skip("DIAMOND not installed")
    prior = pd.DataFrame({
        "protein_id": ["Q1", "Q1", "Q2"],
        "go_term_id": ["GO:A", "GO:B", "GO:B"],
        "score": [0.1, 0.4, 0.9],
    })
    prior_csv = tmp_path / "prior.csv"
    prior.to_csv(prior_csv, index=False)
    (tmp_path / "prior.go_terms_to_ids.json").write_text('{"GO:A": 0, "GO:B": 1}')

    baseline = _trained_baseline(tmp_path, str(prior_csv))
    queries = [("Q1", SimpleRecord("Q1", Q1_SEQ)), ("Q2", SimpleRecord("Q2", Q2_SEQ))]
    expected = {(p, t): s for p, t, s in baseline.predict_batch_with_scores(queries, num_threads=2)}

    combiner = LabelDiffusionCombiner(diffusion=LabelDiffusionBaseline(aligner=_diamond(tmp_path)), num_threads=2)
    model = EnsembleModel(
        [_StaticMember("m", list(prior.itertuples(index=False, name=None)))],
        combiner=combiner,
        label_space=GlobalFixedLabelSpace({"GO:A": 0, "GO:B": 1}),
    )
    got = {(t.protein_id, t.go_term_id): t.score
           for t in model.predict(BatchProteinInput(sequences=[Q1_SEQ, Q2_SEQ], protein_ids=["Q1", "Q2"]))}
    assert got.keys() == expected.keys()
    for k, v in expected.items():
        assert got[k] == pytest.approx(v, rel=1e-6, abs=1e-7)
    assert got[("Q1", "GO:A")] > 0.1                    # gained from the seed R1
    assert got[("Q2", "GO:B")] == pytest.approx(0.9)    # isolated: keeps its prior
