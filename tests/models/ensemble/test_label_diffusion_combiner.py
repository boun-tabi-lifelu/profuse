"""Tests for the SPROF-GO ensemble combiner (LabelDiffusionCombiner)."""

import json
import logging
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate

from profuse.models.baselines.diamond import DiamondBaseline
from profuse.models.baselines.label_diffusion import LabelDiffusionBaseline
from profuse.models.ensemble.base import (
    BatchLocalLabelSpace,
    EnsembleCombiner,
    EnsembleMember,
    EnsembleModel,
    GlobalFixedLabelSpace,
    LabelDiffusionCombiner,
    MemberPrediction,
    WeightedSumCombiner,
)
from profuse.models.schema.inputs import BatchProteinInput

LIBRARY_CONF = Path(__file__).resolve().parents[3] / "profuse" / "conf"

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
Q3_SEQ = SEQ_B[:50] + "W" + SEQ_B[51:]   # near-copy of R2
LABELS = ["GO:A", "GO:B"]
LABEL_MAP = {"GO:A": 0, "GO:B": 1}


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


class _ChunkMean:
    """Stand-in whose result depends on the whole chunk: prior + the chunk's mean prior."""

    needs_query_sequences = True

    def __init__(self):
        self.calls = []

    def diffuse_scores(self, items, initial, label2id, num_threads=0):
        self.calls.append([pid for pid, _ in items])
        assert initial.dtype == np.float64
        return initial + initial.mean(axis=0, keepdims=True)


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


def _batches(ids, seqs, size):
    return [BatchProteinInput(protein_ids=ids[i:i + size], sequences=seqs[i:i + size])
            for i in range(0, len(ids), size)]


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


# ── combiner ───────────────────────────────────────────────────

def test_requires_protein_ids_and_labels():
    comb = LabelDiffusionCombiner(diffusion=_NoDiffusion())
    with pytest.raises(ValueError):
        comb([torch.zeros(1, 2)], [1.0], member_names=["m"], label_ids=LABELS)


def test_rejects_non_positive_batch_size():
    with pytest.raises(ValueError):
        LabelDiffusionCombiner(diffusion=_NoDiffusion(), batch_size=0)


def test_raises_when_no_protein_has_a_sequence():
    # Otherwise +LD would silently equal the prior.
    comb = LabelDiffusionCombiner(diffusion=_NoDiffusion())
    prior = torch.tensor([[0.2, 0.7], [0.0, 0.4]])
    for sequences in (None, ["", None]):
        with pytest.raises(ValueError, match="sequence"):
            comb([prior], [1.0], member_names=["m"], label_ids=LABELS, protein_ids=["P1", "P2"],
                 sequences=sequences)


def test_proteins_without_sequence_keep_prior_with_a_warning(caplog):
    diffusion = _ChunkMean()
    comb = LabelDiffusionCombiner(diffusion=diffusion)
    prior = torch.tensor([[0.2, 0.6], [0.0, 0.4]])
    with caplog.at_level(logging.WARNING):
        out = comb([prior], [1.0], member_names=["m"], label_ids=LABELS, protein_ids=["P1", "P2"],
                   sequences=["MKT", None])
    assert diffusion.calls == [["P1"]]
    assert torch.allclose(out[0], 2 * prior[0].double())  # diffused (its own chunk mean added)
    assert torch.equal(out[1], prior[1].double())          # kept
    assert "1 of 2 proteins have no sequence" in caplog.text


def test_structure_aligner_diffuses_proteins_without_sequences():
    diffusion = _ChunkMean()
    diffusion.needs_query_sequences = False  # e.g. Foldseek: structures by protein id
    comb = LabelDiffusionCombiner(diffusion=diffusion)
    comb([torch.ones(2, 2)], [1.0], member_names=["m"], label_ids=LABELS, protein_ids=["P1", "P2"],
         sequences=None)
    assert diffusion.calls == [["P1", "P2"]]


def test_empty_label_space_skips_diffusion():
    comb = LabelDiffusionCombiner(diffusion=_NoDiffusion())
    out = comb([torch.zeros(2, 0)], [1.0], member_names=["m"], label_ids=[], protein_ids=["P1", "P2"],
               sequences=["MKT", "MAA"])
    assert out.shape == (2, 0)


def test_prior_is_weighted_mean_of_members_and_output_is_float64():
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
    assert out.dtype == torch.float64
    assert torch.allclose(out, expected.double())


def test_batch_size_chunks_the_diffusion():
    diffusion = _ChunkMean()
    comb = LabelDiffusionCombiner(diffusion=diffusion, batch_size=2)
    ids = [f"P{i}" for i in range(5)]
    comb([torch.rand(5, 2)], [1.0], member_names=["m"], label_ids=LABELS, protein_ids=ids, sequences=["MKT"] * 5)
    assert diffusion.calls == [["P0", "P1"], ["P2", "P3"], ["P4"]]

    diffusion.calls.clear()
    comb.batch_size = None
    comb([torch.rand(5, 2)], [1.0], member_names=["m"], label_ids=LABELS, protein_ids=ids, sequences=["MKT"] * 5)
    assert diffusion.calls == [ids]


# ── inside EnsembleModel ───────────────────────────────────────

def test_ensemble_model_rejects_a_batch_local_label_space():
    with pytest.raises(ValueError, match="GlobalFixedLabelSpace"):
        EnsembleModel([_StaticMember("m", [])], combiner=LabelDiffusionCombiner(diffusion=_NoDiffusion()))
    with pytest.raises(ValueError, match="GlobalFixedLabelSpace"):
        EnsembleModel([_StaticMember("m", [])], combiner=LabelDiffusionCombiner(diffusion=_NoDiffusion()),
                      label_space=BatchLocalLabelSpace())


def test_predict_loader_diffuses_all_batches_at_once():
    ids = ["P1", "P2", "P3", "P4", "P5"]
    seqs = ["MKT", "MAA", "MGG", "MPP", "MSS"]
    triples = [(p, "GO:A", 0.1 * (i + 1)) for i, p in enumerate(ids)] + [("P2", "GO:B", 0.5)]

    def run(loader_batch_size):
        diffusion = _ChunkMean()
        model = EnsembleModel(
            [_StaticMember("m", triples)],
            combiner=LabelDiffusionCombiner(diffusion=diffusion),
            label_space=GlobalFixedLabelSpace(LABEL_MAP),
        )
        out = model.predict_loader(_batches(ids, seqs, loader_batch_size))
        return {(t.protein_id, t.go_term_id): t.score for t in out}, diffusion.calls

    one_by_one, calls = run(1)
    assert calls == [ids]                         # one graph, not one per loader batch
    assert run(2)[0] == one_by_one == run(5)[0]   # independent of the loader's batch size
    # the whole-set diffusion: prior + mean prior of all five proteins
    assert one_by_one[("P1", "GO:A")] == pytest.approx(0.1 + 0.3)
    assert one_by_one[("P1", "GO:B")] == pytest.approx(0.1)


def test_predict_loader_rejects_misaligned_sequences():
    model = EnsembleModel(
        [_StaticMember("m", [("P1", "GO:A", 0.5)])],
        combiner=LabelDiffusionCombiner(diffusion=_ChunkMean()),
        label_space=GlobalFixedLabelSpace(LABEL_MAP),
    )
    with pytest.raises(ValueError, match="sequences"):
        model.predict_loader([BatchProteinInput(protein_ids=["P1", "P2"], sequences=["MKT"])])


def test_ensemble_model_passes_proteins_to_combiners_that_take_them():
    comb = _RecordingCombiner()
    model = EnsembleModel(
        [_StaticMember("m", [("P1", "GO:A", 0.5)])],
        combiner=comb,
        label_space=GlobalFixedLabelSpace(LABEL_MAP),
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
        label_space=GlobalFixedLabelSpace(LABEL_MAP),
    )
    out = model(BatchProteinInput(sequences=["MKT"], protein_ids=["P1"]))
    assert out.tolist() == [[0.5, 0.0]]


def test_kwargs_forwarding_combiner_does_not_get_protein_keywords():
    # A **kwargs that forwards to a parent combiner receives label_ids (as before), but not
    # protein_ids/sequences, which the parent would reject.
    seen = {}

    class _Forwarding(WeightedSumCombiner):
        def forward(self, member_scores, member_weights, **kwargs):
            seen.update(kwargs)
            return super().forward(member_scores, member_weights, **kwargs)

    model = EnsembleModel(
        [_StaticMember("m", [("P1", "GO:A", 0.5)])],
        combiner=_Forwarding(),
        label_space=GlobalFixedLabelSpace(LABEL_MAP),
    )
    out = model(BatchProteinInput(sequences=["MKT"], protein_ids=["P1"]))
    assert out.tolist() == [[0.5, 0.0]]
    assert set(seen) == {"member_names", "label_ids"}


def test_label_space_dtype():
    triples = [MemberPrediction("P1", "GO:A", 0.1, "m")]
    space = GlobalFixedLabelSpace(LABEL_MAP, dtype="float64")
    scores = space.map_triples_to_tensor(triples, ["P1"], torch.device("cpu"))
    assert scores.dtype == torch.float64 and scores[0, 0].item() == 0.1
    assert GlobalFixedLabelSpace(LABEL_MAP).map_triples_to_tensor(triples, ["P1"], "cpu").dtype == torch.float32
    with pytest.raises(ValueError):
        GlobalFixedLabelSpace(LABEL_MAP, dtype="int64")


# ── Hydra config ───────────────────────────────────────────────

@pytest.fixture
def _hydra():
    from profuse.utils.hydra_plugins import register_experiments_searchpath

    GlobalHydra.instance().clear()
    register_experiments_searchpath()
    yield
    GlobalHydra.instance().clear()


def test_sprofgo_config_composes_and_instantiates(tmp_path, monkeypatch, _hydra):
    monkeypatch.setattr("profuse.models.baselines.diamond.check_executable", lambda exe: exe)
    label_map = tmp_path / "pred.go_terms_to_ids.json"
    label_map.write_text(json.dumps(LABEL_MAP))
    with initialize_config_dir(config_dir=str(LIBRARY_CONF), version_base="1.1"):
        cfg = compose(config_name="ensemble", overrides=[
            "ensemble_combiner=sprofgo",
            f"ensemble_combiner.reference_dir={tmp_path / 'ref'}",
            f"ensemble_combiner.label_map={label_map}",
        ])

    combiner = instantiate(cfg.ensemble.combiner)
    label_space = instantiate(cfg.ensemble.label_space)   # wired through ensemble.yaml
    assert isinstance(combiner, LabelDiffusionCombiner) and combiner.batch_size == 5000
    diffusion = combiner.diffusion
    assert isinstance(diffusion, LabelDiffusionBaseline)
    assert (diffusion.lamda, diffusion.identity_cutoff, diffusion.tmp_dir) == (1.0, 0.1, None)
    aligner = diffusion.aligner
    assert isinstance(aligner, DiamondBaseline)
    assert aligner.work_dir == str(tmp_path / "ref") and aligner.db_basename == "database"
    assert (aligner.k, aligner.sensitivity, aligner.evalue_threshold) == (25, "very-sensitive", 0.001)
    assert isinstance(label_space, GlobalFixedLabelSpace)
    assert label_space.label_map == LABEL_MAP and label_space.dtype == torch.float64
    EnsembleModel([_StaticMember("m", [])], combiner=combiner, label_space=label_space)


# ── end to end against LabelDiffusionBaseline (needs DIAMOND) ──

@pytest.mark.alignment
def test_combiner_matches_label_diffusion_baseline(tmp_path):
    if shutil.which("diamond") is None:
        pytest.skip("DIAMOND not installed")
    prior = pd.DataFrame({
        "protein_id": ["Q1", "Q1", "Q2", "Q3"],
        "go_term_id": ["GO:A", "GO:B", "GO:B", "GO:A"],
        "score": [0.1, 0.4, 0.9, 0.123456789012345],
    })
    prior_csv = tmp_path / "prior.csv"
    prior.to_csv(prior_csv, index=False)
    (tmp_path / "prior.go_terms_to_ids.json").write_text(json.dumps(LABEL_MAP))

    baseline = _trained_baseline(tmp_path, str(prior_csv))
    queries = [("Q1", SimpleRecord("Q1", Q1_SEQ)), ("Q2", SimpleRecord("Q2", Q2_SEQ)),
               ("Q3", SimpleRecord("Q3", Q3_SEQ))]
    expected = {(p, t): s for p, t, s in baseline.predict_batch_with_scores(queries, num_threads=2)}

    combiner = LabelDiffusionCombiner(diffusion=LabelDiffusionBaseline(aligner=_diamond(tmp_path)), num_threads=2)
    model = EnsembleModel(
        [_StaticMember("m", list(prior.itertuples(index=False, name=None)))],
        combiner=combiner,
        label_space=GlobalFixedLabelSpace(LABEL_MAP, dtype="float64"),
    )
    ids, seqs = [q for q, _ in queries], [r.sequence for _, r in queries]
    for loader_batch_size in (1, 3):
        got = {(t.protein_id, t.go_term_id): t.score
               for t in model.predict_loader(_batches(ids, seqs, loader_batch_size))}
        assert got.keys() == expected.keys()
        for k, v in expected.items():
            assert got[k] == pytest.approx(v, rel=1e-12, abs=1e-15)
    assert got[("Q1", "GO:A")] > 0.1                    # gained from the seed R1
    assert got[("Q2", "GO:B")] == pytest.approx(0.9)    # isolated: keeps its prior
