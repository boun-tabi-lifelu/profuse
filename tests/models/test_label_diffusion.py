"""Tests for the SPROF-GO / S2F label diffusion baseline."""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as ssp
from scipy.sparse.linalg import inv

from profuse.models.baselines.alignment_based import AlignmentBasedBaseline
from profuse.models.baselines.diamond import DiamondBaseline
from profuse.models.baselines.factory import BaselineConfig, create_baseline
from profuse.models.baselines.label_diffusion import (
    ALIGNERS,
    LabelDiffusionBaseline,
    diffuse,
    diffusion_laplacian,
    homology_graph,
)


# --- SPROF-GO script/label_diffusion.py (MIT), kept verbatim as the reference --- #
def _sparse_divide_nonzero(a, b):
    inv_b = b.copy()
    inv_b.data = 1 / inv_b.data
    return a.multiply(inv_b)


def _jaccard(Q):
    Co = Q.dot(Q.T)
    CLEN = Q.sum(axis=1)
    nonzero_mask = Co.astype("bool")
    denominator = nonzero_mask.multiply(CLEN) + nonzero_mask.multiply(CLEN.T) - Co + nonzero_mask
    return _sparse_divide_nonzero(Co, denominator)


def _compute_L(Q):
    JQ = _jaccard(Q).multiply(Q)
    degree = 1.0 / JQ.sum(axis=1)
    Q_star = 0.5 * (JQ.multiply(degree) + JQ.multiply(degree.T))
    degree = Q_star.sum(axis=1)
    D = ssp.spdiags(degree.T, 0, Q.shape[0], Q.shape[0])
    return D - Q_star


def _sprof_go_diffuse(initial, seed_labels, Q, lamda):
    L = _compute_L(Q)
    kernel = inv((ssp.identity(Q.shape[0]) + L.multiply(lamda)).tocsc())[seed_labels.shape[0]:]
    return kernel.dot(ssp.vstack([seed_labels, ssp.csr_matrix(initial)])).toarray()
# ------------------------------------------------------------------------------- #


def _random_graph(n, rng):
    hits = [
        (i, j, float(rng.uniform(0.05, 1.0)))
        for i in range(n) for j in range(n)
        if i != j and rng.random() < 0.3
    ]
    return homology_graph(n, hits, identity_cutoff=0.1)


def test_homology_graph_symmetric_max_identity_with_cutoff():
    Q = homology_graph(3, [(0, 1, 0.4), (1, 0, 0.6), (1, 2, 0.05), (2, 2, 0.3)], identity_cutoff=0.1)
    expected = np.array([[1.0, 0.6, 0.0], [0.6, 1.0, 0.0], [0.0, 0.0, 1.0]])
    np.testing.assert_allclose(Q.toarray(), expected)


def test_laplacian_matches_sprof_go():
    Q = _random_graph(12, np.random.default_rng(0))
    np.testing.assert_allclose(diffusion_laplacian(Q).toarray(), np.asarray(_compute_L(Q).todense()), atol=1e-12)


@pytest.mark.parametrize("lamda", [0.5, 1.0])
def test_diffuse_matches_sprof_go_full_inverse(lamda):
    rng = np.random.default_rng(1)
    n_seed, n_query, n_labels = 7, 5, 6
    Q = _random_graph(n_seed + n_query, rng)
    seeds = ssp.csr_matrix((rng.random((n_seed, n_labels)) < 0.4).astype(float))
    initial = rng.random((n_query, n_labels))
    ours = diffuse(initial, seeds, Q, lamda=lamda, chunk_size=2)
    np.testing.assert_allclose(ours, _sprof_go_diffuse(initial, seeds, Q, lamda), atol=1e-10)


def test_isolated_query_keeps_its_prior():
    Q = homology_graph(3, [(0, 1, 0.9)])  # seed 0 - query 1 linked; query 2 isolated
    seeds = ssp.csr_matrix(np.array([[1.0, 0.0]]))
    out = diffuse(np.array([[0.0, 0.2], [0.3, 0.7]]), seeds, Q)
    np.testing.assert_allclose(out[1], [0.3, 0.7])
    assert out[0, 0] > 0


SEQUENCE_ALIGNERS = ("diamond", "mmseqs2", "blast")
_EXES = {"diamond": ("diamond",), "mmseqs2": ("mmseqs",), "blast": ("blastp", "makeblastdb")}
_SENSITIVITY = {"diamond": "very-sensitive", "mmseqs2": "sensitive", "blast": "sensitive"}


def _label_diffusion(aligner, work_dir, **kwargs):
    missing = [exe for exe in _EXES[aligner] if shutil.which(exe) is None]
    if missing:
        pytest.skip(f"{', '.join(missing)} not installed")
    return create_baseline(BaselineConfig(
        baseline_type="label_diffusion",
        aligner=aligner,
        sensitivity=_SENSITIVITY[aligner],
        k=25,
        e_value=1e-3,
        coverage_threshold=None,
        work_dir=str(work_dir),
        **kwargs,
    ))


@pytest.mark.alignment
@pytest.mark.parametrize("aligner", SEQUENCE_ALIGNERS)
def test_factory_builds_label_diffusion(tmp_path, aligner):
    baseline = _label_diffusion(aligner, tmp_path, diffusion_lambda=0.5, identity_cutoff=0.2)
    assert isinstance(baseline, LabelDiffusionBaseline)
    assert isinstance(baseline, AlignmentBasedBaseline) and not isinstance(baseline, DiamondBaseline)
    assert type(baseline.aligner) is ALIGNERS[aligner]
    assert baseline.aligner.k == 25 and baseline.aligner.evalue_threshold == 1e-3
    assert baseline.work_dir == baseline.aligner.work_dir
    assert baseline.lamda == 0.5 and baseline.identity_cutoff == 0.2
    cfg = baseline.to_config_dict()
    assert cfg["lamda"] == 0.5 and cfg["aligner"] == aligner


@pytest.mark.alignment
@pytest.mark.parametrize("aligner", SEQUENCE_ALIGNERS)
def test_config_round_trip_keeps_aligner_settings(tmp_path, aligner):
    baseline = _label_diffusion(aligner, tmp_path, diffusion_lambda=0.5)
    restored = LabelDiffusionBaseline.from_config_dict(baseline.to_config_dict())
    assert type(restored.aligner) is type(baseline.aligner)
    assert restored.to_config_dict() == baseline.to_config_dict()


@pytest.mark.alignment
def test_flat_diamond_config_still_loads(tmp_path):
    if shutil.which("diamond") is None:
        pytest.skip("DIAMOND not installed")
    # to_config_dict() of the DIAMOND-only implementation
    restored = LabelDiffusionBaseline.from_config_dict(dict(
        max_predictions=-1, scoring_scheme="bitscore", k=25, coverage_threshold=None,
        evalue_threshold=0.001, work_dir=str(tmp_path), db_basename="database",
        lamda=0.5, identity_cutoff=0.2, prior_predictions=None, prior_label_map=None,
        min_score=0.0, sensitivity="very-sensitive", diamond_exe="diamond",
    ))
    assert isinstance(restored.aligner, DiamondBaseline)
    assert restored.aligner.sensitivity == "very-sensitive" and restored.aligner.k == 25
    assert restored.lamda == 0.5 and restored.identity_cutoff == 0.2


def test_rejects_non_alignment_aligner():
    with pytest.raises(TypeError):
        LabelDiffusionBaseline(aligner=object())


SEQ_A = (
    "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLY"
    "THMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRER"
)
SEQ_B = (
    "MSDNGPQNQRNAPRITFGGPSDSTGSNQNGERSGARSKQRRPQGLPNNTASWFTALTQHGKEDLKFPRGQGVPINTNSSPDDQIGYYRRATRRI"
    "RGGDGKMKDLSPRWYFYYLGTGPEAGLPYGANKDGIIWVATEGALNTPKDHIGTRNPANNAAIVLQLPQGTTLPKGFYAEGSRGGSQASSRSSS"
)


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


@pytest.mark.alignment
@pytest.mark.parametrize("aligner", SEQUENCE_ALIGNERS)
def test_baseline_end_to_end_with_prior(tmp_path, aligner):
    prior_csv = tmp_path / "prior.csv"
    pd.DataFrame({
        "protein_id": ["Q1", "Q1", "Q2"],
        "go_term_id": ["GO:A", "GO:B", "GO:B"],
        "score": [0.1, 0.4, 0.9],
    }).to_csv(prior_csv, index=False)

    baseline = _label_diffusion(aligner, tmp_path / "work", prior_predictions=str(prior_csv))
    baseline.train(SimpleDataset({
        "R1": SimpleRecord("R1", SEQ_A, ["GO:A"]),
        "R2": SimpleRecord("R2", SEQ_B, ["GO:B"]),
    }))

    queries = [
        ("Q1", SimpleRecord("Q1", SEQ_A[:90] + "W" + SEQ_A[91:])),  # near-copy of R1
        ("Q2", SimpleRecord("Q2", "MAAAAGGGGPPPPSSSS" * 3)),         # no homologs
    ]
    scores = {(pid, term): s for pid, term, s in baseline.predict_batch_with_scores(queries, num_threads=2)}

    # Q1 gains GO:A from its seed R1; Q2 has no neighbours and keeps its prior.
    assert scores[("Q1", "GO:A")] > 0.1
    assert scores[("Q2", "GO:B")] == pytest.approx(0.9)
    assert ("Q2", "GO:A") not in scores


@pytest.mark.alignment
@pytest.mark.parametrize("aligner", SEQUENCE_ALIGNERS)
def test_baseline_without_prior_uses_seed_terms(tmp_path, aligner):
    baseline = _label_diffusion(aligner, tmp_path / "work")
    baseline.train(SimpleDataset({
        "R1": SimpleRecord("R1", SEQ_A, ["GO:A", "GO:C"]),
        "R2": SimpleRecord("R2", SEQ_B, ["GO:B"]),
    }))
    rows = baseline.predict_batch_with_scores([("Q1", SimpleRecord("Q1", SEQ_A))])
    assert {term for _, term, _ in rows} == {"GO:A", "GO:C"}
    assert all(0 < s <= 1 for _, _, s in rows)


# --- searches stubbed: no aligner executable needed --- #

def _offline_diffusion(tmp_path, monkeypatch, seen, **kwargs):
    """DIAMOND-backed diffusion whose graph search and solver record their inputs."""
    monkeypatch.setattr("profuse.models.baselines.diamond.check_executable", lambda exe: exe)
    baseline = LabelDiffusionBaseline(
        aligner=DiamondBaseline(work_dir=str(tmp_path / "ref"), db_basename="database"), **kwargs
    )

    def all_vs_all(references, queries, work_dir, num_threads=0):
        seen["work_dir"] = Path(work_dir)
        return []

    def fake_diffuse(initial, seed_labels, Q, *, lamda):
        seen["seed_labels"] = seed_labels.toarray()
        return initial

    monkeypatch.setattr(baseline.aligner, "all_vs_all_search", all_vs_all)
    monkeypatch.setattr("profuse.models.baselines.label_diffusion.diffuse", fake_diffuse)
    return baseline


def test_seed_labels_are_binary_for_duplicate_annotations(tmp_path, monkeypatch):
    seen = {}
    baseline = _offline_diffusion(tmp_path, monkeypatch, seen)
    # GO:A listed twice (e.g. two evidence codes); GO:Z is outside the label space.
    baseline.train_records = {"R1": SimpleRecord("R1", SEQ_A, ["GO:A", "GO:A", "GO:B", "GO:Z"])}
    baseline._diffuse_with_seeds(
        [("Q1", SimpleRecord("Q1", SEQ_A))], ["R1"], {"GO:A": 0, "GO:B": 1}, np.zeros((1, 2))
    )
    assert seen["seed_labels"].tolist() == [[1.0, 1.0]]


def test_graph_database_is_built_outside_the_reference_dir(tmp_path, monkeypatch):
    seen = {}
    baseline = _offline_diffusion(tmp_path, monkeypatch, seen)
    baseline.train_records = {"R1": SimpleRecord("R1", SEQ_A, ["GO:A"])}
    args = ([("Q1", SimpleRecord("Q1", SEQ_A))], ["R1"], {"GO:A": 0}, np.zeros((1, 1)))

    baseline._diffuse_with_seeds(*args)
    assert (tmp_path / "ref") not in seen["work_dir"].parents   # default: the system temp dir

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    baseline.tmp_dir = str(scratch)
    baseline._diffuse_with_seeds(*args)
    assert seen["work_dir"].parent == scratch


def test_only_foldseek_diffuses_without_query_sequences(tmp_path, monkeypatch):
    from profuse.models.baselines.foldseek import FoldseekBaseline

    monkeypatch.setattr("profuse.models.baselines.diamond.check_executable", lambda exe: exe)
    monkeypatch.setattr("profuse.models.baselines.foldseek.check_executable", lambda exe: exe)
    diamond = DiamondBaseline(work_dir=str(tmp_path / "d"))
    foldseek = FoldseekBaseline(work_dir=str(tmp_path / "f"), use_gpu=False)
    assert LabelDiffusionBaseline(aligner=diamond).needs_query_sequences
    assert not LabelDiffusionBaseline(aligner=foldseek).needs_query_sequences
