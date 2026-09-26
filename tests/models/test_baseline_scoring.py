from fractions import Fraction

import pytest

from profuse.data.dataset import GOAnnotation, ProteinRecord
from profuse.models.baselines.alignment_based import AlignmentBasedBaseline
from profuse.models.baselines.scoring import AlignmentHit, get_scoring_scheme


ASPECT_TERMS = {
    "MFO": {
        "shared": "GO:1000001",
        "left": "GO:1000002",
        "right": "GO:1000003",
        "extra": "GO:1000004",
    },
    "BPO": {
        "shared": "GO:2000001",
        "left": "GO:2000002",
        "right": "GO:2000003",
        "extra": "GO:2000004",
    },
    "CCO": {
        "shared": "GO:3000001",
        "left": "GO:3000002",
        "right": "GO:3000003",
        "extra": "GO:3000004",
    },
}

EXPECTED_SCORES = {
    "bitscore": {
        "shared": Fraction(14, 15),
        "left": Fraction(2, 3),
        "right": Fraction(1, 3),
        "extra": Fraction(1, 15),
    },
    "bitscore_identity": {
        "shared": Fraction(57, 58),
        "left": Fraction(45, 58),
        "right": Fraction(13, 58),
        "extra": Fraction(1, 58),
    },
    "query_norm_identity": {
        "shared": Fraction(51, 55),
        "left": Fraction(36, 55),
        "right": Fraction(19, 55),
        "extra": Fraction(4, 55),
    },
    "template_norm_identity": {
        "shared": Fraction(33, 34),
        "left": Fraction(9, 17),
        "right": Fraction(8, 17),
        "extra": Fraction(1, 34),
    },
    "aligned_norm_identity": {
        "shared": Fraction(15, 17),
        "left": Fraction(9, 17),
        "right": Fraction(8, 17),
        "extra": Fraction(2, 17),
    },
    "identity": {
        "shared": Fraction(15, 17),
        "left": Fraction(9, 17),
        "right": Fraction(8, 17),
        "extra": Fraction(2, 17),
    },
    "template_frequency": {
        "shared": Fraction(2, 3),
        "left": Fraction(1, 3),
        "right": Fraction(2, 3),
        "extra": Fraction(1, 3),
    },
    "max_query_norm_identity": {
        "shared": Fraction(18, 25),
        "left": Fraction(18, 25),
        "right": Fraction(3, 10),
        "extra": Fraction(2, 25),
    },
    "max_template_norm_identity": {
        "shared": Fraction(18, 25),
        "left": Fraction(18, 25),
        "right": Fraction(3, 5),
        "extra": Fraction(1, 25),
    },
    "max_aligned_norm_identity": {
        "shared": Fraction(9, 10),
        "left": Fraction(9, 10),
        "right": Fraction(3, 5),
        "extra": Fraction(1, 5),
    },
    "max_identity": {
        "shared": Fraction(9, 10),
        "left": Fraction(9, 10),
        "right": Fraction(3, 5),
        "extra": Fraction(1, 5),
    },
}


class StubAlignmentBaseline(AlignmentBasedBaseline):
    def __init__(self, raw_hits, **kwargs):
        self._raw_hits = list(raw_hits)
        super().__init__(**kwargs)

    def _build_database(self, train_data):
        return None

    def _run_alignment_search(self, query_seq, query_id):
        return list(self._raw_hits)


def _build_train_records(aspect):
    terms = ASPECT_TERMS[aspect]
    return {
        "T1": ProteinRecord(
            uid="T1",
            sequence="M" * 100,
            go_annotations=[
                GOAnnotation(terms["shared"], aspect),
                GOAnnotation(terms["left"], aspect),
            ],
        ),
        "T2": ProteinRecord(
            uid="T2",
            sequence="M" * 50,
            go_annotations=[
                GOAnnotation(terms["shared"], aspect),
                GOAnnotation(terms["right"], aspect),
            ],
        ),
        "T3": ProteinRecord(
            uid="T3",
            sequence="M" * 200,
            go_annotations=[
                GOAnnotation(terms["right"], aspect),
                GOAnnotation(terms["extra"], aspect),
            ],
        ),
    }


def _build_raw_hits(query_id="QUERY1"):
    return [
        {
            "qseqid": query_id,
            "sseqid": "T1",
            "bitscore": 100.0,
            "evalue": 1e-50,
            "pident": 90.0,
            "qcovs": 90.0,
            "qlen": 100,
            "slen": 100,
            "length": 80,
        },
        {
            "qseqid": query_id,
            "sseqid": "T2",
            "bitscore": 40.0,
            "evalue": 1e-20,
            "pident": 60.0,
            "qcovs": 80.0,
            "qlen": 100,
            "slen": 50,
            "length": 50,
        },
        {
            "qseqid": query_id,
            "sseqid": "T3",
            "bitscore": 10.0,
            "evalue": 1e-5,
            "pident": 20.0,
            "qcovs": 70.0,
            "qlen": 100,
            "slen": 200,
            "length": 40,
        },
    ]


def _build_hits(query_id="QUERY1"):
    return [AlignmentHit(**hit) for hit in _build_raw_hits(query_id)]


def _score_map(term_scores):
    return {term_score.term: term_score.score for term_score in term_scores}


def _expected_score_map(aspect, scheme_name):
    terms = ASPECT_TERMS[aspect]
    expected = EXPECTED_SCORES[scheme_name]
    return {terms[label]: float(score) for label, score in expected.items()}


def test_alignment_hit_derived_metrics():
    hit = _build_hits()[1]

    assert hit.identity == pytest.approx(0.6)
    assert hit.query_norm_identity == pytest.approx(0.3)
    assert hit.template_norm_identity == pytest.approx(0.6)
    assert hit.aligned_norm_identity == pytest.approx(0.6)
    assert hit.query_coverage == pytest.approx(0.8)


@pytest.mark.parametrize("aspect", ["MFO", "BPO", "CCO"])
@pytest.mark.parametrize("scheme_name", sorted(EXPECTED_SCORES))
def test_scoring_schemes_match_expected_scores_for_each_aspect(aspect, scheme_name):
    term_scores = get_scoring_scheme(scheme_name).score(
        hits=_build_hits(),
        train_records=_build_train_records(aspect),
        max_predictions=10,
    )

    assert _score_map(term_scores) == pytest.approx(_expected_score_map(aspect, scheme_name))


@pytest.mark.parametrize("scheme_name", ["bitscore", "template_frequency", "max_identity"])
def test_negative_max_predictions_return_all_terms(scheme_name):
    term_scores = get_scoring_scheme(scheme_name).score(
        hits=_build_hits(),
        train_records=_build_train_records("MFO"),
        max_predictions=-1,
    )

    assert len(term_scores) == 4
    assert _score_map(term_scores) == pytest.approx(_expected_score_map("MFO", scheme_name))


@pytest.mark.parametrize("aspect", ["MFO", "BPO", "CCO"])
def test_alignment_baseline_best_hit_returns_all_top_hit_terms_when_unlimited(aspect, tmp_path):
    baseline = StubAlignmentBaseline(
        raw_hits=_build_raw_hits(),
        scoring_scheme="best_hit",
        max_predictions=-1,
        work_dir=str(tmp_path / aspect.lower()),
    )
    baseline.train_records = _build_train_records(aspect)

    record = ProteinRecord(uid="QUERY1", sequence="M" * 100)

    expected_terms = [
        ASPECT_TERMS[aspect]["shared"],
        ASPECT_TERMS[aspect]["left"],
    ]
    assert baseline.predict("QUERY1", record) == expected_terms
    assert baseline.predict_with_scores("QUERY1", record) == [
        (term, 1.0) for term in expected_terms
    ]


def test_alignment_baseline_weighted_scheme_truncates_to_top_terms(tmp_path):
    baseline = StubAlignmentBaseline(
        raw_hits=_build_raw_hits(),
        scoring_scheme="bitscore",
        max_predictions=2,
        work_dir=str(tmp_path / "bitscore"),
    )
    baseline.train_records = _build_train_records("MFO")

    scored = baseline.predict_with_scores(
        "QUERY1",
        ProteinRecord(uid="QUERY1", sequence="M" * 100),
    )

    assert [term for term, _ in scored] == ["GO:1000001", "GO:1000002"]
    assert [score for _, score in scored] == pytest.approx(
        [float(Fraction(14, 15)), float(Fraction(2, 3))]
    )


def test_unknown_scoring_scheme_raises_clear_error():
    with pytest.raises(ValueError, match="Unknown scoring scheme"):
        get_scoring_scheme("not_a_real_scheme")


def test_duplicate_hsps_count_each_template_once(tmp_path):
    # T1 reported twice (two HSPs); only its best HSP (bitscore 100) should count.
    raw_hits = _build_raw_hits()
    raw_hits.insert(1, {**raw_hits[0], "bitscore": 30.0})
    baseline = StubAlignmentBaseline(
        raw_hits=raw_hits,
        scoring_scheme="bitscore",
        work_dir=str(tmp_path / "dup"),
    )
    baseline.train_records = _build_train_records("MFO")

    hits = baseline._convert_hits(raw_hits)
    assert [(h.sseqid, h.bitscore) for h in hits] == [("T1", 100.0), ("T2", 40.0), ("T3", 10.0)]

    scored = dict(baseline.predict_with_scores("QUERY1", ProteinRecord(uid="QUERY1", sequence="M" * 100)))
    assert scored == pytest.approx(_expected_score_map("MFO", "bitscore"))


def test_duplicate_hsps_keep_best_even_when_reported_later(tmp_path):
    raw_hits = _build_raw_hits()
    raw_hits.append({**raw_hits[2], "bitscore": 55.0})  # T3 again, better HSP last
    baseline = StubAlignmentBaseline(raw_hits=raw_hits, work_dir=str(tmp_path / "dup_late"))
    baseline.train_records = _build_train_records("MFO")

    hits = baseline._convert_hits(raw_hits)
    assert [(h.sseqid, h.bitscore) for h in hits] == [("T1", 100.0), ("T2", 40.0), ("T3", 55.0)]
