from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Dict, Type, Mapping, Callable, Optional
from collections import defaultdict

@dataclass
class AlignmentHit:
    """
    Container for a single alignment hit (tool-agnostic).

    Fields:
        qseqid: query sequence ID
        sseqid: subject/template sequence ID
        bitscore: bit score
        evalue: expectation value
        pident: percent identity (0–100)
        qcovs: query coverage in percent (0–100)
        qlen: query length in residues
        slen: subject/template length in residues
        length: alignment length in residues
    """
    qseqid: str
    sseqid: str
    bitscore: float
    evalue: float
    pident: float      # percent
    qcovs: float       # percent
    qlen: int
    slen: int
    length: int
    tm_score: Optional[float] = None   # TM-score (Foldseek alntmscore, 0–1)

    # ---------- identities (ID, qID, tID, aID) ----------

    @property
    def identity(self) -> float:
        """ID_k(q): raw identity fraction."""
        return self.pident / 100.0

    @property
    def query_norm_identity(self) -> float:
        """qID_k(q): identity normalized by query length."""
        if self.qlen <= 0:
            return 0.0
        return self.identity * self.length / float(self.qlen)

    @property
    def template_norm_identity(self) -> float:
        """tID_k(q): identity normalized by template length."""
        if self.slen <= 0:
            return 0.0
        return self.identity * self.length / float(self.slen)

    @property
    def aligned_norm_identity(self) -> float:
        """aID_k(q): identity normalized by aligned residues (identity)."""
        return self.identity

    @property
    def query_coverage(self) -> float:
        """Query coverage as fraction."""
        return self.qcovs / 100.0


@dataclass
class TermScore:
    """
    Score for a GO term under a scoring scheme.
    """
    term: str
    score: float
    hits: List[AlignmentHit]   # all supporting hits


# ===========================================================================
# Abstract scoring scheme + registry
# ===========================================================================

class ScoringScheme(ABC):
    """Strategy interface for GO term scoring."""
    name: str  # short config name

    @abstractmethod
    def score(
        self,
        hits: List[AlignmentHit],
        train_records: Mapping[str, any],  # must have .get_go_terms()
        max_predictions: int,
    ) -> List[TermScore]:
        ...


_SCHEMES: Dict[str, Type[ScoringScheme]] = {}


def register_scheme(cls: Type[ScoringScheme]) -> Type[ScoringScheme]:
    if not getattr(cls, "name", None):
        raise ValueError(f"ScoringScheme {cls.__name__} must define `name`.")
    _SCHEMES[cls.name] = cls
    return cls


def get_scoring_scheme(name: str) -> ScoringScheme:
    try:
        return _SCHEMES[name]()
    except KeyError:
        raise ValueError(
            f"Unknown scoring scheme '{name}'. "
            f"Available: {sorted(_SCHEMES.keys())}"
        )


# ---------------------------------------------------------------------------
# Utility for scheme classes
# ---------------------------------------------------------------------------

# def _go_terms_for_hit(hit: AlignmentHit, train_records):
#     """Return GO terms for a hit's target; empty list if unknown."""
#     rec = train_records.get(hit.sseqid, None)
#     return rec.get_go_terms() if rec else []

def _go_terms(hit: AlignmentHit, train_records):
    rec = train_records.get(hit.sseqid)
    return rec.get_go_terms() if rec else []


def _weighted_sum_scheme(
    hits: List[AlignmentHit],
    train_records,
    max_predictions: int,
    weight_fn: Callable[[AlignmentHit], float],
) -> List[TermScore]:
    """
    Generic implementation for S1–S6 weighted-sum schemes:
        S(q) = Σ_k w_k(q) / Σ_k w_k     over templates that contain term q
    """
    total_w = sum(weight_fn(h) for h in hits)

    num = defaultdict(float)
    support = defaultdict(list)

    for h in hits:
        w = weight_fn(h)
        for go in _go_terms(h, train_records):
            num[go] += w
            support[go].append(h)

    scores = [
        TermScore(go, num[go] / total_w, support[go])
        for go in num
    ]
    scores.sort(key=lambda t: t.score, reverse=True)
    if max_predictions is None or max_predictions < 0:
        return scores
    return scores[:max_predictions]


def _max_scheme(
    hits: List[AlignmentHit],
    train_records,
    max_predictions: int,
    value_fn: Callable[[AlignmentHit], float],
) -> List[TermScore]:
    """
    Generic implementation for S8–S11:
        S(q) = max_k value_k(q)
    """
    best = {}
    support = defaultdict(list)

    for hit in hits:
        v = value_fn(hit)
        for go in _go_terms(hit, train_records):
            support[go].append(hit)
            if go not in best or v > best[go]:
                best[go] = v

    scores = [TermScore(go, score, support[go]) for go, score in best.items()]
    scores.sort(key=lambda t: t.score, reverse=True)
    if max_predictions is None or max_predictions < 0:
        return scores
    return scores[:max_predictions]


# ===========================================================================
# Scoring Schemes (S1–S11) – see paper for definitions
# Zhang, C., & Freddolino, L. (2024). A large-scale assessment of sequence database search tools for homology-based protein function prediction. Briefings in Bioinformatics, 25(4).
# ===========================================================================

# ------------------------------
# S1: bitscore-weighted
# S₁(q) = (Σ bitscore_k(q)) / (Σ bitscore_k over K(q))
# ------------------------------
@register_scheme
class Bitscore(ScoringScheme):  # S1
    name = "bitscore"
    def score(self, hits, train_records, max_predictions):
        return _weighted_sum_scheme(hits, train_records, max_predictions,
                                    weight_fn=lambda h: h.bitscore)

# ------------------------------
# S2: bitscore * ID
# S₂(q) = Σ(bitscore_k * ID_k(q)) / Σ(bitscore_k * ID_k)
# ------------------------------
@register_scheme
class BitscoreIdentity(ScoringScheme):  # S2
    name = "bitscore_identity"
    def score(self, hits, train_records, max_predictions):
        return _weighted_sum_scheme(hits, train_records, max_predictions,
                                    weight_fn=lambda h: h.bitscore * h.identity)


# ------------------------------
# S3: query-normalized identity
# S₃(q) = Σ qID_k(q) / Σ qID_k
# ------------------------------
@register_scheme
class QueryNormIdentity(ScoringScheme):  # S3
    name = "query_norm_identity"
    def score(self, hits, train_records, max_predictions):
        return _weighted_sum_scheme(hits, train_records, max_predictions,
                                    weight_fn=lambda h: h.query_norm_identity)


# ------------------------------
# S4: template-normalized identity
# S₄(q) = Σ tID_k(q) / Σ tID_k
# ------------------------------
@register_scheme
class TemplateNormIdentity(ScoringScheme):  # S4
    name = "template_norm_identity"
    def score(self, hits, train_records, max_predictions):
        return _weighted_sum_scheme(hits, train_records, max_predictions,
                                    weight_fn=lambda h: h.template_norm_identity)


# ------------------------------
# S5: aligned-length-normalized identity
# S₅(q) = Σ aID_k(q) / Σ aID_k
# ------------------------------
@register_scheme
class AlignedNormIdentity(ScoringScheme):  # S5
    name = "aligned_norm_identity"
    def score(self, hits, train_records, max_predictions):
        return _weighted_sum_scheme(hits, train_records, max_predictions,
                                    weight_fn=lambda h: h.aligned_norm_identity)


# ------------------------------
# S6: raw identity, same numerator/denominator structure
# S₆(q) = Σ ID_k(q) / Σ ID_k
# ------------------------------
@register_scheme
class Identity(ScoringScheme):  # S6
    name = "identity"
    def score(self, hits, train_records, max_predictions):
        return _weighted_sum_scheme(hits, train_records, max_predictions,
                                    weight_fn=lambda h: h.identity)


# ------------------------------
# S7: frequency of templates with GO term q
# S₇(q) = K(q) / K
# ------------------------------
@register_scheme
class TemplateFrequency(ScoringScheme):  # S7
    name = "template_frequency"

    def score(self, hits, train_records, max_predictions):
        total = len(hits)
        if total == 0:
            return []

        counts = defaultdict(int)
        support = defaultdict(list)

        for hit in hits:
            for go in _go_terms(hit, train_records):
                counts[go] += 1
                support[go].append(hit)

        scores = [
            TermScore(go, counts[go] / total, support[go])
            for go in counts
        ]
        scores.sort(key=lambda t: t.score, reverse=True)
        if max_predictions is None or max_predictions < 0:
            return scores
        return scores[:max_predictions]


# ------------------------------
# S8: max qID
# S₈(q) = max_k qID_k(q)
# ------------------------------
@register_scheme
class MaxQueryNormIdentity(ScoringScheme):  # S8
    name = "max_query_norm_identity"
    def score(self, hits, train_records, max_predictions):
        return _max_scheme(hits, train_records, max_predictions,
                           value_fn=lambda h: h.query_norm_identity)


# ------------------------------
# S9: max tID
# S₉(q) = max_k tID_k(q)
# ------------------------------
@register_scheme
class MaxTemplateNormIdentity(ScoringScheme):  # S9
    name = "max_template_norm_identity"
    def score(self, hits, train_records, max_predictions):
        return _max_scheme(hits, train_records, max_predictions,
                           value_fn=lambda h: h.template_norm_identity)

# ------------------------------
# S10: max aID
# S₁₀(q) = max_k aID_k(q)
# ------------------------------
@register_scheme
class MaxAlignedNormIdentity(ScoringScheme):  # S10
    name = "max_aligned_norm_identity"
    def score(self, hits, train_records, max_predictions):
        return _max_scheme(hits, train_records, max_predictions,
                           value_fn=lambda h: h.aligned_norm_identity)

# ------------------------------
# S11: max ID
# S₁₁(q) = max_k ID_k(q)
# ------------------------------
@register_scheme
class MaxIdentity(ScoringScheme):  # S11
    name = "max_identity"
    def score(self, hits, train_records, max_predictions):
        return _max_scheme(hits, train_records, max_predictions,
                           value_fn=lambda h: h.identity)

# ------------------------------
# S12: TM-score weighted (Foldseek-only)
# S₁₂(q) = (Σ tmscore_k(q)) / (Σ tmscore_k)
# ------------------------------
@register_scheme
class TmScore(ScoringScheme):  # S12
    name = "tm_score"
    def score(self, hits, train_records, max_predictions):
        return _weighted_sum_scheme(hits, train_records, max_predictions,
                                    weight_fn=lambda h: h.tm_score if h.tm_score is not None else 0.0)


# ------------------------------
# S13: max TM-score (Foldseek-only)
# S₁₃(q) = max_k tmscore_k(q)
# ------------------------------
@register_scheme
class MaxTmScore(ScoringScheme):  # S13
    name = "max_tm_score"
    def score(self, hits, train_records, max_predictions):
        return _max_scheme(hits, train_records, max_predictions,
                           value_fn=lambda h: h.tm_score if h.tm_score is not None else 0.0)
