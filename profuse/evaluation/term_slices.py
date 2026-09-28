# profuse/evaluation/term_slices.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from profuse.data.goontology import OntologyAspect
from profuse.evaluation.schema import GroundTruth, Prediction


@dataclass(frozen=True)
class TermSlice:
    """A named slice = per-aspect set of term IDs to KEEP."""
    name: str
    keep_terms: Dict[OntologyAspect, set[str]]


def parse_term_filter_spec(spec: Optional[str]) -> list[tuple[str, float, float]]:
    """
    Parse: "depth:0-3;ia:5-max;frequency:0-100"
    Returns list of (property, min, max) where max can be +inf.
    Ranges are half-open [min, max); "min-min" (e.g. "ia:0-0") selects the exact value.
    """
    if not spec:
        return []

    out: list[tuple[str, float, float]] = []
    chunks = [c.strip() for c in spec.split(";") if c.strip()]
    for chunk in chunks:
        if ":" not in chunk or "-" not in chunk:
            raise ValueError(f"Invalid term filter chunk: {chunk!r} (expected 'prop:min-max')")
        prop, rng = chunk.split(":", 1)
        lo_s, hi_s = rng.split("-", 1)
        prop = prop.strip().lower()
        lo = float(lo_s.strip())
        hi_raw = hi_s.strip().lower()
        hi = float("inf") if hi_raw == "max" else float(hi_raw)
        out.append((prop, lo, hi))
    return out


def _normalize_property_name(prop: str) -> str:
    """
    Map aliases to canonical column names that may exist in df_terms.
    You can extend this list without touching evaluator.

    "frequency" is the number of training proteins annotated with the term
    (column "train_frequency"); "support" is the number of positives in the
    evaluated ground truth.
    """
    prop = prop.lower().strip()
    aliases = {
        "ic": "ia",            # some people say IC but you store IA
        "ia": "ia",
        "depth": "depth",
        "frequency": "train_frequency",
        "train_frequency": "train_frequency",
        "support": "support",
        "test_support": "support",
    }
    return aliases.get(prop, prop)


def spec_requires_train_frequency(spec: Optional[str]) -> bool:
    """True when any filter in spec slices terms by training frequency."""
    return any(
        _normalize_property_name(prop) == "train_frequency"
        for prop, _, _ in parse_term_filter_spec(spec)
    )


def build_slices_from_df_terms(
    df_terms,
    *,
    spec: str,
    ns_col: str = "ns",
    term_col: str = "term_id",
) -> list[TermSlice]:
    """
    Build slices from the per-term dataframe returned by MetricsCalculator.
    Assumes df_terms has at least:
      - term_id column
      - ns column (e.g., "MFO"/"BPO"/"CCO")
      - columns for properties in spec (depth/ia/train_frequency/support etc.)

    Each chunk in spec creates one TermSlice, not a cartesian product.
    Example: "depth:0-3;depth:3-max" -> two slices.
    """
    filters = parse_term_filter_spec(spec)
    slices: list[TermSlice] = []

    for (prop_raw, lo, hi) in filters:
        prop = _normalize_property_name(prop_raw)
        name = f"{prop_raw}:{lo}-{'max' if np.isinf(hi) else hi}"

        if prop not in df_terms.columns:
            # Be strict: this should fail fast; caller can catch and downgrade behavior.
            raise ValueError(f"df_terms missing column {prop!r} required by filter {name!r}")

        keep_terms: Dict[OntologyAspect, set[str]] = {}
        for ns in df_terms[ns_col].unique():
            ns_df = df_terms[df_terms[ns_col] == ns]
            vals = ns_df[prop].astype(float)

            if np.isinf(hi):
                mask = (vals >= lo)
            elif lo == hi:
                mask = (vals == lo)
            else:
                mask = (vals >= lo) & (vals < hi)

            terms = set(ns_df.loc[mask, term_col].astype(str).tolist())
            keep_terms[str(ns)] = terms  # ns is already "MFO"/"BPO"/"CCO" typically

        slices.append(TermSlice(name=name, keep_terms=keep_terms))

    return slices


def build_keep_mask_from_terms(
    idx_topo: Mapping[str, int],
    full_terms_in_order: Sequence[str],
    keep_terms: set[str],
) -> np.ndarray:
    """
    Build boolean mask over full topo space (length = len(full_terms_in_order)).
    idx_topo is the full mapping term->index (same ordering as full_terms_in_order).
    """
    keep = np.zeros(len(full_terms_in_order), dtype=bool)
    for t in keep_terms:
        j = idx_topo.get(t)
        if j is not None:
            keep[j] = True
    return keep


def apply_column_mask_views(
    preds: Dict[OntologyAspect, Prediction],
    gts: Dict[OntologyAspect, GroundTruth],
    keep_mask_by_aspect: Dict[OntologyAspect, np.ndarray],
) -> tuple[Dict[OntologyAspect, Prediction], Dict[OntologyAspect, GroundTruth]]:
    """
    Returns copies where columns with keep=False are zeroed/False.
    Does NOT change idx_topo (so alignment stays stable).
    """
    out_preds: Dict[OntologyAspect, Prediction] = {}
    out_gts: Dict[OntologyAspect, GroundTruth] = {}

    for a, gt in gts.items():
        keep = keep_mask_by_aspect.get(a)
        if keep is None:
            continue
        drop = np.flatnonzero(~keep)

        # GT
        gt2 = GroundTruth(ids=gt.ids, matrix=gt.matrix.copy(), namespace=gt.namespace, idx_topo=gt.idx_topo)
        if drop.size:
            gt2.matrix[:, drop] = False
        if gt.propagated_matrix is not None:
            gt2.propagated_matrix = gt.propagated_matrix.copy()
            if drop.size:
                gt2.propagated_matrix[:, drop] = 0
        out_gts[a] = gt2

        # Pred
        if a in preds:
            pr = preds[a]
            pr2 = Prediction(ids=pr.ids, matrix=pr.matrix.copy(), namespace=pr.namespace, idx_topo=pr.idx_topo)
            if drop.size:
                pr2.matrix[:, drop] = 0.0
            if pr.propagated_matrix is not None:
                pr2.propagated_matrix = pr.propagated_matrix.copy()
                if drop.size:
                    pr2.propagated_matrix[:, drop] = 0.0
            out_preds[a] = pr2

    return out_preds, out_gts
