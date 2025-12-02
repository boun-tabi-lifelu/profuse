from dataclasses import dataclass, field
from typing import Dict, List, Set, Optional, Literal, Any, Tuple

import logging

from profuse.data.dataset import ProteinDataset, ProteinRecord, GOAnnotation, OntologyAspect
from profuse.data.dataset_manager import ProteinDatasetManager

logger = logging.getLogger(__name__)

@dataclass
class PerProteinComparison:
    uid: str

    # basic presence
    in_a: bool = False
    in_b: bool = False

    # sequences
    sequence_equal: bool = True
    seq_len_a: Optional[int] = None
    seq_len_b: Optional[int] = None
    has_seq_a: bool = False
    has_seq_b: bool = False

    # GO terms (per aspect)
    go_terms_equal: bool = True
    go_terms_diff_by_aspect: Dict[str, Dict[str, Set[str]]] = field(
        default_factory=dict
    )  # aspect -> {"only_in_a", "only_in_b"}

    # Structures
    structures_equal: bool = True
    struct_ids_only_a: Set[str] = field(default_factory=set)
    struct_ids_only_b: Set[str] = field(default_factory=set)
    preferred_structure_equal: bool = True
    preferred_structure_a: Optional[str] = None
    preferred_structure_b: Optional[str] = None

    # Split metadata
    splits_equal: bool = True
    splits_diff: Dict[str, Tuple[Any, Any]] = field(default_factory=dict)


@dataclass
class DatasetComparisonResult:
    name_a: str
    name_b: str

    # global-level stats
    n_proteins_a: int
    n_proteins_b: int
    shared_proteins: int
    only_in_a: Set[str]
    only_in_b: Set[str]

    # aggregated counts
    n_sequence_mismatches: int = 0
    n_go_mismatches: int = 0
    n_structure_mismatches: int = 0
    n_preferred_structure_mismatches: int = 0
    n_split_meta_mismatches: int = 0

    # per-aspect GO mismatches (just counts)
    go_mismatch_counts_by_aspect: Dict[str, int] = field(default_factory=dict)

    # optional detailed info
    per_protein: Dict[str, PerProteinComparison] = field(default_factory=dict)


def _go_terms_by_aspect(rec: ProteinRecord) -> Dict[str, Set[str]]:
    """
    Return aspect -> set(term_id) for a record.
    Aspects with no terms are omitted.
    """
    by_asp: Dict[str, Set[str]] = {}
    for ann in rec.go_annotations:
        if ann.term_id is None:
            continue
        asp = ann.aspect or "UNKNOWN"
        by_asp.setdefault(asp, set()).add(ann.term_id)
    return by_asp


def _structures_keys(rec: ProteinRecord) -> Set[str]:
    """
    Return the canonical set of structure keys (same as dict keys) for comparison.
    """
    return set(rec.structures.keys())


def _split_meta(rec: ProteinRecord) -> Dict[str, Any]:
    """
    Get split metadata dict (rec.metadata["splits"]) if present, else {}.
    """
    meta = getattr(rec, "metadata", {}) or {}
    splits = meta.get("splits", {}) or {}
    # make sure we don't mutate the original
    return dict(splits)


def compare_datasets(
    ds_a: ProteinDataset,
    ds_b: ProteinDataset,
    *,
    name_a: str = "A",
    name_b: str = "B",
    aspects: Optional[List[OntologyAspect]] = None,
    compare_splits: bool = True,
    detailed: bool = True,
) -> DatasetComparisonResult:
    """
    Compare two ProteinDataset objects.

    Checks:
        - protein counts and ID sets
        - sequence equality
        - GO annotations (overall + per aspect)
        - structure IDs (based on record.structures keys)
        - preferred_structure_id
        - split metadata under record.metadata["splits"] (optional)

    Args:
        ds_a, ds_b: ProteinDataset instances to compare.
        name_a, name_b: Human-readable names (for logging / reporting).
        aspects: If given, limit GO comparison to these aspects ("MFO", "BPO", "CCO").
                 If None, all aspects present in records are considered.
        compare_splits: Whether to compare record.metadata["splits"].
        detailed: If True, populate per_protein diffs for all shared proteins.
                  If False, only aggregate counts are computed.

    Returns:
        DatasetComparisonResult
    """
    ids_a = set(ds_a.get_protein_ids())
    ids_b = set(ds_b.get_protein_ids())
    shared = ids_a & ids_b

    only_in_a = ids_a - ids_b
    only_in_b = ids_b - ids_a

    result = DatasetComparisonResult(
        name_a=name_a,
        name_b=name_b,
        n_proteins_a=len(ids_a),
        n_proteins_b=len(ids_b),
        shared_proteins=len(shared),
        only_in_a=only_in_a,
        only_in_b=only_in_b,
    )

    # For GO aspect stats
    aspect_mismatch_counts: Dict[str, int] = {}

    logger.info(
        "Comparing datasets '%s' and '%s': %d vs %d proteins, %d shared, %d only in %s, %d only in %s",
        name_a,
        name_b,
        result.n_proteins_a,
        result.n_proteins_b,
        result.shared_proteins,
        len(only_in_a),
        name_a,
        len(only_in_b),
        name_b,
    )

    # Compare each shared protein
    for uid in sorted(shared):
        rec_a = ds_a.get_protein_record(uid)
        rec_b = ds_b.get_protein_record(uid)
        if rec_a is None or rec_b is None:
            # This shouldn't happen given shared set, but just in case
            logger.warning("Protein %s present in shared set but missing from one dataset", uid)
            continue

        # Prepare per-protein container if needed
        if detailed:
            pcmp = PerProteinComparison(uid=uid, in_a=True, in_b=True)
        else:
            pcmp = None  # type: ignore

        # ---- Sequences ----
        seq_a = rec_a.sequence
        seq_b = rec_b.sequence
        has_seq_a = seq_a is not None
        has_seq_b = seq_b is not None

        seq_equal = (seq_a == seq_b) if (has_seq_a and has_seq_b) else (not has_seq_a and not has_seq_b)

        if not seq_equal:
            result.n_sequence_mismatches += 1

        if detailed and pcmp is not None:
            pcmp.sequence_equal = seq_equal
            pcmp.has_seq_a = has_seq_a
            pcmp.has_seq_b = has_seq_b
            pcmp.seq_len_a = len(seq_a) if seq_a is not None else None
            pcmp.seq_len_b = len(seq_b) if seq_b is not None else None

        # ---- GO annotations ----
        go_a = _go_terms_by_aspect(rec_a)
        go_b = _go_terms_by_aspect(rec_b)

        # Determine aspects to check
        if aspects is not None:
            asp_list = list(aspects)
        else:
            asp_list = sorted(set(go_a.keys()) | set(go_b.keys()))

        go_equal_overall = True
        per_asp_diff: Dict[str, Dict[str, Set[str]]] = {}

        for asp in asp_list:
            terms_a = go_a.get(asp, set())
            terms_b = go_b.get(asp, set())

            only_a = terms_a - terms_b
            only_b = terms_b - terms_a

            if only_a or only_b:
                go_equal_overall = False
                aspect_mismatch_counts[asp] = aspect_mismatch_counts.get(asp, 0) + 1
                if detailed and pcmp is not None:
                    per_asp_diff[asp] = {
                        "only_in_a": only_a,
                        "only_in_b": only_b,
                    }

        if not go_equal_overall:
            result.n_go_mismatches += 1

        if detailed and pcmp is not None:
            pcmp.go_terms_equal = go_equal_overall
            pcmp.go_terms_diff_by_aspect = per_asp_diff

        # ---- Structures ----
        struct_ids_a = _structures_keys(rec_a)
        struct_ids_b = _structures_keys(rec_b)

        struct_only_a = struct_ids_a - struct_ids_b
        struct_only_b = struct_ids_b - struct_ids_a
        structs_equal = not struct_only_a and not struct_only_b

        if not structs_equal:
            result.n_structure_mismatches += 1

        # preferred structures
        pref_a = rec_a.preferred_structure_id
        pref_b = rec_b.preferred_structure_id
        pref_equal = (pref_a == pref_b)

        if not pref_equal:
            result.n_preferred_structure_mismatches += 1

        if detailed and pcmp is not None:
            pcmp.structures_equal = structs_equal
            pcmp.struct_ids_only_a = struct_only_a
            pcmp.struct_ids_only_b = struct_only_b
            pcmp.preferred_structure_equal = pref_equal
            pcmp.preferred_structure_a = pref_a
            pcmp.preferred_structure_b = pref_b

        # ---- Split metadata ----
        if compare_splits:
            splits_a = _split_meta(rec_a)
            splits_b = _split_meta(rec_b)

            if splits_a != splits_b:
                result.n_split_meta_mismatches += 1

                if detailed and pcmp is not None:
                    pcmp.splits_equal = False

                    # crude diff: union of keys at top level
                    all_split_types = set(splits_a.keys()) | set(splits_b.keys())
                    for st in sorted(all_split_types):
                        va = splits_a.get(st)
                        vb = splits_b.get(st)
                        if va != vb:
                            pcmp.splits_diff[st] = (va, vb)
            else:
                if detailed and pcmp is not None:
                    pcmp.splits_equal = True

        if detailed and pcmp is not None:
            result.per_protein[uid] = pcmp

    result.go_mismatch_counts_by_aspect = aspect_mismatch_counts
    return result


def pretty_print_comparison(res: DatasetComparisonResult, max_examples: int = 10) -> None:
    """
    Log / print a human-readable summary of DatasetComparisonResult.
    """
    logger.info("=== Dataset Comparison Summary (%s vs %s) ===", res.name_a, res.name_b)
    logger.info("Proteins in %s: %d", res.name_a, res.n_proteins_a)
    logger.info("Proteins in %s: %d", res.name_b, res.n_proteins_b)
    logger.info("Shared proteins: %d", res.shared_proteins)
    logger.info("Only in %s: %d", res.name_a, len(res.only_in_a))
    logger.info("Only in %s: %d", res.name_b, len(res.only_in_b))

    if res.only_in_a:
        ex = list(sorted(res.only_in_a))[:max_examples]
        logger.info("Examples only in %s: %s%s", res.name_a, ex, " ..." if len(res.only_in_a) > max_examples else "")
    if res.only_in_b:
        ex = list(sorted(res.only_in_b))[:max_examples]
        logger.info("Examples only in %s: %s%s", res.name_b, ex, " ..." if len(res.only_in_b) > max_examples else "")

    logger.info("Sequence mismatches (shared proteins): %d", res.n_sequence_mismatches)
    logger.info("GO annotation mismatches (shared proteins): %d", res.n_go_mismatches)
    if res.go_mismatch_counts_by_aspect:
        for asp, cnt in sorted(res.go_mismatch_counts_by_aspect.items()):
            logger.info("  GO mismatches in aspect %s: %d proteins", asp, cnt)

    logger.info("Structure ID mismatches (shared proteins): %d", res.n_structure_mismatches)
    logger.info("Preferred structure mismatches (shared proteins): %d", res.n_preferred_structure_mismatches)
    logger.info("Split metadata mismatches (shared proteins): %d", res.n_split_meta_mismatches)

    # a few detailed examples if available
    if res.per_protein:
        mismatched_uids = [
            uid for uid, p in res.per_protein.items()
            if (not p.sequence_equal
                or not p.go_terms_equal
                or not p.structures_equal
                or not p.preferred_structure_equal
                or not p.splits_equal)
        ]
        if mismatched_uids:
            logger.info("Example proteins with any mismatch (up to %d):", max_examples)
            for uid in mismatched_uids[:max_examples]:
                p = res.per_protein[uid]
                logger.info("  - %s:", uid)
                if not p.sequence_equal:
                    logger.info("      sequence: len_a=%s len_b=%s", p.seq_len_a, p.seq_len_b)
                if not p.go_terms_equal:
                    for asp, diff in p.go_terms_diff_by_aspect.items():
                        logger.info(
                            "      GO[%s]: only_in_%s=%d, only_in_%s=%d",
                            asp,
                            res.name_a,
                            len(diff.get("only_in_a", [])),
                            res.name_b,
                            len(diff.get("only_in_b", [])),
                        )
                if not p.structures_equal or not p.preferred_structure_equal:
                    logger.info(
                        "      structures: only_in_%s=%d, only_in_%s=%d, pref_a=%s, pref_b=%s",
                        res.name_a,
                        len(p.struct_ids_only_a),
                        res.name_b,
                        len(p.struct_ids_only_b),
                        p.preferred_structure_a,
                        p.preferred_structure_b,
                    )
                if not p.splits_equal and p.splits_diff:
                    logger.info("      split metadata diff: %s", p.splits_diff)

if __name__ == "__main__":

    ds_profuse = ProteinDatasetManager(
        source = "profuse-cafa5",
        download_if_missing = True,
        report_stats = True,
        dataset_name="profuse-cafa5",
    )
    ds_profuse.ensure_ready()
    ds_profuse = ds_profuse.dataset

    ds_cafa5 = ProteinDatasetManager(
        source = "cafa5",
        download_if_missing = True,
        report_stats = True,
        dataset_name="cafa5",
    )
    ds_cafa5.ensure_ready()
    ds_cafa5 = ds_cafa5.dataset

    cmp_res = compare_datasets(
        ds_profuse,
        ds_cafa5,
        name_a="profuse-cafa5",
        name_b="cafa5",
        aspects=["MFO", "BPO", "CCO"],
        compare_splits=True,
        detailed=True,
    )

    pretty_print_comparison(cmp_res)
