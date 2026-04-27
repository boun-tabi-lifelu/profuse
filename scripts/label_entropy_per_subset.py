#!/usr/bin/env python3
"""
Compute label entropy for saved split subsets.

The entropy is the Shannon entropy over GO-term frequencies within a subset:

    p(term | subset) = (# proteins in subset annotated with term) / (total term assignments in subset)
    H(labels | subset) = -sum_t p(t) * log2(p(t))

Term assignments are deduplicated per protein-term pair before counting, so the
same GO term is counted at most once per protein.

This script reads the split artifacts written by `profuse create-split`, using:
  - `test.txt`
  - `test_annotations.tsv`
  - `test_<subset>.txt`
  - `test_<subset>_annotations.tsv`

Examples:
    python scripts/label_entropy_per_subset.py \
        --split-dir data/benchmarks/my_split \
        --output-format table

    python scripts/label_entropy_per_subset.py \
        --split-dir data/benchmarks/my_split \
        --subsets easy,hard \
        --aspect BPO \
        --output-format json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


DIFFICULTY_BUCKET_ORDER = {"hard": 0, "medium": 1, "easy": 2}
SIMILARITY_BUCKET_ORDER = {"easy": 0, "remote": 1, "intermediate": 2, "hard": 3}
ASPECT_CHOICES = ("all", "MFO", "BPO", "CCO")


@dataclass
class SubsetEntropyRow:
    subset: str
    proteins: int
    annotated_proteins: int
    annotation_coverage: float
    total_labels: int
    unique_terms: int
    mean_labels_per_protein: float
    median_labels_per_protein: float
    max_labels_per_protein: int
    label_entropy_bits: float
    normalized_label_entropy: float
    effective_num_terms: float


def _load_ids(path: Path) -> list[str]:
    if not path.exists():
        return []

    ids: list[str] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        first_line = handle.readline().strip()
        handle.seek(0)

        if "," in first_line and first_line.lower().startswith("uid"):
            reader = csv.DictReader(handle)
            for row in reader:
                uid = str(row.get("uid", "")).strip()
                if uid:
                    ids.append(uid)
            return ids

        for line in handle:
            uid = line.strip()
            if uid and not uid.startswith("#"):
                ids.append(uid)

    return ids


def _is_truthy(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "t", "yes", "y"}


def _load_subset_memberships(path: Path) -> tuple[list[str], dict[str, list[str]]]:
    if not path.exists():
        return [], {}

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        col_map = {name.lower(): name for name in fieldnames}
        uid_col = col_map.get("uid") or col_map.get("entryid")
        if uid_col is None:
            return [], {}

        subset_columns = [name for name in fieldnames if name != uid_col]
        test_ids: list[str] = []
        subset_ids: dict[str, list[str]] = {name: [] for name in subset_columns}

        for row in reader:
            uid = str(row.get(uid_col, "")).strip()
            if not uid:
                continue
            test_ids.append(uid)
            for subset_name in subset_columns:
                if _is_truthy(str(row.get(subset_name, ""))):
                    subset_ids[subset_name].append(uid)

    subset_ids = {name: ids for name, ids in subset_ids.items() if ids}
    return test_ids, subset_ids


def _load_annotations(
    path: Path,
    *,
    aspect: str,
) -> dict[str, set[str]]:
    if not path.exists():
        return {}

    labels_by_uid: dict[str, set[str]] = defaultdict(set)
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fieldnames = reader.fieldnames or []
        col_map = {name.lower(): name for name in fieldnames}
        entry_col = col_map.get("entryid") or col_map.get("uid")
        term_col = col_map.get("term")
        aspect_col = col_map.get("aspect")

        if entry_col is None or term_col is None:
            raise ValueError(
                f"Could not find EntryID/term columns in annotation file: {path}"
            )

        for row in reader:
            uid = str(row.get(entry_col, "")).strip()
            term = str(row.get(term_col, "")).strip()
            ann_aspect = str(row.get(aspect_col, "")).strip() if aspect_col else ""
            if not uid or not term:
                continue
            if aspect != "all" and ann_aspect != aspect:
                continue
            labels_by_uid[uid].add(term)

    return dict(labels_by_uid)


def _subset_sort_key(name: str) -> tuple[int, str, int]:
    if name == "test":
        return (0, "", 0)

    match = re.fullmatch(r"(?:lt|seq|struct)_(\d+)", name)
    if match:
        return (1, name.split("_", 1)[0], int(match.group(1)))

    difficulty_match = re.fullmatch(r"(seq|struct)_(hard|medium|easy)", name)
    if difficulty_match:
        prefix, bucket = difficulty_match.groups()
        return (2, prefix, DIFFICULTY_BUCKET_ORDER[bucket])

    if name in SIMILARITY_BUCKET_ORDER:
        return (3, "similarity", SIMILARITY_BUCKET_ORDER[name])

    return (4, name, 0)


def _discover_subset_names(split_dir: Path) -> list[str]:
    names: set[str] = set()

    for path in split_dir.glob("test_*.txt"):
        subset = path.stem.removeprefix("test_")
        if subset:
            names.add(subset)

    for path in split_dir.glob("test_*_annotations.tsv"):
        if path.name == "test_annotations.tsv":
            continue
        subset = path.name[len("test_") : -len("_annotations.tsv")]
        if subset:
            names.add(subset)

    _, subset_ids = _load_subset_memberships(split_dir / "test.csv")
    names.update(subset_ids)

    return sorted(names, key=_subset_sort_key)


def _compute_row(
    subset: str,
    subset_ids: list[str],
    labels_by_uid: dict[str, set[str]],
) -> SubsetEntropyRow:
    if subset_ids:
        wanted = set(subset_ids)
        labels_by_uid = {
            uid: terms
            for uid, terms in labels_by_uid.items()
            if uid in wanted
        }

    proteins = len(subset_ids) if subset_ids else len(labels_by_uid)
    label_counts: Counter[str] = Counter()
    if subset_ids:
        labels_per_protein = [len(labels_by_uid.get(uid, set())) for uid in subset_ids]
        annotated_proteins = sum(1 for uid in subset_ids if labels_by_uid.get(uid))
    else:
        labels_per_protein = [len(terms) for terms in labels_by_uid.values()]
        annotated_proteins = len(labels_by_uid)

    for terms in labels_by_uid.values():
        label_counts.update(terms)

    total_labels = sum(label_counts.values())
    entropy_bits = 0.0
    if total_labels > 0:
        for count in label_counts.values():
            p = count / total_labels
            entropy_bits -= p * math.log2(p)

    unique_terms = len(label_counts)
    normalized_entropy = 0.0
    if unique_terms > 1:
        normalized_entropy = entropy_bits / math.log2(unique_terms)

    mean_labels_per_protein = (
        (sum(labels_per_protein) / proteins) if proteins > 0 else 0.0
    )
    median_labels_per_protein = (
        float(statistics.median(labels_per_protein)) if labels_per_protein else 0.0
    )
    max_labels_per_protein = max(labels_per_protein, default=0)
    annotation_coverage = (
        (annotated_proteins / proteins) if proteins > 0 else 0.0
    )

    return SubsetEntropyRow(
        subset=subset,
        proteins=proteins,
        annotated_proteins=annotated_proteins,
        annotation_coverage=annotation_coverage,
        total_labels=total_labels,
        unique_terms=unique_terms,
        mean_labels_per_protein=mean_labels_per_protein,
        median_labels_per_protein=median_labels_per_protein,
        max_labels_per_protein=max_labels_per_protein,
        label_entropy_bits=entropy_bits,
        normalized_label_entropy=normalized_entropy,
        effective_num_terms=(2 ** entropy_bits) if entropy_bits > 0.0 else 0.0,
    )


def _format_float(value: float) -> str:
    return f"{value:.4f}"


def _render_table(rows: list[SubsetEntropyRow]) -> str:
    headers = [
        "subset",
        "proteins",
        "annotated_proteins",
        "annotation_coverage",
        "total_labels",
        "unique_terms",
        "mean_labels_per_protein",
        "median_labels_per_protein",
        "max_labels_per_protein",
        "label_entropy_bits",
        "normalized_label_entropy",
        "effective_num_terms",
    ]

    body: list[list[str]] = []
    for row in rows:
        body.append(
            [
                row.subset,
                str(row.proteins),
                str(row.annotated_proteins),
                _format_float(row.annotation_coverage),
                str(row.total_labels),
                str(row.unique_terms),
                _format_float(row.mean_labels_per_protein),
                _format_float(row.median_labels_per_protein),
                str(row.max_labels_per_protein),
                _format_float(row.label_entropy_bits),
                _format_float(row.normalized_label_entropy),
                _format_float(row.effective_num_terms),
            ]
        )

    widths = [
        max(len(header), *(len(row[i]) for row in body)) if body else len(header)
        for i, header in enumerate(headers)
    ]

    lines = [
        "  ".join(header.ljust(widths[i]) for i, header in enumerate(headers)),
        "  ".join("-" * width for width in widths),
    ]
    for row in body:
        lines.append("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)))
    return "\n".join(lines)


def _parse_subset_list(raw_value: str | None) -> list[str]:
    if raw_value is None:
        return []
    return [part.strip() for part in raw_value.split(",") if part.strip()]


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compute label entropy for each saved test subset in a split directory."
    )
    parser.add_argument(
        "--split-dir",
        required=True,
        help="Path to a saved split directory containing test annotations and test subset files.",
    )
    parser.add_argument(
        "--subsets",
        help="Optional comma-separated subset names to analyze. Default: auto-discover all saved test subsets.",
    )
    parser.add_argument(
        "--aspect",
        choices=ASPECT_CHOICES,
        default="all",
        help="Optional GO aspect filter. Default: all.",
    )
    parser.add_argument(
        "--output-format",
        choices=("table", "json"),
        default="table",
        help="Output format. Default: table.",
    )
    parser.add_argument(
        "--include-test",
        action="store_true",
        default=False,
        help="Also include the full test split as a baseline row.",
    )

    args = parser.parse_args(list(argv) if argv is not None else None)

    split_dir = Path(args.split_dir).expanduser().resolve()
    if not split_dir.exists():
        parser.error(f"split directory does not exist: {split_dir}")

    subset_names = _parse_subset_list(args.subsets)
    if not subset_names:
        subset_names = _discover_subset_names(split_dir)

    test_ids_from_csv, subset_ids_from_csv = _load_subset_memberships(split_dir / "test.csv")
    shared_test_annotations: dict[str, set[str]] | None = None

    rows: list[SubsetEntropyRow] = []

    if args.include_test:
        test_ids = test_ids_from_csv or _load_ids(split_dir / "test.txt")
        shared_test_annotations = _load_annotations(
            split_dir / "test_annotations.tsv",
            aspect=args.aspect,
        )
        rows.append(
            _compute_row(
                "test",
                test_ids,
                shared_test_annotations,
            )
        )

    for subset_name in subset_names:
        subset_ids_path = split_dir / f"test_{subset_name}.txt"
        subset_annotations_path = split_dir / f"test_{subset_name}_annotations.tsv"

        if subset_ids_path.exists() or subset_annotations_path.exists():
            subset_ids = _load_ids(subset_ids_path)
            labels_by_uid = _load_annotations(
                subset_annotations_path,
                aspect=args.aspect,
            )
        else:
            subset_ids = subset_ids_from_csv.get(subset_name, [])
            if shared_test_annotations is None:
                shared_test_annotations = _load_annotations(
                    split_dir / "test_annotations.tsv",
                    aspect=args.aspect,
                )
            labels_by_uid = shared_test_annotations

        rows.append(_compute_row(subset_name, subset_ids, labels_by_uid))

    payload = {
        "split_dir": str(split_dir),
        "aspect": args.aspect,
        "rows": [asdict(row) for row in rows],
    }

    if args.output_format == "json":
        json.dump(payload, sys.stdout, indent=2)
        sys.stdout.write("\n")
    else:
        print(_render_table(rows))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
