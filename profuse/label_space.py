from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Optional


def normalize_label2id(mapping: Mapping[Any, Any]) -> dict[str, int]:
    normalized: dict[str, int] = {}
    seen_indices: dict[int, str] = {}

    for raw_term, raw_idx in mapping.items():
        term = str(raw_term)
        idx = int(raw_idx)

        previous_term = seen_indices.get(idx)
        if previous_term is not None and previous_term != term:
            raise ValueError(
                f"Label map is not one-to-one: index {idx} is assigned to both "
                f"{previous_term!r} and {term!r}."
            )

        normalized[term] = idx
        seen_indices[idx] = term

    return normalized


def normalize_id2label(mapping: Mapping[Any, Any]) -> dict[int, str]:
    normalized: dict[int, str] = {}
    seen_terms: dict[str, int] = {}

    for raw_idx, raw_term in mapping.items():
        idx = int(raw_idx)
        term = str(raw_term)

        previous_idx = seen_terms.get(term)
        if previous_idx is not None and previous_idx != idx:
            raise ValueError(
                f"Label map is not one-to-one: GO term {term!r} is assigned to both "
                f"{previous_idx} and {idx}."
            )

        normalized[idx] = term
        seen_terms[term] = idx

    return normalized


def label2id_to_id2label(mapping: Mapping[Any, Any]) -> dict[int, str]:
    normalized = normalize_label2id(mapping)
    return {idx: term for term, idx in normalized.items()}


def id2label_to_label2id(mapping: Mapping[Any, Any]) -> dict[str, int]:
    normalized = normalize_id2label(mapping)
    return {term: idx for idx, term in normalized.items()}


def prediction_label_map_path(prediction_path: str | Path) -> Path:
    prediction_path = Path(prediction_path)
    return prediction_path.with_name(f"{prediction_path.stem}.go_terms_to_ids.json")


def write_prediction_label_map(
    prediction_path: str | Path,
    label2id: Mapping[Any, Any],
) -> Path:
    path = prediction_label_map_path(prediction_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(normalize_label2id(label2id), f)
    return path


def load_prediction_label_map(prediction_path: str | Path) -> Optional[dict[str, int]]:
    prediction_path = Path(prediction_path)
    per_file_path = prediction_label_map_path(prediction_path)
    if per_file_path.exists() and per_file_path.is_file():
        with per_file_path.open("r", encoding="utf-8") as f:
            return normalize_label2id(json.load(f))

    legacy_path = prediction_path.parent / "go_terms_to_ids.json"
    sibling_predictions = sorted(prediction_path.parent.glob("*.csv")) + sorted(
        prediction_path.parent.glob("*.tsv")
    )
    if len(sibling_predictions) == 1 and legacy_path.exists() and legacy_path.is_file():
        with legacy_path.open("r", encoding="utf-8") as f:
            return normalize_label2id(json.load(f))
    return None


def load_dataset_metadata(source: str | Path | None) -> Optional[dict[str, Any]]:
    if source is None:
        return None

    source_path = Path(source)
    dataset_root = source_path if source_path.is_dir() else source_path.parent
    metadata_path = dataset_root / "metadata.json"
    if not metadata_path.exists() or not metadata_path.is_file():
        return None

    with metadata_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def format_label_space_mismatch(
    *,
    expected_label2id: Mapping[Any, Any],
    actual_label2id: Mapping[Any, Any],
    expected_name: str,
    actual_name: str,
    sample_size: int = 5,
) -> str:
    expected = normalize_label2id(expected_label2id)
    actual = normalize_label2id(actual_label2id)

    expected_terms = set(expected)
    actual_terms = set(actual)
    only_expected = sorted(expected_terms - actual_terms)
    only_actual = sorted(actual_terms - expected_terms)
    reordered = sorted(
        term for term in expected_terms & actual_terms if expected[term] != actual[term]
    )

    details = [
        f"{expected_name} has {len(expected)} GO terms; {actual_name} has {len(actual)} GO terms.",
        f"Missing from {actual_name}: {len(only_expected)}.",
        f"Unexpected in {actual_name}: {len(only_actual)}.",
        f"Shared GO terms with different indices: {len(reordered)}.",
    ]

    if only_expected:
        details.append(
            f"Sample missing GO terms: {', '.join(only_expected[:sample_size])}."
        )
    if only_actual:
        details.append(
            f"Sample unexpected GO terms: {', '.join(only_actual[:sample_size])}."
        )
    if reordered:
        details.append(
            "Sample reindexed GO terms: "
            + ", ".join(
                f"{term}({expected[term]}!={actual[term]})"
                for term in reordered[:sample_size]
            )
            + "."
        )

    return " ".join(details)


def ensure_label_space_match(
    *,
    expected_label2id: Mapping[Any, Any],
    actual_label2id: Mapping[Any, Any],
    expected_name: str,
    actual_name: str,
) -> None:
    expected = normalize_label2id(expected_label2id)
    actual = normalize_label2id(actual_label2id)
    if expected == actual:
        return

    raise ValueError(
        format_label_space_mismatch(
            expected_label2id=expected,
            actual_label2id=actual,
            expected_name=expected_name,
            actual_name=actual_name,
        )
    )
