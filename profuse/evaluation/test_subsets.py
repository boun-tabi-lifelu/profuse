from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Union

import pandas as pd


def _parse_subset_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if pd.isna(value):
        return False
    if isinstance(value, (int, float)):
        return bool(value)

    raw = str(value).strip().lower()
    if raw in {"1", "true", "t", "yes", "y"}:
        return True
    if raw in {"0", "false", "f", "no", "n", ""}:
        return False
    raise ValueError(f"Unsupported boolean value in test subset manifest: {value!r}")


def sanitize_view_name(name: str) -> str:
    safe = []
    last_was_sep = False
    for ch in name:
        if ch.isalnum() or ch in {"-", "_", "."}:
            safe.append(ch)
            last_was_sep = False
        else:
            if not last_was_sep:
                safe.append("_")
                last_was_sep = True
    return "".join(safe).strip("_") or "view"


@dataclass(frozen=True)
class TestSubsetManifest:
    path: Path
    subset_members: Dict[str, Set[str]]
    ordered_subset_names: List[str]

    @classmethod
    def from_csv(cls, path: Union[str, Path]) -> "TestSubsetManifest":
        manifest_path = Path(path)
        if not manifest_path.exists():
            raise FileNotFoundError(f"Test subset manifest not found: {manifest_path}")

        df = pd.read_csv(manifest_path, dtype=object)
        if "uid" not in df.columns:
            raise ValueError(
                f"Test subset manifest must contain a 'uid' column: {manifest_path}"
            )

        subset_columns = [str(col) for col in df.columns if str(col) != "uid"]
        if not subset_columns:
            raise ValueError(
                f"Test subset manifest must contain at least one subset column: {manifest_path}"
            )

        uids = [str(uid) for uid in df["uid"].tolist()]
        if len(set(uids)) != len(uids):
            raise ValueError(f"Duplicate uid values found in test subset manifest: {manifest_path}")

        subset_members: Dict[str, Set[str]] = {}
        for column in subset_columns:
            members: Set[str] = set()
            for uid, raw_value in zip(uids, df[column].tolist()):
                if _parse_subset_bool(raw_value):
                    members.add(uid)
            subset_members[column] = members

        return cls(
            path=manifest_path,
            subset_members=subset_members,
            ordered_subset_names=subset_columns,
        )

    @property
    def subset_names(self) -> List[str]:
        return list(self.ordered_subset_names)

    def selected_subset_names(self, requested: Optional[Sequence[str]] = None) -> List[str]:
        if not requested:
            return list(self.ordered_subset_names)

        selected: List[str] = []
        seen: Set[str] = set()
        unknown: List[str] = []
        for raw_name in requested:
            name = str(raw_name).strip()
            if not name or name in seen:
                continue
            if name not in self.subset_members:
                unknown.append(name)
                continue
            selected.append(name)
            seen.add(name)

        if unknown:
            raise ValueError(
                "Unknown test subset columns requested: "
                f"{', '.join(unknown)}. Available columns: {', '.join(self.ordered_subset_names)}"
            )

        return selected

    def selected_subset_members(
        self,
        requested: Optional[Sequence[str]] = None,
    ) -> Dict[str, Set[str]]:
        return {
            name: set(self.subset_members[name])
            for name in self.selected_subset_names(requested)
        }
