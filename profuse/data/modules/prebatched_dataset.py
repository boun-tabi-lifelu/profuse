from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import torch
from torch.utils.data import Dataset


class PrebatchedProteinDataset(Dataset):
    """Dataset of serialized BatchProteinInput objects.

    Each item is already a complete training batch. Use with
    ``DataLoader(..., batch_size=None)`` so PyTorch returns the stored object
    directly instead of collating multiple batches together.
    """

    def __init__(self, cache_dir: str | Path, split: str) -> None:
        self.cache_dir = Path(cache_dir)
        manifest_path = self.cache_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Prebatched cache manifest not found: {manifest_path}")

        with manifest_path.open("r", encoding="utf-8") as handle:
            self.manifest: Dict[str, Any] = json.load(handle)

        split_info = self.manifest.get("splits", {}).get(split)
        if split_info is None:
            raise KeyError(f"Split {split!r} not found in prebatched cache {manifest_path}")

        self.split = split
        self.batch_paths: List[Path] = [
            self.cache_dir / rel_path for rel_path in split_info.get("batches", [])
        ]
        if not self.batch_paths:
            raise ValueError(f"Prebatched cache split {split!r} has no batches.")

    def __len__(self) -> int:
        return len(self.batch_paths)

    def __getitem__(self, idx: int):
        try:
            return torch.load(self.batch_paths[idx], map_location="cpu", weights_only=False)
        except TypeError:
            return torch.load(self.batch_paths[idx], map_location="cpu")
