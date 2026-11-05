import json
import logging
import random
from pathlib import Path
from typing import Iterator, Sequence

from torch.utils.data import Sampler

logger = logging.getLogger(__name__)


class OffsetAwareBatchSampler(Sampler[list[int]]):
    """Batch dataset indices by physical embedding-store locality.

    The sampler reads a residue memmap index JSON with entries like:

        protein_id -> {"offset": int, "length": int}

    It maps the dataset's protein ids to those offsets, sorts by offset, splits
    the sorted indices into coarse chunks, shuffles chunks each epoch, then emits
    normal mini-batches. This keeps training stochastic at chunk granularity while
    avoiding fully random reads across very large memmap files.
    """

    def __init__(
        self,
        protein_ids: Sequence[str],
        index_path: str | Path,
        *,
        batch_size: int,
        chunk_size: int = 4096,
        drop_last: bool = False,
        shuffle_chunks: bool = True,
        shuffle_within_chunks: bool = False,
        seed: int = 42,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")

        self.protein_ids = [str(pid) for pid in protein_ids]
        self.index_path = Path(index_path)
        self.batch_size = int(batch_size)
        self.chunk_size = int(chunk_size)
        self.drop_last = bool(drop_last)
        self.shuffle_chunks = bool(shuffle_chunks)
        self.shuffle_within_chunks = bool(shuffle_within_chunks)
        self.seed = int(seed)
        self._epoch = 0

        self._ordered_indices = self._build_ordered_indices()

    def _build_ordered_indices(self) -> list[int]:
        with self.index_path.open("r", encoding="utf-8") as handle:
            meta = json.load(handle)
        raw_index = meta.get("index", meta)

        known: list[tuple[int, int]] = []
        missing: list[int] = []
        for dataset_idx, protein_id in enumerate(self.protein_ids):
            entry = raw_index.get(protein_id)
            if entry is None:
                missing.append(dataset_idx)
                continue
            if isinstance(entry, dict):
                offset = int(entry["offset"])
            else:
                offset = int(entry[0])
            known.append((offset, dataset_idx))

        known.sort(key=lambda item: item[0])
        ordered = [dataset_idx for _, dataset_idx in known]
        ordered.extend(missing)

        if missing:
            logger.warning(
                "OffsetAwareBatchSampler: %d/%d protein ids were missing from %s; "
                "placing missing ids at the end.",
                len(missing),
                len(self.protein_ids),
                self.index_path,
            )

        logger.info(
            "OffsetAwareBatchSampler: ordered %d ids by offset from %s "
            "(chunk_size=%d, batch_size=%d).",
            len(ordered),
            self.index_path,
            self.chunk_size,
            self.batch_size,
        )
        return ordered

    def __iter__(self) -> Iterator[list[int]]:
        # One stream per (seed, epoch); seed + epoch would give seed s at epoch e+1
        # the same order as seed s+1 at epoch e.
        rng = random.Random(f"{self.seed}:{self._epoch}")
        self._epoch += 1

        chunks = [
            self._ordered_indices[i : i + self.chunk_size]
            for i in range(0, len(self._ordered_indices), self.chunk_size)
        ]
        if self.shuffle_chunks:
            rng.shuffle(chunks)
        if self.shuffle_within_chunks:
            for chunk in chunks:
                rng.shuffle(chunk)

        for chunk in chunks:
            for start in range(0, len(chunk), self.batch_size):
                batch = chunk[start : start + self.batch_size]
                if len(batch) < self.batch_size and self.drop_last:
                    continue
                yield batch

    def __len__(self) -> int:
        # Batches are cut per chunk, so count them per chunk. Chunk sizes do not
        # depend on the shuffle. A count that differs from __iter__ ends the
        # epoch before Lightning's last expected batch, which skips validation.
        full_chunks, rest = divmod(len(self._ordered_indices), self.chunk_size)
        sizes = [self.chunk_size] * full_chunks + ([rest] if rest else [])
        if self.drop_last:
            return sum(size // self.batch_size for size in sizes)
        return sum(-(-size // self.batch_size) for size in sizes)