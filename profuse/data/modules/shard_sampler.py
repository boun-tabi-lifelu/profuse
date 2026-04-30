import json
import logging
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterator, List, Sequence

from torch.utils.data import Sampler

logger = logging.getLogger(__name__)


class ShardAwareBatchSampler(Sampler[List[int]]):
    """
    Groups examples by residue embedding shard, then forms batches mostly
    within the same shard.

    This is designed for ResidueShardStore, where loading one shard into RAM
    is expensive but serving many proteins from that loaded shard is cheap.
    """

    def __init__(
        self,
        protein_ids: Sequence[str],
        index_path: str | Path,
        *,
        batch_size: int,
        drop_last: bool = False,
        shuffle_shards: bool = True,
        shuffle_within_shard: bool = True,
        seed: int = 42,
        max_batches_per_shard: int | None = None,
    ) -> None:
        self.protein_ids = [str(pid) for pid in protein_ids]
        self.index_path = Path(index_path)
        self.batch_size = int(batch_size)
        self.drop_last = bool(drop_last)
        self.shuffle_shards = bool(shuffle_shards)
        self.shuffle_within_shard = bool(shuffle_within_shard)
        self.seed = int(seed)
        self._epoch = 0
        self.max_batches_per_shard = max_batches_per_shard

        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if self.max_batches_per_shard is not None and self.max_batches_per_shard <= 0:
            raise ValueError(
                "max_batches_per_shard must be positive when set, "
                f"got {max_batches_per_shard}"
            )

        with self.index_path.open("r", encoding="utf-8") as handle:
            entries = json.load(handle)

        id_to_shard: Dict[str, str] = {}
        for entry in entries:
            pid = entry.get("id") or entry.get("protein_id")
            if pid is None:
                continue
            id_to_shard[str(pid)] = str(entry["shard"])

        self.shard_to_indices: Dict[str, List[int]] = defaultdict(list)
        self.missing_ids: List[str] = []

        for dataset_idx, pid in enumerate(self.protein_ids):
            shard = id_to_shard.get(pid)
            if shard is None:
                self.missing_ids.append(pid)
                continue
            self.shard_to_indices[shard].append(dataset_idx)

        if not self.shard_to_indices:
            raise ValueError(
                f"No dataset protein_ids were found in shard index: {self.index_path}"
            )

        if self.missing_ids:
            logger.warning(
                "ShardAwareBatchSampler: %d/%d protein ids were missing from %s; "
                "they will not be sampled.",
                len(self.missing_ids),
                len(self.protein_ids),
                self.index_path,
            )

        self.shards = list(self.shard_to_indices.keys())

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __iter__(self) -> Iterator[List[int]]:
        rng = random.Random(self.seed + self._epoch)
        self._epoch += 1

        shards = list(self.shards)
        if self.shuffle_shards:
            rng.shuffle(shards)

        for shard in shards:
            indices = list(self.shard_to_indices[shard])

            if self.shuffle_within_shard:
                rng.shuffle(indices)

            batches_yielded = 0
            for start in range(0, len(indices), self.batch_size):
                batch = indices[start : start + self.batch_size]

                if len(batch) < self.batch_size and self.drop_last:
                    continue

                yield batch
                batches_yielded += 1

                if (
                    self.max_batches_per_shard is not None
                    and batches_yielded >= self.max_batches_per_shard
                ):
                    break

    def __len__(self) -> int:
        total = 0
        for indices in self.shard_to_indices.values():
            if self.drop_last:
                shard_batches = len(indices) // self.batch_size
            else:
                shard_batches = math.ceil(len(indices) / self.batch_size)

            if self.max_batches_per_shard is not None:
                shard_batches = min(shard_batches, self.max_batches_per_shard)

            total += shard_batches

        return total
