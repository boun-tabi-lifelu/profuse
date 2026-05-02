import json
from dataclasses import dataclass

from profuse.data.modules.offset_sampler import OffsetAwareBatchSampler


@dataclass
class _Record:
    uid: str


def test_offset_aware_batch_sampler_orders_by_index_offset(tmp_path):
    index_path = tmp_path / "embeddings_index.json"
    index_path.write_text(
        json.dumps(
            {
                "index": {
                    "P3": {"offset": 30, "length": 1},
                    "P1": {"offset": 10, "length": 1},
                    "P2": {"offset": 20, "length": 1},
                }
            }
        ),
        encoding="utf-8",
    )

    sampler = OffsetAwareBatchSampler(
        ["P3", "P1", "P2"],
        index_path,
        batch_size=2,
        chunk_size=10,
        shuffle_chunks=False,
    )

    assert list(iter(sampler)) == [[1, 2], [0]]


def test_offset_aware_batch_sampler_shuffles_chunks_not_offsets(tmp_path):
    index_path = tmp_path / "embeddings_index.json"
    index_path.write_text(
        json.dumps(
            {
                "index": {
                    f"P{i}": {"offset": i, "length": 1}
                    for i in range(8)
                }
            }
        ),
        encoding="utf-8",
    )

    sampler = OffsetAwareBatchSampler(
        [f"P{i}" for i in range(8)],
        index_path,
        batch_size=2,
        chunk_size=4,
        shuffle_chunks=True,
        shuffle_within_chunks=False,
        seed=1,
    )

    batches = list(iter(sampler))
    assert sorted(idx for batch in batches for idx in batch) == list(range(8))
    assert all(batch in ([0, 1], [2, 3], [4, 5], [6, 7]) for batch in batches)
