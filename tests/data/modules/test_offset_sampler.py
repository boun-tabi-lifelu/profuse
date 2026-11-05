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

def test_offset_aware_batch_sampler_len_matches_iteration(tmp_path):
    # Batches are cut per chunk; __len__ must count them the same way, or the
    # epoch ends before Lightning's last expected batch and validation is skipped.
    n = 103
    index_path = tmp_path / "embeddings_index.json"
    index_path.write_text(
        json.dumps({"index": {f"P{i}": {"offset": i, "length": 1} for i in range(n)}}),
        encoding="utf-8",
    )
    ids = [f"P{i}" for i in range(n)]
    for drop_last in (True, False):
        for chunk_size, batch_size in ((40, 20), (40, 7), (10, 3), (200, 20)):
            sampler = OffsetAwareBatchSampler(
                ids, index_path, batch_size=batch_size, chunk_size=chunk_size,
                drop_last=drop_last, shuffle_chunks=True, seed=3,
            )
            for _ in range(2):  # chunk order changes per epoch, the count does not
                assert len(list(iter(sampler))) == len(sampler), (drop_last, chunk_size, batch_size)


def test_offset_aware_batch_sampler_seeds_do_not_share_epoch_orders(tmp_path):
    # With rng seeded by seed + epoch, seed 2 at epoch e reused seed 1's order at epoch e + 1.
    n = 200
    index_path = tmp_path / "embeddings_index.json"
    index_path.write_text(
        json.dumps({"index": {f"P{i}": {"offset": i, "length": 1} for i in range(n)}}),
        encoding="utf-8",
    )
    ids = [f"P{i}" for i in range(n)]

    def orders(seed, epochs=4):
        sampler = OffsetAwareBatchSampler(ids, index_path, batch_size=5, chunk_size=10, seed=seed)
        return [list(iter(sampler)) for _ in range(epochs)]

    seed1, seed2 = orders(1), orders(2)
    assert orders(1) == seed1  # deterministic per seed
    assert all(seed2[e] != seed1[e + 1] for e in range(3))
