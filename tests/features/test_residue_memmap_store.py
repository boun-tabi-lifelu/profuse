import logging
import os

import numpy as np
import torch

from profuse.features.residue_store import ResidueMemmapStore


def test_residue_memmap_get_batch_missing_ids_warns_and_returns_empty_zero(tmp_path, caplog):
    data_path = tmp_path / "residue_embeddings.dat"
    arr = np.memmap(data_path, mode="w+", dtype=np.float32, shape=(2, 3))
    arr[:] = np.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    arr.flush()
    del arr

    store = ResidueMemmapStore(
        data_path=data_path,
        index={"P1": (0, 2)},
        embedding_dim=3,
        total_residues=2,
        dtype=np.float32,
    )

    with caplog.at_level(logging.WARNING):
        batch = store.get_batch(["P1", "MISSING"])

    assert torch.equal(
        batch[0],
        torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float32),
    )
    assert batch[1].shape == (0, 3)
    assert torch.equal(batch[1], torch.zeros((0, 3), dtype=torch.float32))
    assert "returning empty zero residue embeddings" in caplog.text

def _store(tmp_path, lengths, dim=4, coalesce=0):
    data = np.arange(sum(lengths) * dim, dtype=np.float32).reshape(-1, dim)
    path = tmp_path / "residues.npy"
    data.tofile(path)
    offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    index = {f"P{i}": (int(o), int(n)) for i, (o, n) in enumerate(zip(offsets, lengths))}
    store = ResidueMemmapStore(
        data_path=path, index=index, embedding_dim=dim, total_residues=len(data),
        dtype=np.float32, coalesce_max_gap_residues=coalesce,
    )
    return store, data, index


def test_residue_memmap_get_batch_matches_rows_in_request_order(tmp_path):
    for coalesce in (0, 100):
        store, data, index = _store(tmp_path, [3, 5, 2, 7, 4], coalesce=coalesce)
        ids = ["P3", "P0", "P4", "P2"]
        batch = store.get_batch(ids)
        for pid, tensor in zip(ids, batch):
            o, n = index[pid]
            assert torch.equal(tensor, torch.from_numpy(data[o:o + n]))
        batch[0].add_(1.0)  # writable, and decoupled from the file
        assert torch.equal(store.get("P3"), torch.from_numpy(data[10:17]))


def test_residue_memmap_reopens_file_after_fork(tmp_path):
    store, data, _ = _store(tmp_path, [3, 5])
    store.get("P0")
    store._fd_pid = -1  # as if the store had been forked into a DataLoader worker
    assert torch.equal(store.get("P1"), torch.from_numpy(data[3:8]))
    assert store._fd_pid == os.getpid()
