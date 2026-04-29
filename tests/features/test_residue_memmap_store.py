import logging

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
