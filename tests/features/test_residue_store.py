import pickle

import numpy as np
import pytest
import torch

from profuse.features import residue_store
from profuse.features.residue_store import ResidueHDF5Store


pytestmark = pytest.mark.skipif(
    residue_store.h5py is None,
    reason="h5py is required for ResidueHDF5Store tests",
)


def _write_hdf5_store(path):
    h5py = residue_store.h5py
    with h5py.File(path, "w") as h5:
        h5.attrs["level"] = "residue"
        h5.attrs["embedding_dim"] = 2
        h5.create_dataset(
            "embeddings",
            data=np.asarray(
                [
                    [1.0, 2.0],
                    [3.0, 4.0],
                    [5.0, 6.0],
                ],
                dtype=np.float32,
            ),
        )
        h5.create_dataset(
            "ids",
            data=np.asarray(["P1", "P2"], dtype=h5py.string_dtype(encoding="utf-8")),
        )
        h5.create_dataset("offsets", data=np.asarray([0, 2], dtype=np.int64))
        h5.create_dataset("lengths", data=np.asarray([2, 1], dtype=np.int32))


def test_residue_hdf5_store_reuses_lazy_file_handle(tmp_path):
    h5_path = tmp_path / "embeddings.h5"
    _write_hdf5_store(h5_path)

    store = ResidueHDF5Store(h5_path)
    assert store._h5 is None

    batch = store.get_batch(["P1", "P2"])

    assert store._h5 is not None
    assert torch.equal(batch[0], torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    assert torch.equal(batch[1], torch.tensor([[5.0, 6.0]]))

    first_handle = store._h5
    store.get("P1")
    assert store._h5 is first_handle

    store.close()
    assert store._h5 is None


def test_residue_hdf5_store_drops_open_handle_when_pickled(tmp_path):
    h5_path = tmp_path / "embeddings.h5"
    _write_hdf5_store(h5_path)

    store = ResidueHDF5Store(h5_path)
    store.get("P1")
    assert store._h5 is not None

    restored = pickle.loads(pickle.dumps(store))

    assert restored._h5 is None
    assert torch.equal(restored.get("P2"), torch.tensor([[5.0, 6.0]]))
