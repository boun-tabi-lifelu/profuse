import torch

import profuse.features.precomputed_store as precomputed_store
from profuse.features.embedding_archive import EmbeddingArchive, EmbeddingArchiveSpec
from profuse.features.precomputed_store import InMemoryEmbeddingStore


class _FakeHFDataset:
    features = {"protein_id": object(), "embedding": object()}

    def __init__(self):
        self.rows = [
            {"protein_id": "P1", "embedding": [1.0, 2.0, 3.0]},
            {"protein_id": "P2", "embedding": [4.0, 5.0, 6.0]},
        ]

    def __iter__(self):
        return iter(self.rows)

    def __len__(self):
        return len(self.rows)


def test_embedding_archive_loads_dense_row_dataset_from_hf(monkeypatch):
    calls = {}

    def fake_load_dataset(repo_id, name=None, split=None, cache_dir=None):
        calls.update(
            {
                "repo_id": repo_id,
                "name": name,
                "split": split,
                "cache_dir": cache_dir,
            }
        )
        return _FakeHFDataset()

    monkeypatch.setattr(precomputed_store, "load_dataset", fake_load_dataset)

    archive = EmbeddingArchive(
        EmbeddingArchiveSpec(
            hf_repo_id="lifelu/profuse-cafa5-esm1b-all",
            hf_config_name="default",
            hf_split="train",
            hf_cache_dir="/tmp/hf-cache",
        )
    )

    ids, embeddings = archive.load_all()

    assert calls == {
        "repo_id": "lifelu/profuse-cafa5-esm1b-all",
        "name": "default",
        "split": "train",
        "cache_dir": "/tmp/hf-cache",
    }
    assert ids == ["P1", "P2"]
    assert torch.equal(embeddings[0], torch.tensor([1.0, 2.0, 3.0]))
    assert torch.equal(embeddings[1], torch.tensor([4.0, 5.0, 6.0]))


def test_in_memory_store_batches_hf_embeddings(monkeypatch):
    monkeypatch.setattr(
        precomputed_store,
        "load_dataset",
        lambda *args, **kwargs: _FakeHFDataset(),
    )

    store = InMemoryEmbeddingStore.from_dataset(
        hf_repo_id="lifelu/profuse-cafa5-esm1b-all",
        hf_config_name="default",
        hf_split="train",
    )

    batch = store.get_batch(["P2", "P1"])

    assert batch.shape == (2, 3)
    assert torch.equal(batch[0], torch.tensor([4.0, 5.0, 6.0]))
    assert torch.equal(batch[1], torch.tensor([1.0, 2.0, 3.0]))
