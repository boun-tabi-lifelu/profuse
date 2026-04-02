import json

import pytest

from profuse.data.dataset import ProteinRecord
from profuse.data.dataset_manager import ProteinDatasetManager


class _DummyDataset:
    def __init__(self):
        self.records = {}
        self.metadata = {}
        self.pruned_threshold = None

    def prune_go_terms_by_support(self, min_support, inplace=True):
        self.pruned_threshold = min_support
        return self, {"removed_terms": 0, "kept_terms": 1}

    def filter_by_aspect(self, aspect, inplace=True):
        return self

    def get_go_terms(self, aspect=None):
        return ["GO:0000001"]

    def transform_labels(self, mapping, multi_hot=True):
        self.mapping = dict(mapping)

    def _log_statistics(self):
        return None


def test_dataset_manager_infers_support_threshold_from_metadata(monkeypatch, tmp_path):
    dataset_dir = tmp_path / "benchmark"
    dataset_dir.mkdir()
    (dataset_dir / "metadata.json").write_text(json.dumps({"support_threshold": 50}))

    dataset = _DummyDataset()
    monkeypatch.setattr(
        ProteinDatasetManager,
        "_load_by_format",
        lambda self, format_name: dataset,
    )

    mgr = ProteinDatasetManager(
        source=dataset_dir,
        format="json",
        aspect="BPO",
        download_if_missing=False,
    )
    mgr.ensure_ready()

    assert mgr.support_threshold == 50
    assert dataset.pruned_threshold == 50
    assert mgr.go_terms_to_ids == {"GO:0000001": 0}


def test_dataset_manager_rejects_support_threshold_mismatch_against_metadata(monkeypatch, tmp_path):
    dataset_dir = tmp_path / "benchmark"
    dataset_dir.mkdir()
    (dataset_dir / "metadata.json").write_text(json.dumps({"support_threshold": 50}))

    monkeypatch.setattr(
        ProteinDatasetManager,
        "_load_by_format",
        lambda self, format_name: _DummyDataset(),
    )

    mgr = ProteinDatasetManager(
        source=dataset_dir,
        format="json",
        aspect="BPO",
        download_if_missing=False,
        support_threshold=10,
    )

    with pytest.raises(ValueError, match="Configured support_threshold does not match local dataset metadata"):
        mgr.ensure_ready()


def test_get_split_records_recovers_from_dataset_metadata(monkeypatch, tmp_path):
    dataset_dir = tmp_path / "benchmark"
    dataset_dir.mkdir()
    (dataset_dir / "placeholder.txt").write_text("ready\n")

    dataset = _DummyDataset()
    dataset.records = {
        "P1": ProteinRecord(uid="P1", metadata={}),
        "P2": ProteinRecord(uid="P2", metadata={}),
    }
    dataset.metadata = {"splits": {"val": ["P1"], "train": ["P2"]}}

    monkeypatch.setattr(
        ProteinDatasetManager,
        "_load_by_format",
        lambda self, format_name: dataset,
    )

    mgr = ProteinDatasetManager(
        source=dataset_dir,
        format="json",
        download_if_missing=False,
        transform_labels=False,
    )
    mgr.ensure_ready()

    val_records = mgr.get_split_records("val")
    assert [record.uid for record in val_records] == ["P1"]
    assert dataset.records["P1"].metadata["split"] == "val"


def test_get_split_records_recovers_from_split_file(monkeypatch, tmp_path):
    dataset_dir = tmp_path / "benchmark"
    dataset_dir.mkdir()
    (dataset_dir / "placeholder.txt").write_text("ready\n")
    (dataset_dir / "val.txt").write_text("uid\nP1\n")

    dataset = _DummyDataset()
    dataset.records = {
        "P1": ProteinRecord(uid="P1", metadata={}),
        "P2": ProteinRecord(uid="P2", metadata={}),
    }

    monkeypatch.setattr(
        ProteinDatasetManager,
        "_load_by_format",
        lambda self, format_name: dataset,
    )

    mgr = ProteinDatasetManager(
        source=dataset_dir,
        format="json",
        download_if_missing=False,
        transform_labels=False,
    )
    mgr.ensure_ready()

    val_records = mgr.get_split_records("val")
    assert [record.uid for record in val_records] == ["P1"]
    assert dataset.records["P1"].metadata["split"] == "val"
