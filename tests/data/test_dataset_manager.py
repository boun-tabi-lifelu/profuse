import json
from pathlib import Path

import pytest
import torch

from profuse.data.dataset_manager import ProteinDatasetManager
from profuse.data.dataset import ProteinDataset, ProteinRecord, GOAnnotation


@pytest.fixture
def sample_dataset() -> ProteinDataset:
    ds = ProteinDataset()
    # P1: one MFO, one BPO
    ds.add_record(
        ProteinRecord(
            uid="P1",
            sequence="AAAA",
            go_annotations=[
                GOAnnotation("GO:0001", aspect="MFO"),
                GOAnnotation("GO:1000", aspect="BPO"),
            ],
            metadata={"split": "train"},
        )
    )
    # P2: two MFO
    ds.add_record(
        ProteinRecord(
            uid="P2",
            sequence="BBBB",
            go_annotations=[
                GOAnnotation("GO:0001", aspect="MFO"),
                GOAnnotation("GO:0003", aspect="MFO"),
            ],
            metadata={"split": "test"},
        )
    )
    return ds


def _touch_file(dir_path: Path, name: str = "marker.txt") -> Path:
    dir_path.mkdir(parents=True, exist_ok=True)
    p = dir_path / name
    p.write_text("ok")
    return p


def test_ensure_ready_local_loads_and_transforms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_dataset: ProteinDataset):
    _touch_file(tmp_path)

    def fake_load_cafa5(root: str) -> ProteinDataset:
        return sample_dataset

    monkeypatch.setattr("profuse.data.dataset_manager.load_cafa5", fake_load_cafa5)

    mgr = ProteinDatasetManager(
        source=tmp_path,
        format="cafa5",
        aspect="MFO",
        download_if_missing=True,
        transform_labels=True,
        report_stats=True,
    )

    mgr.ensure_ready()

    assert mgr._loaded is True
    mapping_keys = set(mgr.go_terms_to_ids.keys())
    assert mapping_keys == {"GO:0001", "GO:0003"}
    assert mgr.num_classes == 2

    ids_train, labels_train = mgr.get_ids_and_labels("train")
    assert ids_train == ["P1"]
    assert isinstance(labels_train, torch.Tensor)
    assert labels_train.shape == (1, 2)
    assert torch.sum(labels_train).item() == 1

    ids_test, labels_test = mgr.get_ids_and_labels("test")
    assert ids_test == ["P2"]
    assert labels_test.shape == (1, 2)
    assert torch.sum(labels_test).item() == 2


def test_ensure_ready_triggers_download_when_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_dataset: ProteinDataset):
    tmp_path.mkdir(parents=True, exist_ok=True)

    extracted_dir = tmp_path 
    _touch_file(extracted_dir)

    class FakeDownloader:
        def __init__(self, root: Path) -> None:
            self.root = root
            self.called_with = None

        def download(self, dataset_name: str) -> Path:
            self.called_with = dataset_name
            return extracted_dir

    def fake_load_cafa5(root: str) -> ProteinDataset:
        assert Path(root) == extracted_dir
        return sample_dataset

    monkeypatch.setattr("profuse.data.dataset_manager.BenchmarkDownloader", FakeDownloader)
    monkeypatch.setattr("profuse.data.dataset_manager.load_cafa5", fake_load_cafa5)

    mgr = ProteinDatasetManager(
        source=tmp_path,
        format="cafa5",
        aspect="MFO",
        dataset_name="cafa5",
        download_if_missing=True,
        transform_labels=True,
    )

    mgr.ensure_ready()

    assert mgr._loaded is True
    assert mgr.root == extracted_dir
    assert mgr.num_classes == 2


def test_ensure_ready_missing_no_download_raises(tmp_path: Path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    mgr = ProteinDatasetManager(
        source=tmp_path,
        format="cafa5",
        aspect="MFO",
        download_if_missing=False,
        transform_labels=True,
    )
    with pytest.raises(FileNotFoundError):
        mgr.ensure_ready()


def test_num_classes_mismatch_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_dataset: ProteinDataset):
    _touch_file(tmp_path)

    monkeypatch.setattr("profuse.data.dataset_manager.load_cafa5", lambda root: sample_dataset)

    mgr = ProteinDatasetManager(
        source=tmp_path,
        format="cafa5",
        aspect="MFO",
        download_if_missing=True,
        transform_labels=True,
        num_classes=3,
    )

    with pytest.raises(ValueError, match="num_classes=.*!= aspect label space size"):
        mgr.ensure_ready()


def test_save_go_terms_to_ids(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_dataset: ProteinDataset):
    _touch_file(tmp_path)

    monkeypatch.setattr("profuse.data.dataset_manager.load_cafa5", lambda root: sample_dataset)

    mgr = ProteinDatasetManager(
        source=tmp_path,
        format="cafa5",
        aspect="MFO",
        download_if_missing=True,
        transform_labels=True,
    )
    mgr.ensure_ready()

    out_path = tmp_path / "go_map.json"
    mgr.save_go_terms_to_ids(str(out_path))

    assert out_path.exists()
    data = json.loads(out_path.read_text())
    assert set(data.keys()) == {"GO:0001", "GO:0003"}
    assert all(isinstance(v, int) for v in data.values())


def test_get_split_records_and_id_mapping(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_dataset: ProteinDataset):
    _touch_file(tmp_path)

    monkeypatch.setattr("profuse.data.dataset_manager.load_cafa5", lambda root: sample_dataset)

    mgr = ProteinDatasetManager(
        source=tmp_path,
        format="cafa5",
        aspect="MFO",
        download_if_missing=True,
        transform_labels=True,
    )
    mgr.ensure_ready()

    train_recs = mgr.get_split_records("train")
    test_recs = mgr.get_split_records("test")
    assert [r.uid for r in train_recs] == ["P1"]
    assert [r.uid for r in test_recs] == ["P2"]

    mapping = mgr.id_mapping()
    assert set(mapping.keys()) == {"GO:0001", "GO:0003"}
    assert set(mapping.values()) == {0, 1}


