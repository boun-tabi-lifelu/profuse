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
    # P3: validation split
    ds.add_record(
        ProteinRecord(
            uid="P3",
            sequence="CCCC",
            go_annotations=[
                GOAnnotation("GO:0003", aspect="MFO"),
            ],
            metadata={"split": "val"},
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

    assert mgr._loaded_raw is True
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
    # Mock the data root function
    monkeypatch.setattr("profuse.data.utils.get_data_root", lambda: tmp_path)
    
    # The benchmark directory structure is what matters
    benchmark_dir = tmp_path / "benchmarks" / "cafa5"
    
    class FakeDownloader:
        def __init__(self, root: Path) -> None:
            self.root = root
            self.called_with = None

        def download(self, dataset_name: str) -> Path:
            self.called_with = dataset_name
            # Create the expected CAFA5 directory structure in the benchmark dir
            # The downloader would typically extract files to benchmark_dir
            train_dir = self.root / "Train"
            train_dir.mkdir(parents=True, exist_ok=True)
            # Create dummy fasta file that load_cafa5 expects
            fasta_file = train_dir / "train_sequences.fasta"
            fasta_file.write_text(">P1\nAAAA\n>P2\nBBBB\n")
            return self.root  # Return the benchmark dir

    def fake_load_cafa5(root: str) -> ProteinDataset:
        # Just return the sample dataset, bypassing the real loading
        return sample_dataset

    monkeypatch.setattr("profuse.data.dataset_manager.BenchmarkDownloader", FakeDownloader)
    
    # Mock the benchmark registry's loader function
    from profuse.data.benchmarks.registry import benchmark_registry
    spec = benchmark_registry.get("cafa5")
    # Create a new spec with our fake loader
    from profuse.data.benchmarks.registry import BenchmarkSpec
    fake_spec = BenchmarkSpec(
        name=spec.name,
        url=spec.url,
        extracted_dir=spec.extracted_dir,
        expected_size=spec.expected_size,
        description=spec.description,
        format=spec.format,
        loader_fn=fake_load_cafa5
    )
    # Replace the registered spec
    benchmark_registry._reg["cafa5"] = fake_spec

    mgr = ProteinDatasetManager(
        source=None,  # This triggers the benchmarks dir creation
        format="cafa5",
        aspect="MFO",
        dataset_name="cafa5",
        download_if_missing=True,
        transform_labels=True,
    )

    mgr.ensure_ready()

    assert mgr._loaded_raw is True
    assert mgr.root == benchmark_dir  # The root should be the benchmark dir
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

    with pytest.raises(ValueError, match=r"num_classes=.*!=.*discovered label space size"):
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


def test_different_go_aspects(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_dataset: ProteinDataset):
    """Test filtering by different GO aspects (BPO, CCO)."""
    _touch_file(tmp_path)
    monkeypatch.setattr("profuse.data.dataset_manager.load_cafa5", lambda root: sample_dataset)

    # Test BPO aspect
    mgr_bpo = ProteinDatasetManager(
        source=tmp_path,
        format="cafa5",
        aspect="BPO",
        download_if_missing=True,
        transform_labels=True,
    )
    mgr_bpo.ensure_ready()
    assert mgr_bpo.num_classes == 1  # Only GO:1000 is BPO
    assert "GO:1000" in mgr_bpo.go_terms_to_ids
    assert "GO:0001" not in mgr_bpo.go_terms_to_ids  # MFO term should be filtered out


def test_different_dataset_formats(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_dataset: ProteinDataset):
    """Test loading different dataset formats (CAFA6, PDBCH, JSON)."""
    _touch_file(tmp_path)

    # Test CAFA6
    monkeypatch.setattr("profuse.data.dataset_manager.load_cafa6", lambda root: sample_dataset)
    mgr_cafa6 = ProteinDatasetManager(
        source=tmp_path,
        format="cafa6",
        aspect="MFO",
        download_if_missing=True,
        transform_labels=True,
    )
    mgr_cafa6.ensure_ready()
    assert mgr_cafa6.num_classes == 2

    # Test PDBCH
    monkeypatch.setattr("profuse.data.dataset_manager.load_pdbch", lambda root: sample_dataset)
    mgr_pdbch = ProteinDatasetManager(
        source=tmp_path,
        format="pdbch",
        aspect="MFO",
        download_if_missing=True,
        transform_labels=True,
    )
    mgr_pdbch.ensure_ready()
    assert mgr_pdbch.num_classes == 2

    # Test JSON format
    def fake_load_json(self, path_str, format=None):
        # Load the sample dataset into this instance
        for uid, record in sample_dataset.records.items():
            self.records[uid] = record
    monkeypatch.setattr("profuse.data.dataset.ProteinDataset.load", fake_load_json)
    mgr_json = ProteinDatasetManager(
        source=tmp_path,
        format="json",
        aspect="MFO",
        download_if_missing=True,
        transform_labels=True,
    )
    mgr_json.ensure_ready()
    assert mgr_json.num_classes == 2


def test_transform_labels_false(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_dataset: ProteinDataset):
    """Test behavior when transform_labels=False."""
    _touch_file(tmp_path)
    monkeypatch.setattr("profuse.data.dataset_manager.load_cafa5", lambda root: sample_dataset)

    mgr = ProteinDatasetManager(
        source=tmp_path,
        format="cafa5",
        aspect="MFO",
        download_if_missing=True,
        transform_labels=False,  # Don't transform labels
    )
    mgr.ensure_ready()
    
    # With transform_labels=False we should NOT build a label mapping / num_classes
    assert mgr.num_classes is None
    assert mgr.go_terms_to_ids == {}
    
    # But records should not have transformed labels
    records = mgr.get_split_records("train")
    assert len(records) == 1
    # Labels should not be transformed (no .labels attribute or it's None/empty)
    assert not hasattr(records[0], "labels") or records[0].labels is None


def test_ensure_ready_idempotent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_dataset: ProteinDataset):
    """Test that calling ensure_ready multiple times is safe."""
    _touch_file(tmp_path)
    
    call_count = 0
    def counting_load_cafa5(root: str) -> ProteinDataset:
        nonlocal call_count
        call_count += 1
        return sample_dataset
    
    monkeypatch.setattr("profuse.data.dataset_manager.load_cafa5", counting_load_cafa5)

    mgr = ProteinDatasetManager(
        source=tmp_path,
        format="cafa5",
        aspect="MFO",
        download_if_missing=True,
        transform_labels=True,
    )
    
    # Call ensure_ready multiple times
    mgr.ensure_ready()
    mgr.ensure_ready()
    mgr.ensure_ready()
    
    # Should only load once
    assert call_count == 1
    assert mgr._loaded_raw is True


def test_exists_locally_edge_cases(tmp_path: Path):
    """Test _exists_locally with various directory states."""
    mgr = ProteinDatasetManager(source=tmp_path, format="cafa5")
    
    # Non-existent directory
    non_existent = tmp_path / "does_not_exist"
    mgr.root = non_existent
    assert not mgr._exists_locally()
    
    # Empty directory
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    mgr.root = empty_dir
    assert not mgr._exists_locally()
    
    # Directory with files
    non_empty_dir = tmp_path / "non_empty"
    _touch_file(non_empty_dir)
    mgr.root = non_empty_dir
    assert mgr._exists_locally()
    
    # None root
    mgr.root = None
    assert not mgr._exists_locally()


def test_unsupported_format_raises(tmp_path: Path):
    """Test that unsupported formats raise ValueError."""
    _touch_file(tmp_path)
    
    mgr = ProteinDatasetManager(
        source=tmp_path,
        format="unsupported_format",  # This should cause an error
        aspect="MFO",
        download_if_missing=True,
        transform_labels=True,
    )
    
    with pytest.raises(ValueError, match="Unsupported format"):
        mgr.ensure_ready()


def test_no_aspect_filtering(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_dataset: ProteinDataset):
    """Test behavior when no aspect filtering is applied."""
    _touch_file(tmp_path)
    monkeypatch.setattr("profuse.data.dataset_manager.load_cafa5", lambda root: sample_dataset)

    mgr = ProteinDatasetManager(
        source=tmp_path,
        format="cafa5",
        aspect=None,  # No aspect filtering
        download_if_missing=True,
        transform_labels=True,
    )
    mgr.ensure_ready()
    
    # Should include terms from all aspects
    all_terms = {"GO:0001", "GO:0003", "GO:1000"}  # MFO + BPO terms
    assert set(mgr.go_terms_to_ids.keys()) == all_terms
    assert mgr.num_classes == 3


def test_validation_split_handling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_dataset: ProteinDataset):
    """Test handling of validation split records."""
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

    # Test all three splits
    train_recs = mgr.get_split_records("train")
    val_recs = mgr.get_split_records("val") 
    test_recs = mgr.get_split_records("test")
    
    assert len(train_recs) == 1
    assert len(val_recs) == 1
    assert len(test_recs) == 1
    
    assert [r.uid for r in train_recs] == ["P1"]
    assert [r.uid for r in val_recs] == ["P3"] 
    assert [r.uid for r in test_recs] == ["P2"]

    # Test get_ids_and_labels for all splits
    train_ids, train_labels = mgr.get_ids_and_labels("train")
    val_ids, val_labels = mgr.get_ids_and_labels("val")
    test_ids, test_labels = mgr.get_ids_and_labels("test")
    
    assert train_ids == ["P1"]
    assert val_ids == ["P3"]
    assert test_ids == ["P2"]
    
    assert train_labels.shape == (1, 2)  # One protein, two classes
    assert val_labels.shape == (1, 2)
    assert test_labels.shape == (1, 2)


