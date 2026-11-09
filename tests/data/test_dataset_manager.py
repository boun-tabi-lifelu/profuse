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

    def fake_load_cafa5(root: str, test_targets: str = "annotated") -> ProteinDataset:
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


def test_compute_support_threshold_statistics_reports_s10_s50(tmp_path: Path):
    ds = ProteinDataset()
    for idx in range(50):
        annotations = [GOAnnotation("GO:0050", aspect="MFO")]
        if idx < 10:
            annotations.append(GOAnnotation("GO:0010", aspect="MFO"))
        if idx == 0:
            annotations.append(GOAnnotation("GO:0001", aspect="MFO"))
        ds.add_record(
            ProteinRecord(
                uid=f"P{idx:02d}",
                sequence="AAAA",
                go_annotations=annotations,
                metadata={"split": "train" if idx < 40 else "test"},
            )
        )

    mgr = ProteinDatasetManager(source=tmp_path, transform_labels=False)
    mgr.dataset = ds
    mgr._loaded = True

    stats = mgr.compute_support_threshold_statistics()

    assert stats["s10"]["total_annotations"] == 60
    assert stats["s10"]["unique_terms_by_aspect"]["MFO"] == 2
    assert stats["s50"]["total_annotations"] == 50
    assert stats["s50"]["unique_terms_by_aspect"]["MFO"] == 1
    assert stats["s50"]["splits"]["train"]["annotation_count"] == 40
    assert stats["s50"]["splits"]["test"]["annotation_count"] == 10


def test_compute_similarity_subset_statistics_from_metadata_and_manifests(tmp_path: Path):
    ds = ProteinDataset()
    records = [
        ("P1", 0.20, 0.60, "NK_remote", False),
        ("P2", 0.45, 0.10, "NK_intermediate", True),
        ("P3", 0.85, 0.90, "NK_easy", False),
    ]
    for uid, seq_score, struct_score, category, struct_missing in records:
        ds.add_record(
            ProteinRecord(
                uid=uid,
                sequence="AAAA",
                metadata={
                    "split": "test",
                    "splits": {
                        "temporal_similarity_stratified": {
                            "seq_max_to_reference": seq_score,
                            "struct_max_to_reference": struct_score,
                            "category": category,
                            "has_usable_structure": not struct_missing,
                            "struct_score_missing": struct_missing,
                        }
                    },
                },
            )
        )

    (tmp_path / "test.csv").write_text(
        "uid,has_usable_structure,struct_score_missing,NK_easy,NK_remote\n"
        "P1,True,False,False,True\n"
        "P2,False,True,False,False\n"
        "P3,True,False,True,False\n"
    )
    (tmp_path / "test_NK_remote.txt").write_text("P1\n")

    mgr = ProteinDatasetManager(source=tmp_path, transform_labels=False)
    mgr.dataset = ds
    mgr._loaded = True

    stats = mgr.compute_similarity_subset_statistics(thresholds=(0.3, 0.7, 0.95))
    metadata = stats["metadata"]["temporal_similarity_stratified"]

    assert metadata["protein_count"] == 3
    assert metadata["sequence_bin_counts"] == {
        "lt_30": 1,
        "30_70": 1,
        "70_95": 1,
        "ge_95": 0,
    }
    assert metadata["structure_bin_counts"] == {
        "lt_30": 1,
        "30_70": 1,
        "70_95": 1,
        "ge_95": 0,
    }
    assert metadata["combined_bucket_counts"] == {
        "NK_remote": 1,
        "NK_intermediate": 1,
        "NK_easy": 1,
    }
    assert metadata["structure_score_missing_count"] == 1
    assert stats["manifests"]["test.csv"]["column_counts"]["NK_easy"] == 1
    assert stats["manifests"]["test.csv"]["column_counts"]["NK_remote"] == 1
    assert stats["subset_files"]["test_NK_remote"]["protein_count"] == 1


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

    def fake_load_cafa5(root: str, test_targets: str = "annotated") -> ProteinDataset:
        # Just return the sample dataset, bypassing the real loading
        return sample_dataset

    monkeypatch.setattr("profuse.data.dataset_manager.BenchmarkDownloader", FakeDownloader)
    monkeypatch.setattr("profuse.data.dataset_manager.load_cafa5", fake_load_cafa5)
    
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

    assert mgr._loaded is True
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

    monkeypatch.setattr(
        "profuse.data.dataset_manager.load_cafa5",
        lambda root, test_targets="annotated": sample_dataset,
    )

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

    monkeypatch.setattr(
        "profuse.data.dataset_manager.load_cafa5",
        lambda root, test_targets="annotated": sample_dataset,
    )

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

    monkeypatch.setattr(
        "profuse.data.dataset_manager.load_cafa5",
        lambda root, test_targets="annotated": sample_dataset,
    )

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
    monkeypatch.setattr(
        "profuse.data.dataset_manager.load_cafa5",
        lambda root, test_targets="annotated": sample_dataset,
    )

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
    """Test loading different dataset formats (CAFA3/4/6, PDBCH, JSON)."""
    _touch_file(tmp_path)

    # Test CAFA3
    monkeypatch.setattr("profuse.data.dataset_manager.load_cafa3", lambda root, test_targets="annotated": sample_dataset)
    mgr_cafa3 = ProteinDatasetManager(
        source=tmp_path,
        format="cafa3",
        aspect="MFO",
        download_if_missing=True,
        transform_labels=True,
    )
    mgr_cafa3.ensure_ready()
    assert mgr_cafa3.num_classes == 2

    # Test CAFA4 (best-effort fallback through load_cafa_auto)
    monkeypatch.setattr(
        "profuse.data.dataset_manager.load_cafa_auto",
        lambda root, test_targets="annotated": sample_dataset,
    )
    mgr_cafa4 = ProteinDatasetManager(
        source=tmp_path,
        format="cafa4",
        aspect="MFO",
        download_if_missing=True,
        transform_labels=True,
    )
    mgr_cafa4.ensure_ready()
    assert mgr_cafa4.num_classes == 2

    # Test CAFA6
    monkeypatch.setattr(
        "profuse.data.dataset_manager.load_cafa6",
        lambda root, test_targets="annotated": sample_dataset,
    )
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


@pytest.mark.parametrize(
    ("dataset_format", "loader_attr"),
    [
        ("cafa3", "load_cafa3"),
        ("cafa5", "load_cafa5"),
        ("cafa6", "load_cafa6"),
    ],
)
def test_cafa_test_targets_forwarded_to_loader(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sample_dataset: ProteinDataset,
    dataset_format: str,
    loader_attr: str,
):
    """CAFA-family manager loads should forward annotated/superset test-target selection."""
    _touch_file(tmp_path)
    captured: dict[str, str] = {}

    def fake_loader(root, test_targets="annotated"):
        captured["test_targets"] = test_targets
        return sample_dataset

    monkeypatch.setattr(f"profuse.data.dataset_manager.{loader_attr}", fake_loader)

    mgr = ProteinDatasetManager(
        source=tmp_path,
        format=dataset_format,
        transform_labels=False,
        test_targets="superset",
    )
    mgr.ensure_ready()

    assert captured["test_targets"] == "superset"


@pytest.mark.parametrize(
    ("dataset_format", "artifact_name", "is_dir"),
    [
        ("json", "dataset.json", False),
        ("hdf5", "dataset.h5", False),
        ("lmdb", "dataset.lmdb", True),
    ],
)
def test_local_serialized_formats(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sample_dataset: ProteinDataset,
    dataset_format: str,
    artifact_name: str,
    is_dir: bool,
):
    """Test local loading from dataset.{json,h5,lmdb} artifacts."""
    artifact = tmp_path / artifact_name
    if is_dir:
        artifact.mkdir(parents=True, exist_ok=True)
        (artifact / "data.mdb").write_bytes(b"")
    else:
        artifact.write_text("{}")

    load_calls = []

    def fake_load(self, input_path, format=None):
        load_calls.append((Path(input_path), format))
        self.records = dict(sample_dataset.records)

    monkeypatch.setattr("profuse.data.dataset.ProteinDataset.load", fake_load)

    mgr = ProteinDatasetManager(
        source=tmp_path,
        format=dataset_format,
        aspect="MFO",
        download_if_missing=True,
        transform_labels=False,
    )
    mgr.ensure_ready()

    assert load_calls, "ProteinDataset.load was not called"
    assert load_calls[-1][1] == dataset_format
    assert len(mgr.dataset.records) == len(sample_dataset.records)


def test_local_file_source_is_supported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sample_dataset: ProteinDataset,
):
    """Test source as a direct dataset file path (not only directories)."""
    dataset_json = tmp_path / "dataset.json"
    dataset_json.write_text("{}")

    seen = {}

    def fake_load(self, input_path, format=None):
        seen["path"] = Path(input_path)
        seen["format"] = format
        self.records = dict(sample_dataset.records)

    monkeypatch.setattr("profuse.data.dataset.ProteinDataset.load", fake_load)

    mgr = ProteinDatasetManager(
        source=dataset_json,
        format="json",
        aspect="MFO",
        download_if_missing=True,
        transform_labels=False,
    )
    mgr.ensure_ready()

    assert seen["path"] == dataset_json
    assert seen["format"] == "json"
    assert len(mgr.dataset.records) == len(sample_dataset.records)


def test_local_split_style_folder_autodetect(tmp_path: Path):
    """Test auto-detection/loading of split-style files via load_proteins."""
    for split, uid in [("train", "PX1"), ("val", "PX2"), ("test", "PX3")]:
        (tmp_path / f"{split}_sequences.fasta").write_text(f">{uid}\nMAAA\n")
        (tmp_path / f"{split}_annotations.tsv").write_text(
            f"EntryID\tterm\taspect\n{uid}\tGO:9000\tMFO\n"
        )

    mgr = ProteinDatasetManager(
        source=tmp_path,
        format=None,
        aspect="MFO",
        download_if_missing=True,
        transform_labels=False,
    )
    mgr.ensure_ready()

    assert set(mgr.dataset.records.keys()) == {"PX1", "PX2", "PX3"}
    assert [r.uid for r in mgr.get_split_records("train")] == ["PX1"]
    assert [r.uid for r in mgr.get_split_records("val")] == ["PX2"]
    assert [r.uid for r in mgr.get_split_records("test")] == ["PX3"]
    assert mgr.dataset.metadata.get("source_format") == "split_proteins"


def test_split_style_autodetect_preserves_detected_split_namespace(tmp_path: Path):
    """Split metadata loaded with split_type=None should keep detected namespace."""
    for split, uid in [("train", "PX1"), ("val", "PX2"), ("test", "PX3")]:
        (tmp_path / f"{split}_sequences.fasta").write_text(f">{uid}\nMAAA\n")
        (tmp_path / f"{split}_annotations.tsv").write_text(
            f"EntryID\tterm\taspect\n{uid}\tGO:9000\tMFO\n"
        )
        (tmp_path / f"{split}.txt").write_text(
            "uid,three_way_temporal,three_way_temporal_interval\n"
            f"{uid},1,t0\n"
        )

    mgr = ProteinDatasetManager(
        source=tmp_path,
        format=None,
        aspect="MFO",
        download_if_missing=True,
        transform_labels=False,
    )
    mgr.ensure_ready()

    rec = mgr.dataset.records["PX1"]
    assert "splits" in rec.metadata
    assert "three_way_temporal" in rec.metadata["splits"]
    assert "temporal" not in rec.metadata["splits"]


def test_split_style_autodetect_prefers_temporal_similarity_over_temporal_prefix(tmp_path: Path):
    """Auto-detection should keep the most specific split namespace."""
    for split, uid in [("train", "PX1"), ("val", "PX2"), ("test", "PX3")]:
        (tmp_path / f"{split}_sequences.fasta").write_text(f">{uid}\nMAAA\n")
        (tmp_path / f"{split}_annotations.tsv").write_text(
            f"EntryID\tterm\taspect\n{uid}\tGO:9000\tMFO\n"
        )
        (tmp_path / f"{split}.txt").write_text(
            "uid,temporal_similarity_stratified,temporal_similarity_stratified_partition\n"
            f"{uid},1,test\n"
        )

    mgr = ProteinDatasetManager(
        source=tmp_path,
        format=None,
        aspect="MFO",
        download_if_missing=True,
        transform_labels=False,
    )
    mgr.ensure_ready()

    rec = mgr.dataset.records["PX1"]
    assert "splits" in rec.metadata
    assert "temporal_similarity_stratified" in rec.metadata["splits"]
    assert "temporal" not in rec.metadata["splits"]


def test_profuse_cafa5_format_preserves_similarity_split_metadata(tmp_path: Path):
    """Registered profuse-cafa5 format should keep rich split metadata."""
    rows = [
        ("train", "TR1", 0.20, 0.60, "NK_remote", False),
        ("val", "VA1", 0.45, 0.10, "NK_intermediate", True),
        ("test", "TE1", 0.85, 0.90, "NK_easy", False),
    ]
    for split, uid, seq_score, struct_score, category, struct_missing in rows:
        (tmp_path / f"{split}_sequences.fasta").write_text(f">{uid}\nMAAA\n")
        (tmp_path / f"{split}_annotations.tsv").write_text(
            f"EntryID\tterm\taspect\n{uid}\tGO:9000\tMFO\n"
        )
        (tmp_path / f"{split}.txt").write_text(
            "uid,temporal_similarity_stratified,"
            "temporal_similarity_stratified_partition,"
            "temporal_similarity_stratified_category,"
            "temporal_similarity_stratified_seq_max_to_reference,"
            "temporal_similarity_stratified_struct_max_to_reference,"
            "temporal_similarity_stratified_struct_score_missing,"
            "temporal_similarity_stratified_has_usable_structure\n"
            f"{uid},1,{split},{category},{seq_score},{struct_score},"
            f"{struct_missing},{not struct_missing}\n"
        )

    mgr = ProteinDatasetManager(
        source=tmp_path,
        format="profuse-cafa5",
        aspect="MFO",
        download_if_missing=True,
        transform_labels=False,
    )
    mgr.ensure_ready()

    rec = mgr.dataset.records["TE1"]
    assert "temporal_similarity_stratified" in rec.metadata["splits"]

    stats = mgr.compute_similarity_subset_statistics(thresholds=(0.3, 0.7, 0.95))
    metadata = stats["metadata"]["temporal_similarity_stratified"]

    assert metadata["sequence_bin_counts"] == {
        "lt_30": 1,
        "30_70": 1,
        "70_95": 1,
        "ge_95": 0,
    }
    assert metadata["structure_bin_counts"] == {
        "lt_30": 1,
        "30_70": 1,
        "70_95": 1,
        "ge_95": 0,
    }
    assert metadata["combined_bucket_counts"] == {
        "NK_remote": 1,
        "NK_intermediate": 1,
        "NK_easy": 1,
    }


def test_similarity_metadata_ignores_partition_only_rows(tmp_path: Path):
    """Train/val partition markers should not inflate scored similarity counts."""
    (tmp_path / "train_sequences.fasta").write_text(">TR1\nMAAA\n")
    (tmp_path / "train_annotations.tsv").write_text("EntryID\tterm\taspect\nTR1\tGO:9000\tMFO\n")
    (tmp_path / "train.txt").write_text(
        "uid,temporal_similarity_stratified,temporal_similarity_stratified_partition\n"
        "TR1,1,train\n"
    )

    (tmp_path / "test_sequences.fasta").write_text(">TE1\nMAAA\n")
    (tmp_path / "test_annotations.tsv").write_text("EntryID\tterm\taspect\nTE1\tGO:9000\tMFO\n")
    (tmp_path / "test.txt").write_text(
        "uid,temporal_similarity_stratified,"
        "temporal_similarity_stratified_partition,"
        "temporal_similarity_stratified_category,"
        "temporal_similarity_stratified_seq_max_to_reference,"
        "temporal_similarity_stratified_struct_max_to_reference\n"
        "TE1,1,test,NK_easy,0.85,0.90\n"
    )

    mgr = ProteinDatasetManager(
        source=tmp_path,
        format="profuse-cafa5",
        aspect="MFO",
        download_if_missing=True,
        transform_labels=False,
    )
    mgr.ensure_ready()

    stats = mgr.compute_similarity_subset_statistics(thresholds=(0.3, 0.7, 0.95))
    metadata = stats["metadata"]["temporal_similarity_stratified"]

    assert metadata["protein_count"] == 1
    assert metadata["sequence_score_count"] == 1
    assert metadata["structure_score_count"] == 1
    assert metadata["combined_bucket_counts"] == {"NK_easy": 1}


def test_registry_spec_without_loader_fn_uses_spec_format(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sample_dataset: ProteinDataset,
):
    """Benchmark spec with loader_fn=None should load using spec.format."""
    _touch_file(tmp_path)

    from profuse.data.benchmarks.registry import BenchmarkSpec

    monkeypatch.setattr(
        "profuse.data.dataset_manager.benchmark_registry.get",
        lambda _: BenchmarkSpec(
            name="custom-benchmark",
            url="",
            extracted_dir="",
            format="cafa5",
            loader_fn=None,
        ),
    )
    monkeypatch.setattr(
        "profuse.data.dataset_manager.load_cafa5",
        lambda root, test_targets="annotated": sample_dataset,
    )

    mgr = ProteinDatasetManager(
        source=tmp_path,
        format=None,
        aspect="MFO",
        dataset_name="custom-benchmark",
        download_if_missing=True,
        transform_labels=False,
    )
    mgr.ensure_ready()

    assert len(mgr.dataset.records) == len(sample_dataset.records)


def test_unregistered_dataset_name_falls_back_to_local(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sample_dataset: ProteinDataset,
):
    """If dataset_name is not in registry, manager should still load local source."""
    dataset_json = tmp_path / "dataset.json"
    dataset_json.write_text("{}")

    def raise_unknown(_):
        raise ValueError("Unknown benchmark")

    monkeypatch.setattr("profuse.data.dataset_manager.benchmark_registry.get", raise_unknown)

    called = {}

    def fake_load(self, input_path, format=None):
        called["format"] = format
        self.records = dict(sample_dataset.records)

    monkeypatch.setattr("profuse.data.dataset.ProteinDataset.load", fake_load)

    mgr = ProteinDatasetManager(
        source=tmp_path,
        format="json",
        aspect="MFO",
        dataset_name="non-registered-benchmark",
        download_if_missing=True,
        transform_labels=False,
    )
    mgr.ensure_ready()

    assert called.get("format") == "json"
    assert len(mgr.dataset.records) == len(sample_dataset.records)


def test_transform_labels_false(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_dataset: ProteinDataset):
    """Test behavior when transform_labels=False."""
    _touch_file(tmp_path)
    monkeypatch.setattr(
        "profuse.data.dataset_manager.load_cafa5",
        lambda root, test_targets="annotated": sample_dataset,
    )

    mgr = ProteinDatasetManager(
        source=tmp_path,
        format="cafa5",
        aspect="MFO",
        download_if_missing=True,
        transform_labels=False,  # Don't transform labels
    )
    mgr.ensure_ready()
    
    # Should still build go_terms_to_ids mapping
    assert mgr.num_classes == 2
    assert set(mgr.go_terms_to_ids.keys()) == {"GO:0001", "GO:0003"}
    
    # But records should not have transformed labels
    records = mgr.get_split_records("train")
    assert len(records) == 1
    # Labels should not be transformed (no .labels attribute or it's None/empty)
    assert not hasattr(records[0], "labels") or records[0].labels is None


def test_ensure_ready_idempotent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_dataset: ProteinDataset):
    """Test that calling ensure_ready multiple times is safe."""
    _touch_file(tmp_path)
    
    call_count = 0
    def counting_load_cafa5(root: str, test_targets: str = "annotated") -> ProteinDataset:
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
    assert mgr._loaded is True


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
    monkeypatch.setattr(
        "profuse.data.dataset_manager.load_cafa5",
        lambda root, test_targets="annotated": sample_dataset,
    )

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
    monkeypatch.setattr(
        "profuse.data.dataset_manager.load_cafa5",
        lambda root, test_targets="annotated": sample_dataset,
    )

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
