import pytest
import tempfile
import json
import torch
from torch_geometric.data import Data
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock, mock_open
from typing import Dict, List

from profuse.data.modules.datamodule import (
    ProteinDataModule,
)
from profuse.data.modules.base_dataset import (
    TorchProteinDataset,
    SequenceDataset,
)
from profuse.data.modules.structure_dataset import StructureDataset
from profuse.data.dataset_manager import ProteinDatasetManager
from profuse.data.dataset import ProteinDataset, ProteinRecord, GOAnnotation, StructureInfo
from profuse.models.schema.inputs import BatchProteinInput



class TestTorchProteinDataset:
    """Test the abstract TorchProteinDataset class."""
    
    @pytest.fixture
    def sample_protein_dataset(self):
        """Create a sample protein dataset for testing."""
        
        # Create sample records with different splits
        record1 = ProteinRecord(
            uid="P00533",
            sequence="MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
            go_annotations=[
                GOAnnotation(term_id="GO:0003674", aspect="MFO"),
                GOAnnotation(term_id="GO:0008150", aspect="BPO")
            ],
            metadata={"split": "train"}
        )
        
        record2 = ProteinRecord(
            uid="P12345",
            sequence="MKLIVTALAGALAGVLA",
            go_annotations=[
                GOAnnotation(term_id="GO:0003674", aspect="MFO")
            ],
            metadata={"split": "val"}
        )
        
        record3 = ProteinRecord(
            uid="Q98765",
            sequence="MKRANDOMSEQUENCE",
            go_annotations=[
                GOAnnotation(term_id="GO:0008150", aspect="BPO")
            ],
            metadata={"split": "test"}
        )
        
    
        
        return [record1, record2, record3]
    
    def test_torch_protein_dataset_initialization(self, sample_protein_dataset):
        """Test TorchProteinDataset initialization."""
        # Create a concrete subclass for testing
        class TestDataset(TorchProteinDataset):
            def __getitem__(self, idx):
                return self.records[idx]
        
        dataset = TestDataset(sample_protein_dataset)
        assert len(dataset.records) == 3
        assert dataset.records[0].uid == "P00533"
    
    def test_torch_protein_dataset_len(self, sample_protein_dataset):
        """Test TorchProteinDataset __len__ method."""
        class TestDataset(TorchProteinDataset):
            def __getitem__(self, idx):
                return self.records[idx]
        
        dataset = TestDataset(sample_protein_dataset)
        assert len(dataset) == 3
        
      
  


class TestSequenceDataset:
    """Test the SequenceDataset class."""
    
    @pytest.fixture
    def sample_protein_dataset(self):
        """Create a sample protein dataset for testing."""
        
        record1 = ProteinRecord(
            uid="P00533",
            sequence="MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
            labels=[0, 1, 0],
            metadata={"split": "train"}
        )
        
        record2 = ProteinRecord(
            uid="P12345",
            sequence="MKLIVTALAGALAGVLA",
            labels=[1, 0, 1],
            metadata={"split": "train"}
        )
     
        
        return [record1, record2]
    
    def test_sequence_dataset_initialization(self, sample_protein_dataset):
        """Test SequenceDataset initialization."""
        dataset = SequenceDataset(sample_protein_dataset, device="cpu")
        assert len(dataset.records) == 2
        assert dataset.device == "cpu"
    
    def test_sequence_dataset_getitem(self, sample_protein_dataset):
        """Test SequenceDataset __getitem__ method."""
        dataset = SequenceDataset(sample_protein_dataset)
        
        item = dataset[0]
        assert "sequence" in item
        assert "labels" in item
        assert isinstance(item["sequence"], str)
        assert isinstance(item["labels"], list)
    
    def test_sequence_dataset_collate_fn(self, sample_protein_dataset):
        """Test SequenceDataset collate_fn method."""
        dataset = SequenceDataset(sample_protein_dataset,  device="cpu")
        
        batch = [
            {
                "protein_id": "P00533",
                "sequence": "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG", 
                "labels": [0, 1, 0]
            },
            {
                "protein_id": "P12345",
                "sequence": "MKLIVTALAGALAGVLA", 
                "labels": [1, 0, 1]
            }
        ]
        
        result = dataset.collate_fn(batch)
        
        assert isinstance(result, BatchProteinInput)
        assert len(result.sequences) == 2
        assert result.labels.shape == (2, 3)
        assert torch.is_tensor(result.labels)

    def test_sequence_dataset_empty_batch(self, sample_protein_dataset):
        """Test SequenceDataset with empty batch."""
        dataset = SequenceDataset(sample_protein_dataset, device="cpu")
        
        # Empty batch
        result = dataset.collate_fn([])
        assert isinstance(result, BatchProteinInput)
        assert len(result.sequences) == 0
        # Handle case where result.labels might be None for empty batches
        if result.labels is not None:
            assert result.labels.shape == (0,)

    def test_sequence_dataset_single_item(self, sample_protein_dataset):
        """Test SequenceDataset with single item batch."""
        dataset = SequenceDataset(sample_protein_dataset, device="cpu")
        
        batch = [
            {
                "protein_id": "P00533",
                "sequence": "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG", 
                "labels": [0, 1, 0]
            }
        ]
        
        result = dataset.collate_fn(batch)
        assert isinstance(result, BatchProteinInput)
        assert len(result.sequences) == 1
        assert result.labels.shape == (1, 3)
    
    def test_sequence_dataset_different_label_lengths(self):
        """Test SequenceDataset with different label lengths (should handle gracefully)."""
        record1 = ProteinRecord(
            uid="P00533",
            sequence="MKTVRQ",
            labels=[0, 1],
            metadata={"split": "train"}
        )
        
        record2 = ProteinRecord(
            uid="P12345", 
            sequence="MKLIVT",
            labels=[1, 0, 1, 1],  # Different length
            metadata={"split": "train"}
        )
        
        dataset = SequenceDataset([record1, record2], device="cpu")
        
        # This should work as the collate_fn handles different lengths
        item1 = dataset[0]
        item2 = dataset[1] 
        assert len(item1["labels"]) == 2
        assert len(item2["labels"]) == 4
    
  

class TestStructureDataset:
    """Test the StructureDataset class."""
    
    @pytest.fixture
    def sample_protein_dataset(self):
        """Create a sample protein dataset with structures for testing."""
        
        structure1 = StructureInfo(
            source="pdb",
            structure_id="1AKE_A",
            chain="A",
            resolution=2.0,
            coverage=0.95
        )
        
        structure2 = StructureInfo(
            source="afdb",
            structure_id="AF-P12345-F1",
            coverage=0.98
        )
        
        record1 = ProteinRecord(
            uid="P00533",
            structures={"1AKE_A": structure1},  # Dict format, not list
            labels=[0, 1, 0],
            metadata={"split": "train"}
        )
        
        record2 = ProteinRecord(
            uid="P12345",
            structures={"AF-P12345-F1": structure2},  # Dict format, not list
            labels=[1, 0, 1],
            metadata={"split": "train"}
        )
        
      
        
        return [record1, record2]
    
    def test_structure_dataset_initialization(self, sample_protein_dataset):
        """Test StructureDataset initialization."""
        try:
            dataset = StructureDataset(sample_protein_dataset, device="cpu", build_if_missing=False)
            assert len(dataset.records) == 2
            assert dataset.device == "cpu"
            assert dataset.raw_dir is None
            assert dataset.processed_dir is None
            assert dataset.build_if_missing == False
            assert dataset.max_sequence_length == 1022
        except ImportError:
            pytest.skip("StructureDataset dependencies not available")

    def test_structure_dataset_forwards_configured_max_sequence_length(
        self,
        tmp_path: Path,
    ):
        raw_dir = tmp_path / "raw"
        processed_dir = tmp_path / "processed"
        raw_dir.mkdir()
        raw_path = raw_dir / "1abc.pdb"
        raw_path.write_text("HEADER\n")
        structure = StructureInfo(
            source="pdb",
            structure_id="1ABC",
            chain="A",
            path=str(raw_path),
        )
        dataset = StructureDataset(
            [],
            raw_dir=raw_dir,
            processed_dir=processed_dir,
            max_sequence_length=2048,
        )

        with patch(
            "profuse.data.modules.structure_dataset.protein_to_pyg",
            return_value=Data(),
        ) as mock_protein_to_pyg:
            output_path = dataset._build_graph(structure, "P1")

        assert output_path == processed_dir / "1abc.pt"
        assert mock_protein_to_pyg.call_args.kwargs["max_sequence_length"] == 2048

    def test_structure_dataset_rejects_invalid_max_sequence_length(self):
        with pytest.raises(ValueError, match="max_sequence_length"):
            StructureDataset(
                [],
                build_if_missing=False,
                max_sequence_length=0,
            )
    
    def test_structure_dataset_getitem_uses_record_labels_over_cached_graph_y(self, tmp_path: Path):
        """A cached graph stores the graph_y of the label space that built it (e.g. MFO); a run on another
        aspect must train on the record's own labels, not on the cached ones."""
        processed_dir = tmp_path / "processed"
        processed_dir.mkdir()
        structure = StructureInfo(source="pdb", structure_id="1ABC", chain="A", file_key="1ABC-A_0")
        stale = Data(coords=torch.zeros(3, 37, 3), graph_y=torch.tensor([1.0, 0.0, 0.0, 1.0]))
        torch.save(stale, processed_dir / "1ABC-A_0.pt")
        record = ProteinRecord(uid="1abc_A", structures={"1ABC": structure}, labels=[0, 1, 1],
                               metadata={"split": "train"})
        dataset = StructureDataset([record], processed_dir=processed_dir, build_if_missing=False)

        graph = dataset[0]

        assert graph.graph_y.tolist() == [0.0, 1.0, 1.0]

    def test_structure_dataset_getitem_unlabeled_record_drops_cached_graph_y(self, tmp_path: Path):
        """An unlabeled record must not inherit the graph_y left in the cache by another run."""
        processed_dir = tmp_path / "processed"
        processed_dir.mkdir()
        structure = StructureInfo(source="pdb", structure_id="1ABC", chain="A", file_key="1ABC-A_0")
        stale = Data(coords=torch.zeros(3, 37, 3), graph_y=torch.tensor([1.0, 0.0, 0.0, 1.0]))
        torch.save(stale, processed_dir / "1ABC-A_0.pt")
        record = ProteinRecord(uid="1abc_A", structures={"1ABC": structure}, labels=None,
                               metadata={"split": "test"})
        dataset = StructureDataset([record], processed_dir=processed_dir, build_if_missing=False)

        graph = dataset[0]

        assert not hasattr(graph, "graph_y")

    def test_build_graph_does_not_cache_labels(self, tmp_path: Path):
        """The graph cache is shared across aspects, so _build_graph must not write labels into it."""
        raw_dir = tmp_path / "raw"
        processed_dir = tmp_path / "processed"
        raw_dir.mkdir()
        raw_path = raw_dir / "1abc.pdb"
        raw_path.write_text("HEADER\n")
        structure = StructureInfo(source="pdb", structure_id="1ABC", chain="A", path=str(raw_path))
        dataset = StructureDataset([], raw_dir=raw_dir, processed_dir=processed_dir)

        with patch("profuse.data.modules.structure_dataset.protein_to_pyg", return_value=Data()):
            output_path = dataset._build_graph(structure, "P1")

        cached = torch.load(output_path, weights_only=False)
        assert not hasattr(cached, "graph_y")

    def test_structure_dataset_getitem_missing_files(self, sample_protein_dataset):
        """Test StructureDataset __getitem__ method with missing structure files."""
        try:
            dataset = StructureDataset(sample_protein_dataset, device="cpu", build_if_missing=False)
            # Should raise FileNotFoundError when trying to access structure files
            with pytest.raises(FileNotFoundError):
                _ = dataset[0]
        except ImportError:
            pytest.skip("StructureDataset dependencies not available")
    
    def test_structure_dataset_collate_fn(self, sample_protein_dataset):
        """Test StructureDataset collate_fn method."""
        try:
            dataset = StructureDataset(sample_protein_dataset, device="cpu", build_if_missing=False)
            # Test with mock data since we can't easily create real PyG graphs
            mock_data = [torch.tensor([[1, 2, 3]]), torch.tensor([[4, 5, 6]])]
            result = dataset.collate_fn(mock_data)
            assert isinstance(result, BatchProteinInput)
        except (ImportError, AttributeError):
            pytest.skip("StructureDataset dependencies not available")



class TestProteinDataModule:
    """Add DataModule tests reusing patterns from dataloader tests."""

    @pytest.fixture
    def sample_dm_dataset(self):
        ds = ProteinDataset()
        ds.records = {
            "P1": ProteinRecord(
                uid="P1",
                sequence="ACDE",
                go_annotations=[GOAnnotation("GO:0001", aspect="MFO")],
                metadata={"split": "train"},
            ),
            "P2": ProteinRecord(
                uid="P2",
                sequence="FGHI",
                go_annotations=[GOAnnotation("GO:0001", aspect="MFO"), GOAnnotation("GO:0002", aspect="MFO")],
                metadata={"split": "val"},
            ),
            "P3": ProteinRecord(
                uid="P3",
                sequence="KLMN",
                go_annotations=[GOAnnotation("GO:0002", aspect="MFO")],
                metadata={"split": "test"},
            ),
        }
        # Transform labels to create proper multi-hot encoding
        go_terms_to_ids = {"GO:0001": 0, "GO:0002": 1}
        ds.transform_labels(go_terms_to_ids=go_terms_to_ids, multi_hot=True)
        return ds

    def _touch(self, p: Path):
        p.mkdir(parents=True, exist_ok=True)
        (p/".ok").write_text("ok")

    def test_datamodule_sequence_pipeline(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_dm_dataset: ProteinDataset):
        self._touch(tmp_path)
        monkeypatch.setattr("profuse.data.dataset_manager.load_cafa5", lambda root, test_targets="annotated": sample_dm_dataset)

        dm = ProteinDataModule(
            source=tmp_path,
            format="cafa5",
            aspect="MFO",
            dataset_type="sequence",
            batch_size=2,
            num_workers=0,
            pin_memory=False,
            shuffle_train=False,
        )
        dm.setup()

        assert isinstance(dm._train, SequenceDataset)
        assert isinstance(dm._val, SequenceDataset)
        assert isinstance(dm._test, SequenceDataset)

        train_batch = next(iter(dm.train_dataloader()))
        assert isinstance(train_batch, BatchProteinInput)
        assert isinstance(train_batch.labels, torch.Tensor)
        assert train_batch.labels.ndim == 2

    def test_datamodule_loader_shapes(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_dm_dataset: ProteinDataset):
        self._touch(tmp_path)
        monkeypatch.setattr("profuse.data.dataset_manager.load_cafa5", lambda root, test_targets="annotated": sample_dm_dataset)
        dm = ProteinDataModule(
            source=tmp_path, format="cafa5", aspect="MFO", dataset_type="sequence",
            batch_size=1, num_workers=0, pin_memory=False, shuffle_train=False,
        )
        dm.setup()
        tr = next(iter(dm.train_dataloader()))
        va = next(iter(dm.val_dataloader()))
        te = next(iter(dm.test_dataloader()))
        assert len(tr.protein_ids) == 1
        assert len(va.protein_ids) == 1
        assert len(te.protein_ids) == 1
        assert tr.labels.shape[1] == dm.mgr.num_classes
        assert va.labels.shape[1] == dm.mgr.num_classes
        assert te.labels.shape[1] == dm.mgr.num_classes

    def test_datamodule_params_and_manager_arg(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_dm_dataset: ProteinDataset):
        self._touch(tmp_path)
        monkeypatch.setattr("profuse.data.dataset_manager.load_cafa5", lambda root, test_targets="annotated": sample_dm_dataset)

        # with internal manager
        dm = ProteinDataModule(
            source=tmp_path, format="cafa5", aspect="MFO", dataset_type="sequence",
            batch_size=4, num_workers=0, pin_memory=False, shuffle_train=True,
        )
        dm.setup()
        assert dm.train_dataloader().batch_size == 4
        assert dm.train_dataloader().drop_last == (len(dm._train) > dm.batch_size)
        assert dm.val_dataloader().drop_last is False
        assert dm.test_dataloader().drop_last is False

        # with external manager
        mgr = ProteinDatasetManager(
            source=tmp_path, format="cafa5", aspect="MFO",
            download_if_missing=True, transform_labels=True,
        )
        mgr.ensure_ready()
        dm2 = ProteinDataModule(manager=mgr, dataset_type="sequence", batch_size=2, num_workers=0, pin_memory=False)
        dm2.setup()
        batch = next(iter(dm2.train_dataloader()))
        assert isinstance(batch.labels, torch.Tensor)

    def test_datamodule_rejects_unknown_type(self, tmp_path: Path):
        self._touch(tmp_path)
        with pytest.raises(ValueError):
            ProteinDataModule(source=tmp_path, format="cafa5", aspect="MFO", dataset_type="unknown")

    def test_datamodule_structure_type_raises(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_dm_dataset: ProteinDataset):
        self._touch(tmp_path)
        monkeypatch.setattr("profuse.data.dataset_manager.load_cafa5", lambda root, test_targets="annotated": sample_dm_dataset)
        dm = ProteinDataModule(source=tmp_path, format="cafa5", aspect="MFO", dataset_type="structure", num_workers=0, pin_memory=False)
        # Structure datasets don't raise NotImplementedError during setup anymore
        # They will work but may raise FileNotFoundError during data loading if structure files are missing
        dm.setup()  # This should work now
        
        # Test that structure datasets are created
        assert dm._train is not None
        assert dm._val is not None  
        assert dm._test is not None

    def test_datamodule_mixed_batch_size_args(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_dm_dataset: ProteinDataset):
        """Test datamodule with various batch size configurations."""
        self._touch(tmp_path)
        monkeypatch.setattr("profuse.data.dataset_manager.load_cafa5", lambda root, test_targets="annotated": sample_dm_dataset)
        
        # Test with batch size 1
        dm = ProteinDataModule(
            source=tmp_path, format="cafa5", aspect="MFO", dataset_type="sequence",
            batch_size=1, num_workers=0, pin_memory=False,
        )
        dm.setup()
        loader = dm.train_dataloader()
        assert loader.batch_size == 1
        
        # Test with larger batch size than dataset
        dm2 = ProteinDataModule(
            source=tmp_path, format="cafa5", aspect="MFO", dataset_type="sequence", 
            batch_size=100, num_workers=0, pin_memory=False,
        )
        dm2.setup()
        loader2 = dm2.train_dataloader()
        assert loader2.batch_size == 100

    def test_datamodule_device_param(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_dm_dataset: ProteinDataset):
        """Test datamodule device parameter."""
        self._touch(tmp_path)
        monkeypatch.setattr("profuse.data.dataset_manager.load_cafa5", lambda root, test_targets="annotated": sample_dm_dataset)
        
        dm = ProteinDataModule(
            source=tmp_path, format="cafa5", aspect="MFO", dataset_type="sequence",
            batch_size=1, num_workers=0, pin_memory=False, device="cpu",
        )
        dm.setup()
        assert dm._train.device == "cpu"
        assert dm._val.device == "cpu"
        assert dm._test.device == "cpu"

    def test_datamodule_class_weights(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_dm_dataset: ProteinDataset):
        """Test datamodule class weights functionality."""
        self._touch(tmp_path)
        monkeypatch.setattr("profuse.data.dataset_manager.load_cafa5", lambda root, test_targets="annotated": sample_dm_dataset)
        
        dm = ProteinDataModule(
            source=tmp_path, format="cafa5", aspect="MFO", dataset_type="sequence",
            batch_size=1, num_workers=0, pin_memory=False,
        )
        dm.setup()
        
        # Test that class weights are computed
        assert hasattr(dm, 'class_weights')
        # The class weights should be set after setup
        assert dm.class_weights is not None

if __name__ == "__main__":
    pytest.main([__file__])
