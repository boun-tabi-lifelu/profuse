import pytest
import tempfile
import json
import torch
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock, mock_open
from typing import Dict, List

from profuse.data.modules.datamodule import (
    TorchProteinDataset,
    SequenceDataset,
    StructureDataset,
    ProteinDataModule,
)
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
            structures=[structure1],
            labels=[0, 1, 0],
            metadata={"split": "train"}
        )
        
        record2 = ProteinRecord(
            uid="P12345",
            structures=[structure2],
            labels=[1, 0, 1],
            metadata={"split": "train"}
        )
        
      
        
        return [record1, record2]
    
    def test_structure_dataset_initialization(self, sample_protein_dataset):
        """Test StructureDataset initialization."""
        dataset = StructureDataset(sample_protein_dataset, )
        assert len(dataset.records) == 2
    
    def test_structure_dataset_getitem(self, sample_protein_dataset):
        """Test StructureDataset __getitem__ method."""
        dataset = StructureDataset(sample_protein_dataset)
        
        item = dataset[0]
        assert "structure" in item
        assert "labels" in item
        assert isinstance(item["structure"], list)
        assert isinstance(item["labels"], list)
    
    def test_structure_dataset_collate_fn(self, sample_protein_dataset):
        """Test StructureDataset collate_fn method."""
        dataset = StructureDataset(sample_protein_dataset, device="cpu")
        
        batch = [
            {"structure": [StructureInfo(source="pdb", structure_id="1AKE_A")], "labels": [0, 1, 0]},
            {"structure": [StructureInfo(source="afdb", structure_id="AF-P12345-F1")], "labels": [1, 0, 1]}
        ]
        
        result = dataset.collate_fn(batch)
        
        assert isinstance(result, BatchProteinInput)
        assert len(result.structures) == 2
        assert result.labels.shape == (2, 3)
        assert torch.is_tensor(result.labels)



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
        return ds

    def _touch(self, p: Path):
        p.mkdir(parents=True, exist_ok=True)
        (p/".ok").write_text("ok")

    def test_datamodule_sequence_pipeline(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_dm_dataset: ProteinDataset):
        self._touch(tmp_path)
        monkeypatch.setattr("profuse.data.dataset_manager.load_cafa5", lambda root: sample_dm_dataset)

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
        monkeypatch.setattr("profuse.data.dataset_manager.load_cafa5", lambda root: sample_dm_dataset)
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
        monkeypatch.setattr("profuse.data.dataset_manager.load_cafa5", lambda root: sample_dm_dataset)

        # with internal manager
        dm = ProteinDataModule(
            source=tmp_path, format="cafa5", aspect="MFO", dataset_type="sequence",
            batch_size=4, num_workers=0, pin_memory=False, shuffle_train=True,
        )
        dm.setup()
        assert dm.train_dataloader().batch_size == 4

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
        monkeypatch.setattr("profuse.data.dataset_manager.load_cafa5", lambda root: sample_dm_dataset)
        dm = ProteinDataModule(source=tmp_path, format="cafa5", aspect="MFO", dataset_type="structure", num_workers=0, pin_memory=False)
        with pytest.raises(NotImplementedError):
            dm.setup()

if __name__ == "__main__":
    pytest.main([__file__])
