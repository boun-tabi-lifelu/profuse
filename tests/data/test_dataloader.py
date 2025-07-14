import pytest
import tempfile
import json
import torch
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock, mock_open
from typing import Dict, List

from profuse.data.dataloader import (
    TorchProteinDataset,
    SequenceDataset,
    StructureDataset,
    ProteinDataLoader,
    DatasetFormat,
    DatasetType
)
from profuse.data.dataset import ProteinDataset, ProteinRecord, GOAnnotation, StructureInfo, OntologyAspect
from profuse.models.schema.inputs import BatchProteinInput


class TestTorchProteinDataset:
    """Test the abstract TorchProteinDataset class."""
    
    @pytest.fixture
    def sample_protein_dataset(self):
        """Create a sample protein dataset for testing."""
        dataset = ProteinDataset()
        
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
        
        dataset.records = {
            "P00533": record1,
            "P12345": record2,
            "Q98765": record3
        }
        
        return dataset
    
    def test_torch_protein_dataset_initialization(self, sample_protein_dataset):
        """Test TorchProteinDataset initialization."""
        # Create a concrete subclass for testing
        class TestDataset(TorchProteinDataset):
            def __getitem__(self, idx):
                return self.records[idx]
        
        dataset = TestDataset(sample_protein_dataset, split="train")
        assert len(dataset.records) == 1
        assert dataset.records[0].uid == "P00533"
    
    def test_torch_protein_dataset_len(self, sample_protein_dataset):
        """Test TorchProteinDataset __len__ method."""
        class TestDataset(TorchProteinDataset):
            def __getitem__(self, idx):
                return self.records[idx]
        
        dataset = TestDataset(sample_protein_dataset, split="train")
        assert len(dataset) == 1
        
        dataset = TestDataset(sample_protein_dataset, split="val")
        assert len(dataset) == 1
        
        dataset = TestDataset(sample_protein_dataset, split="test")
        assert len(dataset) == 1
    
    def test_torch_protein_dataset_abstract_method(self, sample_protein_dataset):
        """Test that TorchProteinDataset cannot be instantiated directly."""
        with pytest.raises(TypeError):
            TorchProteinDataset(sample_protein_dataset, split="train")


class TestSequenceDataset:
    """Test the SequenceDataset class."""
    
    @pytest.fixture
    def sample_protein_dataset(self):
        """Create a sample protein dataset for testing."""
        dataset = ProteinDataset()
        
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
        
        dataset.records = {
            "P00533": record1,
            "P12345": record2
        }
        
        return dataset
    
    def test_sequence_dataset_initialization(self, sample_protein_dataset):
        """Test SequenceDataset initialization."""
        dataset = SequenceDataset(sample_protein_dataset, split="train", device="cpu")
        assert len(dataset.records) == 2
        assert dataset.device == "cpu"
    
    def test_sequence_dataset_getitem(self, sample_protein_dataset):
        """Test SequenceDataset __getitem__ method."""
        dataset = SequenceDataset(sample_protein_dataset, split="train")
        
        item = dataset[0]
        assert "sequence" in item
        assert "labels" in item
        assert isinstance(item["sequence"], str)
        assert isinstance(item["labels"], list)
    
    def test_sequence_dataset_collate_fn(self, sample_protein_dataset):
        """Test SequenceDataset collate_fn method."""
        dataset = SequenceDataset(sample_protein_dataset, split="train", device="cpu")
        
        batch = [
            {"sequence": "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG", "labels": [0, 1, 0]},
            {"sequence": "MKLIVTALAGALAGVLA", "labels": [1, 0, 1]}
        ]
        
        result = dataset.collate_fn(batch)
        
        assert isinstance(result, BatchProteinInput)
        assert len(result.sequences) == 2
        assert result.labels.shape == (2, 3)
        assert torch.is_tensor(result.labels)
    
    def test_sequence_dataset_collate_fn_cuda(self, sample_protein_dataset):
        """Test SequenceDataset collate_fn with CUDA device."""
        if torch.cuda.is_available():
            dataset = SequenceDataset(sample_protein_dataset, split="train", device="cuda")
            
            batch = [
                {"sequence": "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG", "labels": [0, 1, 0]},
                {"sequence": "MKLIVTALAGALAGVLA", "labels": [1, 0, 1]}
            ]
            
            result = dataset.collate_fn(batch)
            assert result.labels.device.type == "cuda"


class TestStructureDataset:
    """Test the StructureDataset class."""
    
    @pytest.fixture
    def sample_protein_dataset(self):
        """Create a sample protein dataset with structures for testing."""
        dataset = ProteinDataset()
        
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
        
        dataset.records = {
            "P00533": record1,
            "P12345": record2
        }
        
        return dataset
    
    def test_structure_dataset_initialization(self, sample_protein_dataset):
        """Test StructureDataset initialization."""
        dataset = StructureDataset(sample_protein_dataset, split="train", device="cpu")
        assert len(dataset.records) == 2
        assert dataset.device == "cpu"
    
    def test_structure_dataset_getitem(self, sample_protein_dataset):
        """Test StructureDataset __getitem__ method."""
        dataset = StructureDataset(sample_protein_dataset, split="train")
        
        item = dataset[0]
        assert "structure" in item
        assert "labels" in item
        assert isinstance(item["structure"], list)
        assert isinstance(item["labels"], list)
    
    def test_structure_dataset_collate_fn(self, sample_protein_dataset):
        """Test StructureDataset collate_fn method."""
        dataset = StructureDataset(sample_protein_dataset, split="train", device="cpu")
        
        batch = [
            {"structure": [StructureInfo(source="pdb", structure_id="1AKE_A")], "labels": [0, 1, 0]},
            {"structure": [StructureInfo(source="afdb", structure_id="AF-P12345-F1")], "labels": [1, 0, 1]}
        ]
        
        result = dataset.collate_fn(batch)
        
        assert isinstance(result, BatchProteinInput)
        assert len(result.structures) == 2
        assert result.labels.shape == (2, 3)
        assert torch.is_tensor(result.labels)


class TestProteinDataLoader:
    """Test the ProteinDataLoader class."""
    
    @pytest.fixture
    def sample_dataset_path(self, tmp_path):
        """Create a sample dataset path for testing."""
        return tmp_path / "test_dataset"
    
    @pytest.fixture
    def mock_protein_dataset(self):
        """Create a mock protein dataset."""
        dataset = ProteinDataset()
        
        # Create sample records
        for i in range(10):
            record = ProteinRecord(
                uid=f"P{i:05d}",
                sequence=f"MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG{i}",
                go_annotations=[
                    GOAnnotation(term_id=f"GO:0003674", aspect="MFO"),
                    GOAnnotation(term_id=f"GO:0006096", aspect="MFO"),
                    GOAnnotation(term_id=f"GO:0008150", aspect="BPO")
                ],
                metadata={"split": "train" if i < 7 else "val" if i < 9 else "test"}
            )
            dataset.records[f"P{i:05d}"] = record
        
        return dataset
    
    def test_protein_dataloader_initialization(self, sample_dataset_path):
        """Test ProteinDataLoader initialization."""
        dataloader = ProteinDataLoader(
            path=str(sample_dataset_path),
            format="cafa5",
            aspect="MFO",
            dataset_type="sequence",
            batch_size=16,
            num_workers=4
        )
        
        assert dataloader.path == sample_dataset_path
        assert dataloader.format == "cafa5"
        assert dataloader.aspect == "MFO"
        assert dataloader.dataset_type == "sequence"
        assert dataloader.batch_size == 16
        assert dataloader.num_workers == 4
        assert dataloader.report_stats == False
        assert dataloader._is_loaded == False
    
    def test_protein_dataloader_invalid_format(self):
        """Test ProteinDataLoader with invalid format."""
        with pytest.raises(ValueError, match="Unsupported format"):
            ProteinDataLoader(
                path="test",
                format="invalid_format",
                aspect="MFO"
            )
    
    def test_protein_dataloader_invalid_aspect(self):
        """Test ProteinDataLoader with invalid aspect."""
        with pytest.raises(ValueError, match="Unsupported aspect"):
            ProteinDataLoader(
                path="test",
                format="cafa5",
                aspect="INVALID"
            )
    
    def test_protein_dataloader_invalid_dataset_type(self):
        """Test ProteinDataLoader with invalid dataset type."""
        with pytest.raises(ValueError, match="Unsupported dataset type"):
            ProteinDataLoader(
                path="test",
                format="cafa5",
                aspect="MFO",
                dataset_type="invalid"
            )
    
    @patch('profuse.data.dataloader.load_cafa5')
    def test_load_dataset_cafa5(self, mock_load_cafa5, sample_dataset_path, mock_protein_dataset):
        """Test loading CAFA5 dataset."""
        mock_load_cafa5.return_value = mock_protein_dataset
        
        dataloader = ProteinDataLoader(
            path=str(sample_dataset_path),
            format="cafa5",
            aspect="MFO"
        )
        
        dataloader._load_dataset()
        
        mock_load_cafa5.assert_called_once_with(str(sample_dataset_path))
        assert dataloader.dataset == mock_protein_dataset
    
    @patch('profuse.data.dataloader.load_pdbch')
    def test_load_dataset_pdbch(self, mock_load_pdbch, sample_dataset_path, mock_protein_dataset):
        """Test loading PDBch dataset."""
        mock_load_pdbch.return_value = mock_protein_dataset
        
        dataloader = ProteinDataLoader(
            path=str(sample_dataset_path),
            format="pdbch",
            aspect="MFO"
        )
        
        dataloader._load_dataset()
        
        mock_load_pdbch.assert_called_once_with(str(sample_dataset_path))
        assert dataloader.dataset == mock_protein_dataset
    
    def test_load_dataset_json(self, sample_dataset_path, mock_protein_dataset):
        """Test loading JSON dataset."""
        # Create a JSON file
        json_file = sample_dataset_path / "dataset.json"
        json_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Save dataset to JSON
        data = {}
        for uid, record in mock_protein_dataset.records.items():
            data[uid] = {
                "uid": record.uid,
                "sequence": record.sequence,
                "go_annotations": [
                    {
                        "term_id": ann.term_id,
                        "aspect": ann.aspect,
                        "evidence_code": ann.evidence_code
                    }
                    for ann in record.go_annotations
                ],
                "structures": [],
                "metadata": record.metadata
            }
        
        with open(json_file, 'w') as f:
            json.dump(data, f)
        
        dataloader = ProteinDataLoader(
            path=str(json_file),
            format="json",
            aspect="MFO"
        )
        
        dataloader._load_dataset()
        assert len(dataloader.dataset.records) == 10
    
    def test_transform_labels(self, sample_dataset_path, mock_protein_dataset):
        """Test label transformation."""
        dataloader = ProteinDataLoader(
            path=str(sample_dataset_path),
            format="cafa5",
            aspect="MFO"
        )
        dataloader.dataset = mock_protein_dataset
        
        dataloader.transform_labels()
        
        assert hasattr(dataloader, 'go_terms_to_ids')
        assert len(dataloader.go_terms_to_ids) == 2 # Two unique GO terms
        assert dataloader.num_classes == 2
    
    def test_transform_labels_with_num_classes(self, sample_dataset_path, mock_protein_dataset):
        """Test label transformation with specified num_classes."""
        dataloader = ProteinDataLoader(
            path=str(sample_dataset_path),
            format="cafa5",
            aspect="MFO",
            num_classes=2
        )
        dataloader.dataset = mock_protein_dataset
        
        dataloader.transform_labels()
        
        assert dataloader.num_classes == 2
    
    def test_transform_labels_num_classes_mismatch(self, sample_dataset_path, mock_protein_dataset):
        """Test label transformation with mismatched num_classes."""
        dataloader = ProteinDataLoader(
            path=str(sample_dataset_path),
            format="cafa5",
            aspect="MFO",
            num_classes=5  # Wrong number
        )
        dataloader.dataset = mock_protein_dataset
        
        with pytest.raises(ValueError, match="Number of classes"):
            dataloader.transform_labels()
    
    def test_save_go_terms_to_ids(self, sample_dataset_path, mock_protein_dataset, tmp_path):
        """Test saving GO terms to IDs mapping."""
        dataloader = ProteinDataLoader(
            path=str(sample_dataset_path),
            format="cafa5",
            aspect="MFO"
        )
        dataloader.dataset = mock_protein_dataset
        dataloader.transform_labels()
        
        output_path = tmp_path / "go_terms.json"
        dataloader.save_go_terms_to_ids(str(output_path))
        
        assert output_path.exists()
        
        with open(output_path, 'r') as f:
            data = json.load(f)
        
        assert len(data) == 2
        assert "GO:0003674" in data
        assert "GO:0006096" in data
    
    @patch('profuse.data.dataloader.load_cafa5')
    def test_setup_existing_path(self, mock_load_cafa5, sample_dataset_path, mock_protein_dataset):
        """Test setup with existing path."""
        mock_load_cafa5.return_value = mock_protein_dataset
        sample_dataset_path.mkdir(parents=True, exist_ok=True)
        
        dataloader = ProteinDataLoader(
            path=str(sample_dataset_path),
            format="cafa5",
            aspect="MFO"
        )
        
        dataloader.setup()
        
        assert dataloader._is_loaded == True
        mock_load_cafa5.assert_called_once()
    
    @patch('profuse.data.dataloader.load_cafa5')
    def test_setup_already_loaded(self, mock_load_cafa5, sample_dataset_path, mock_protein_dataset):
        """Test setup when dataset is already loaded."""
        mock_load_cafa5.return_value = mock_protein_dataset
        sample_dataset_path.mkdir(parents=True, exist_ok=True)
        
        dataloader = ProteinDataLoader(
            path=str(sample_dataset_path),
            format="cafa5",
            aspect="MFO"
        )
        
        dataloader.setup()
        dataloader.setup()  # Call again
        
        # Should only be called once
        mock_load_cafa5.assert_called_once()
    
    def test_download_dataset_not_implemented(self, sample_dataset_path):
        """Test that download_dataset raises NotImplementedError."""
        dataloader = ProteinDataLoader(
            path=str(sample_dataset_path),
            format="cafa5",
            aspect="MFO"
        )
        
        with pytest.raises(NotImplementedError):
            dataloader.download_dataset()
    
    @patch('profuse.data.dataloader.load_cafa5')
    def test_train_dataloader(self, mock_load_cafa5, sample_dataset_path, mock_protein_dataset):
        """Test train dataloader creation."""
        mock_load_cafa5.return_value = mock_protein_dataset
        sample_dataset_path.mkdir(parents=True, exist_ok=True)
        
        dataloader = ProteinDataLoader(
            path=str(sample_dataset_path),
            format="cafa5",
            aspect="MFO",
            dataset_type="sequence"
        )
        
        dataloader.setup()
        train_loader = dataloader.train_dataloader()
        
        assert train_loader is not None
        assert train_loader.batch_size == 16
    
    @patch('profuse.data.dataloader.load_cafa5')
    def test_val_dataloader(self, mock_load_cafa5, sample_dataset_path, mock_protein_dataset):
        """Test validation dataloader creation."""
        mock_load_cafa5.return_value = mock_protein_dataset
        sample_dataset_path.mkdir(parents=True, exist_ok=True)
        
        dataloader = ProteinDataLoader(
            path=str(sample_dataset_path),
            format="cafa5",
            aspect="MFO",
            dataset_type="sequence"
        )
        
        dataloader.setup()
        val_loader = dataloader.val_dataloader()
        
        assert val_loader is not None
        assert val_loader.batch_size == 16
    
    @patch('profuse.data.dataloader.load_cafa5')
    def test_test_dataloader(self, mock_load_cafa5, sample_dataset_path, mock_protein_dataset):
        """Test test dataloader creation."""
        mock_load_cafa5.return_value = mock_protein_dataset
        sample_dataset_path.mkdir(parents=True, exist_ok=True)
        
        dataloader = ProteinDataLoader(
            path=str(sample_dataset_path),
            format="cafa5",
            aspect="MFO",
            dataset_type="sequence"
        )
        
        dataloader.setup()
        test_loader = dataloader.test_dataloader()
        
        assert test_loader is not None
        assert test_loader.batch_size == 16
    
    @patch('profuse.data.dataloader.load_cafa5')
    def test_get_class_weights(self, mock_load_cafa5, sample_dataset_path, mock_protein_dataset):
        """Test getting class weights."""
        mock_load_cafa5.return_value = mock_protein_dataset
        sample_dataset_path.mkdir(parents=True, exist_ok=True)
        
        dataloader = ProteinDataLoader(
            path=str(sample_dataset_path),
            format="cafa5",
            aspect="MFO"
        )
        
        dataloader.setup()
        weights = dataloader.get_class_weights()

        assert isinstance(weights, dict)
        assert weights[0] == 1.0
        assert weights[1] == 1.0
    
    # TODO: fix this test. it is not working.
    @patch('profuse.data.dataloader.load_cafa5')
    def test_log_statistics(self, mock_load_cafa5, sample_dataset_path, mock_protein_dataset, caplog):
        """Test logging statistics."""
        mock_load_cafa5.return_value = mock_protein_dataset
        sample_dataset_path.mkdir(parents=True, exist_ok=True)
        
        dataloader = ProteinDataLoader(
            path=str(sample_dataset_path),
            format="cafa5",
            aspect="MFO",
            report_stats=True
        )
        
        dataloader.setup()
        print(caplog.text)
        # Check that statistics were logged
        assert "Dataset Statistics" in caplog.text
        assert "Total proteins: 10" in caplog.text
    
    @patch('profuse.data.dataloader.load_cafa5')
    def test_get_protein_record(self, mock_load_cafa5, sample_dataset_path, mock_protein_dataset):
        """Test getting a specific protein record."""
        mock_load_cafa5.return_value = mock_protein_dataset
        sample_dataset_path.mkdir(parents=True, exist_ok=True)
        
        dataloader = ProteinDataLoader(
            path=str(sample_dataset_path),
            format="cafa5",
            aspect="MFO"
        )
        
        dataloader.setup()
        
        record = dataloader.get_protein_record("P00000")
        assert record is not None
        assert record.uid == "P00000"
        
        record = dataloader.get_protein_record("P00001")
        assert record is not None
        assert record.uid == "P00001"
    
    @patch('profuse.data.dataloader.load_cafa5')
    def test_get_all_go_terms(self, mock_load_cafa5, sample_dataset_path, mock_protein_dataset):
        """Test getting all GO terms for a protein."""
        mock_load_cafa5.return_value = mock_protein_dataset
        sample_dataset_path.mkdir(parents=True, exist_ok=True)
        
        dataloader = ProteinDataLoader(
            path=str(sample_dataset_path),
            format="cafa5",
            aspect="MFO"
        )
        
        dataloader.setup()
        
        go_terms = dataloader.get_all_go_terms("P00001")
        assert go_terms is not None
        assert "MFO" in go_terms
        assert "BPO" in go_terms
        assert "CCO" in go_terms
        
        # Test with non-existent protein
        go_terms = dataloader.get_all_go_terms("NONEXISTENT")
        assert go_terms is None
    
    @patch('profuse.data.dataloader.load_cafa5')
    def test_get_sequence(self, mock_load_cafa5, sample_dataset_path, mock_protein_dataset):
        """Test getting protein sequence."""
        mock_load_cafa5.return_value = mock_protein_dataset
        sample_dataset_path.mkdir(parents=True, exist_ok=True)
        
        dataloader = ProteinDataLoader(
            path=str(sample_dataset_path),
            format="cafa5",
            aspect="MFO"
        )
        
        dataloader.setup()
        
        sequence = dataloader.get_sequence("P00001")
        assert sequence is not None
        assert isinstance(sequence, str)
        
        # Test with non-existent protein
        sequence = dataloader.get_sequence("NONEXISTENT")
        assert sequence is None
    
    @patch('profuse.data.dataloader.load_cafa5')
    def test_get_sequences(self, mock_load_cafa5, sample_dataset_path, mock_protein_dataset):
        """Test getting all protein sequences."""
        mock_load_cafa5.return_value = mock_protein_dataset
        sample_dataset_path.mkdir(parents=True, exist_ok=True)
        
        dataloader = ProteinDataLoader(
            path=str(sample_dataset_path),
            format="cafa5",
            aspect="MFO"
        )
        
        dataloader.setup()
        
        sequences = dataloader.get_sequences()
        assert isinstance(sequences, dict)
        assert len(sequences) == 10
    
    @patch('profuse.data.dataloader.load_cafa5')
    def test_get_annotations(self, mock_load_cafa5, sample_dataset_path, mock_protein_dataset):
        """Test getting GO annotations."""
        mock_load_cafa5.return_value = mock_protein_dataset
        sample_dataset_path.mkdir(parents=True, exist_ok=True)
        
        dataloader = ProteinDataLoader(
            path=str(sample_dataset_path),
            format="cafa5",
            aspect="MFO"
        )
        
        dataloader.setup()
        
        annotations = dataloader.get_annotations()
        assert isinstance(annotations, dict)
        assert len(annotations) == 10
        
        # Test with specific aspect
        annotations = dataloader.get_annotations(aspect="MFO")
        assert isinstance(annotations, dict)
    
    @patch('profuse.data.dataloader.load_cafa5')
    def test_get_preferred_structures(self, mock_load_cafa5, sample_dataset_path, mock_protein_dataset):
        """Test getting preferred structures."""
        mock_load_cafa5.return_value = mock_protein_dataset
        sample_dataset_path.mkdir(parents=True, exist_ok=True)
        
        dataloader = ProteinDataLoader(
            path=str(sample_dataset_path),
            format="cafa5",
            aspect="MFO"
        )
        
        dataloader.setup()
        
        structures = dataloader.get_preferred_structures()
        assert isinstance(structures, dict)
    
    @patch('profuse.data.dataloader.load_cafa5')
    def test_get_protein_ids(self, mock_load_cafa5, sample_dataset_path, mock_protein_dataset):
        """Test getting all protein IDs."""
        mock_load_cafa5.return_value = mock_protein_dataset
        sample_dataset_path.mkdir(parents=True, exist_ok=True)
        
        dataloader = ProteinDataLoader(
            path=str(sample_dataset_path),
            format="cafa5",
            aspect="MFO"
        )
        
        dataloader.setup()
        
        protein_ids = dataloader.get_protein_ids()
        assert isinstance(protein_ids, list)
        assert len(protein_ids) == 10
    
    @patch('profuse.data.dataloader.load_cafa5')
    def test_get_total_proteins(self, mock_load_cafa5, sample_dataset_path, mock_protein_dataset):
        """Test getting total number of proteins."""
        mock_load_cafa5.return_value = mock_protein_dataset
        sample_dataset_path.mkdir(parents=True, exist_ok=True)
        
        dataloader = ProteinDataLoader(
            path=str(sample_dataset_path),
            format="cafa5",
            aspect="MFO"
        )
        
        dataloader.setup()
        
        total = dataloader.get_total_proteins()
        assert total == 10
    
    @patch('profuse.data.dataloader.load_cafa5')
    def test_get_number_of_go_terms(self, mock_load_cafa5, sample_dataset_path, mock_protein_dataset):
        """Test getting number of GO terms for a protein."""
        mock_load_cafa5.return_value = mock_protein_dataset
        sample_dataset_path.mkdir(parents=True, exist_ok=True)
        
        dataloader = ProteinDataLoader(
            path=str(sample_dataset_path),
            format="cafa5",
            aspect="MFO"
        )
        
        dataloader.setup()
        
        # Test with existing protein
        count = dataloader.get_number_of_go_terms("P00001")
        assert count == 2
        
        # Test with specific aspect
        count = dataloader.get_number_of_go_terms("P00001", aspect="MFO")
        assert count == 2
        
        # Test with non-existent protein
        count = dataloader.get_number_of_go_terms("NONEXISTENT")
        assert count is None
    
    def test_get_number_of_go_terms_invalid_aspect(self, sample_dataset_path):
        """Test getting number of GO terms with invalid aspect."""
        dataloader = ProteinDataLoader(
            path=str(sample_dataset_path),
            format="cafa5",
            aspect="MFO"
        )
        
        with pytest.raises(ValueError, match="Unsupported aspect"):
            dataloader.get_number_of_go_terms("P00001", aspect="INVALID")


class TestProteinDataLoaderIntegration:
    """Integration tests for ProteinDataLoader."""
    
    @pytest.fixture
    def sample_json_dataset(self, tmp_path):
        """Create a sample JSON dataset for integration testing."""
        dataset_path = tmp_path / "dataset.json"
        
        # Create sample data
        data = {
            "P00001": {
                "uid": "P00001",
                "sequence": "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
                "go_annotations": [
                    {"term_id": "GO:0003674", "aspect": "MFO", "evidence_code": "EXP"},
                    {"term_id": "GO:0008150", "aspect": "BPO", "evidence_code": "IDA"}
                ],
                "structures": [],
                "metadata": {"split": "train"}
            },
            "P00002": {
                "uid": "P00002",
                "sequence": "MKLIVTALAGALAGVLA",
                "go_annotations": [
                    {"term_id": "GO:0003674", "aspect": "MFO", "evidence_code": "EXP"}
                ],
                "structures": [],
                "metadata": {"split": "val"}
            }
        }
        
        with open(dataset_path, 'w') as f:
            json.dump(data, f)
        
        return dataset_path
    
    def test_full_integration_workflow(self, sample_json_dataset):
        """Test complete integration workflow."""
        dataloader = ProteinDataLoader(
            path=str(sample_json_dataset),
            format="json",
            aspect="MFO",
            dataset_type="sequence",
            batch_size=2,
            num_workers=0  # Use 0 for testing
        )
        
        # Setup
        dataloader.setup()
        
        # Test basic properties
        assert dataloader.get_total_proteins() == 2
        assert len(dataloader.get_protein_ids()) == 2
        
        # Test dataloaders
        train_loader = dataloader.train_dataloader()
        val_loader = dataloader.val_dataloader()
        
        assert train_loader is not None
        assert val_loader is not None
        
        # Test getting a batch
        train_batch = next(iter(train_loader))
        assert isinstance(train_batch, BatchProteinInput)
        assert len(train_batch.sequences) == 1  # Only one train sample
        assert train_batch.labels.shape[0] == 1
    
    def test_structure_dataset_integration(self, sample_json_dataset):
        """Test structure dataset integration."""
        # Add structure data to the JSON
        with open(sample_json_dataset, 'r') as f:
            data = json.load(f)
        
        data["P00001"]["structures"] = [
            {
                "source": "pdb",
                "structure_id": "1AKE_A",
                "chain": "A",
                "resolution": 2.0,
                "coverage": 0.95
            }
        ]
        
        with open(sample_json_dataset, 'w') as f:
            json.dump(data, f)
        
        dataloader = ProteinDataLoader(
            path=str(sample_json_dataset),
            format="json",
            aspect="MFO",
            dataset_type="structure",
            batch_size=2,
            num_workers=0
        )
        
        dataloader.setup()
        
        train_loader = dataloader.train_dataloader()
        train_batch = next(iter(train_loader))
        
        assert isinstance(train_batch, BatchProteinInput)
        assert len(train_batch.structures) == 1


if __name__ == "__main__":
    pytest.main([__file__])
