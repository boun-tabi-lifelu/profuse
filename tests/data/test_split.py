import pytest
import tempfile
import json
from pathlib import Path
from unittest.mock import patch, MagicMock
from profuse.data.split import (
    SplitType,
    BaseSplit,
    RandomSplit,
    TemporalSplit,
    SpeciesSplit,
    SequenceSimilaritySplit,
    StructuralSimilaritySplit
)
from profuse.schema.core import ProteinDataset, ProteinRecord, GOAnnotation, StructureInfo


class TestSplitType:
    """Test the SplitType enum."""
    
    def test_split_types(self):
        """Test all split types are defined."""
        assert SplitType.RANDOM.value == "random"
        assert SplitType.TEMPORAL.value == "temporal"
        assert SplitType.SPECIES.value == "species"
        assert SplitType.SEQUENCE_SIMILARITY.value == "sequence_similarity"
        assert SplitType.STRUCTURAL_SIMILARITY.value == "structural_similarity"


class TestBaseSplit:
    """Test the BaseSplit base class."""
    
    @pytest.fixture
    def sample_dataset(self, tmp_path):
        """Create a sample dataset for testing."""
        dataset = ProteinDataset()
        
        # Add protein records
        record1 = ProteinRecord(
            uid="P00533",
            sequence="MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
            go_annotations=[
                GOAnnotation(term_id="GO:0008152", aspect="BPO", evidence_code="EXP"),
                GOAnnotation(term_id="GO:0003674", aspect="MFO", evidence_code="IDA")
            ],
            structures=[
                StructureInfo(source="pdb", structure_id="1AKE_A", chain="A"),
                StructureInfo(source="afdb", structure_id="AF-P00533-F1")
            ],
            taxon_id="9606"
        )
        
        record2 = ProteinRecord(
            uid="P12345",
            sequence="MKLIVTALAGALAGVLA",
            go_annotations=[
                GOAnnotation(term_id="GO:0008150", aspect="BPO", evidence_code="EXP"),
                GOAnnotation(term_id="GO:0005622", aspect="CCO", evidence_code="IDA")
            ],
            structures=[
                StructureInfo(source="pdb", structure_id="2XYZ_B", chain="B")
            ],
            taxon_id="9606"
        )
        
        record3 = ProteinRecord(
            uid="Q98765",
            sequence="MKRANDOMSEQUENCE",
            go_annotations=[
                GOAnnotation(term_id="GO:0003674", aspect="MFO", evidence_code="IEA")
            ],
            taxon_id="10090"
        )
        
        dataset.add_record(record1)
        dataset.add_record(record2)
        dataset.add_record(record3)
        
        # Save dataset to temporary file
        dataset_path = tmp_path / "test_dataset.json"
        dataset.save(dataset_path)
        
        return dataset_path
    
    def test_base_split_initialization(self, sample_dataset):
        """Test BaseSplit initialization using a concrete implementation."""
        # Create a concrete implementation for testing
        class TestSplit(BaseSplit):
            def split(self):
                # Create dummy splits
                self.train_dataset = ProteinDataset()
                self.test_dataset = ProteinDataset()
                self.val_dataset = ProteinDataset()
                
                # Add some records
                self.train_dataset.add_record(ProteinRecord(uid="P00533"))
                self.test_dataset.add_record(ProteinRecord(uid="P12345"))
                self.val_dataset.add_record(ProteinRecord(uid="Q98765"))
        
        split = TestSplit(SplitType.RANDOM, sample_dataset)
        
        assert split.split_type == SplitType.RANDOM
        assert split.dataset_path == sample_dataset
        assert split.test_ratio == 0.1
        assert split.val_ratio == 0.1
        assert split.seed == 42
        assert split.dataset is not None
        assert split.train_dataset is None
        assert split.test_dataset is None
        assert split.val_dataset is None
    
    def test_base_split_custom_parameters(self, sample_dataset):
        """Test BaseSplit with custom parameters."""
        class TestSplit(BaseSplit):
            def split(self):
                pass
        
        output_path = Path("/tmp/custom/output/path")
        split = TestSplit(
            SplitType.RANDOM,
            sample_dataset,
            output_path=output_path,
            test_ratio=0.2,
            val_ratio=0.15,
            seed=123
        )
        
        assert split.output_path == output_path
        assert split.test_ratio == 0.2
        assert split.val_ratio == 0.15
        assert split.seed == 123
    
    def test_base_split_default_output_path(self, sample_dataset):
        """Test BaseSplit creates default output path."""
        class TestSplit(BaseSplit):
            def split(self):
                pass
        
        split = TestSplit(SplitType.RANDOM, sample_dataset)
        
        expected_path = sample_dataset.parent / "random_split"
        assert split.output_path == expected_path
        assert split.output_path.exists()
    
    def test_save_protein_ids(self, sample_dataset, tmp_path):
        """Test saving protein IDs."""
        # Create a concrete implementation for testing
        class TestSplit(BaseSplit):
            def split(self):
                # Create dummy splits
                self.train_dataset = ProteinDataset()
                self.test_datasets = {}
                self.val_dataset = ProteinDataset()
                
                # Add some records
                self.train_dataset.add_record(ProteinRecord(uid="P00533"))
                self.val_dataset.add_record(ProteinRecord(uid="Q98765"))
                self.test_datasets["test"] = ProteinDataset()
                self.test_datasets["test"].add_record(ProteinRecord(uid="P12345"))
        
        split = TestSplit(SplitType.RANDOM, sample_dataset, output_path=tmp_path)
        split.split()
        split.save(protein_ids=True, annotations=False, sequences=False)
        
        # Check files were created
        train_file = tmp_path / "train.txt"
        test_file = tmp_path / "test.txt"
        val_file = tmp_path / "val.txt"
        
        assert train_file.exists()
        assert test_file.exists()
        assert val_file.exists()
        
        # Check content
        assert train_file.read_text().strip() == "P00533"
        assert test_file.read_text().strip() == "P12345"
        assert val_file.read_text().strip() == "Q98765"
    
    def test_save_annotations_json(self, sample_dataset, tmp_path):
        """Test saving annotations in JSON format."""
        class TestSplit(BaseSplit):
            def split(self):
                self.train_dataset = ProteinDataset()
                self.test_dataset = ProteinDataset()
                self.val_dataset = ProteinDataset()
                
                # Add records with annotations
                record = ProteinRecord(
                    uid="P00533",
                    go_annotations=[GOAnnotation(term_id="GO:0008152", aspect="BPO")]
                )
                self.train_dataset.add_record(record)
        
        split = TestSplit(SplitType.RANDOM, sample_dataset, output_path=tmp_path)
        split.split()
        split.save(protein_ids=False, annotations=True, annotation_format="json", sequences=False)
        
        # Check JSON file was created
        train_json = tmp_path / "train.json"
        assert train_json.exists()
        
        # Check content
        with open(train_json) as f:
            data = json.load(f)
            assert "P00533" in data
            assert len(data["P00533"]["go_annotations"]) == 1
    
    def test_save_sequences(self, sample_dataset, tmp_path):
        """Test saving sequences as FASTA."""
        class TestSplit(BaseSplit):
            def split(self):
                self.train_dataset = ProteinDataset()
                self.test_dataset = ProteinDataset()
                self.val_dataset = ProteinDataset()
                
                # Add records with sequences
                record = ProteinRecord(
                    uid="P00533",
                    sequence="MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG"
                )
                self.train_dataset.add_record(record)
        
        split = TestSplit(SplitType.RANDOM, sample_dataset, output_path=tmp_path)
        split.split()
        split.save(protein_ids=False, annotations=False, sequences=True)
        
        # Check FASTA file was created
        train_fasta = tmp_path / "train.fasta"
        assert train_fasta.exists()
        
        # Check content
        content = train_fasta.read_text().replace("\n", "") # Flatten FASTA lines to match full sequence as a single string
        assert ">P00533" in content
        assert "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG" in content
    
    def test_save_invalid_annotation_format(self, sample_dataset, tmp_path):
        """Test that invalid annotation format raises ValueError."""
        class TestSplit(BaseSplit):
            def split(self):
                self.train_dataset = ProteinDataset()
                self.test_dataset = ProteinDataset()
                self.val_dataset = ProteinDataset()
        
        split = TestSplit(SplitType.RANDOM, sample_dataset, output_path=tmp_path)
        split.split()
        
        with pytest.raises(ValueError, match="Unsupported annotation format"):
            split.save(protein_ids=False, annotations=True, annotation_format="invalid", sequences=False)


class TestRandomSplit:
    """Test the RandomSplit class."""
    
    @pytest.fixture
    def sample_dataset(self, tmp_path):
        """Create a sample dataset for testing."""
        dataset = ProteinDataset()
        
        # Add protein records
        for i in range(100):
            record = ProteinRecord(
                uid=f"P{i:05d}",
                sequence=f"SEQUENCE{i}",
                go_annotations=[GOAnnotation(term_id="GO:0008152", aspect="BPO")]
            )
            dataset.add_record(record)
        
        # Save dataset to temporary file
        dataset_path = tmp_path / "test_dataset.json"
        dataset.save(dataset_path)
        
        return dataset_path
    
    def test_random_split_initialization(self, sample_dataset):
        """Test RandomSplit initialization."""
        split = RandomSplit(sample_dataset)
        
        assert split.split_type == SplitType.RANDOM
        assert split.dataset_path == sample_dataset
        assert split.test_ratio == 0.1
        assert split.val_ratio == 0.1
        assert split.seed == 42
    
    def test_random_split_not_implemented(self, sample_dataset):
        """Test that RandomSplit.split() raises NotImplementedError."""
        split = RandomSplit(sample_dataset)
        
        with pytest.raises(NotImplementedError, match="Random split is not implemented yet"):
            split.split()


class TestTemporalSplit:
    """Test the TemporalSplit class."""
    
    @pytest.fixture
    def sample_datasets(self, tmp_path):
        """Create sample datasets for testing."""
        # Create first dataset (older)
        dataset1 = ProteinDataset()
        for i in range(50):
            record = ProteinRecord(
                uid=f"P{i:05d}",
                sequence=f"SEQUENCE{i}",
                go_annotations=[GOAnnotation(term_id="GO:0008152", aspect="BPO")]
            )
            dataset1.add_record(record)
        
        # Create second dataset (newer)
        dataset2 = ProteinDataset()
        for i in range(50, 100):
            record = ProteinRecord(
                uid=f"P{i:05d}",
                sequence=f"SEQUENCE{i}",
                go_annotations=[GOAnnotation(term_id="GO:0008152", aspect="BPO")]
            )
            dataset2.add_record(record)
        
        # Save datasets
        dataset1_path = tmp_path / "dataset1.json"
        dataset2_path = tmp_path / "dataset2.json"
        dataset1.save(dataset1_path)
        dataset2.save(dataset2_path)
        
        return dataset1_path, dataset2_path
    
    def test_temporal_split_initialization(self, sample_datasets):
        """Test TemporalSplit initialization."""
        dataset1_path, dataset2_path = sample_datasets
        split = TemporalSplit(dataset1_path, dataset2_path)
        
        assert split.split_type == SplitType.TEMPORAL
        assert split.dataset_path == dataset1_path
        assert split.dataset_2 is not None
        assert len(split.dataset.records) == 50
        assert len(split.dataset_2.records) == 50
    
    def test_temporal_split_not_implemented(self, sample_datasets):
        """Test that TemporalSplit.split() raises NotImplementedError."""
        dataset1_path, dataset2_path = sample_datasets
        split = TemporalSplit(dataset1_path, dataset2_path)
        
        with pytest.raises(NotImplementedError, match="Temporal split is not implemented yet"):
            split.split()


class TestSpeciesSplit:
    """Test the SpeciesSplit class."""
    
    @pytest.fixture
    def sample_dataset(self, tmp_path):
        """Create a sample dataset with different species."""
        dataset = ProteinDataset()
        
        # Human proteins
        for i in range(30):
            record = ProteinRecord(
                uid=f"P{i:05d}",
                sequence=f"SEQUENCE{i}",
                taxon_id="9606",  # Human
                go_annotations=[GOAnnotation(term_id="GO:0008152", aspect="BPO")]
            )
            dataset.add_record(record)
        
        # Mouse proteins
        for i in range(30, 60):
            record = ProteinRecord(
                uid=f"P{i:05d}",
                sequence=f"SEQUENCE{i}",
                taxon_id="10090",  # Mouse
                go_annotations=[GOAnnotation(term_id="GO:0008152", aspect="BPO")]
            )
            dataset.add_record(record)
        
        # Rat proteins
        for i in range(60, 90):
            record = ProteinRecord(
                uid=f"P{i:05d}",
                sequence=f"SEQUENCE{i}",
                taxon_id="10116",  # Rat
                go_annotations=[GOAnnotation(term_id="GO:0008152", aspect="BPO")]
            )
            dataset.add_record(record)
        
        # Save dataset
        dataset_path = tmp_path / "test_dataset.json"
        dataset.save(dataset_path)
        
        return dataset_path
    
    def test_species_split_initialization(self, sample_dataset):
        """Test SpeciesSplit initialization."""
        split = SpeciesSplit("9606", sample_dataset)  # Human
        
        assert split.split_type == SplitType.SPECIES
        assert split.species == "9606"
        assert split.test_species is None
        assert len(split.dataset.records) == 90
    
    def test_species_split_with_test_species_string(self, sample_dataset):
        """Test SpeciesSplit with test_species as string."""
        split = SpeciesSplit("9606", sample_dataset, test_species="10090")  # Human train, Mouse test
        
        assert split.species == "9606"
        assert split.test_species == "10090"
    
    def test_species_split_with_test_species_list(self, sample_dataset):
        """Test SpeciesSplit with test_species as list."""
        split = SpeciesSplit("9606", sample_dataset, test_species=["10090", "10116"])  # Human train, Mouse/Rat test
        
        assert split.species == "9606"
        assert split.test_species == ["10090", "10116"]
    
    def test_species_split_invalid_test_species_type(self, sample_dataset):
        """Test SpeciesSplit with invalid test_species type."""
        with pytest.raises(ValueError, match="Test species must be a string or a list"):
            SpeciesSplit("9606", sample_dataset, test_species=123)
    
    def test_species_split_not_implemented(self, sample_dataset):
        """Test that SpeciesSplit.split() raises NotImplementedError."""
        split = SpeciesSplit("9606", sample_dataset, test_species="10090")
        
        with pytest.raises(NotImplementedError, match="Species split is not implemented yet"):
            split.split()


class TestSequenceSimilaritySplit:
    """Test the SequenceSimilaritySplit class."""
    
    @pytest.fixture
    def sample_dataset(self, tmp_path):
        """Create a sample dataset for testing."""
        dataset = ProteinDataset()
        
        # Add proteins with different sequences
        sequences = [
            "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
            "MKLIVTALAGALAGVLA",
            "MKLIVTALAGALAGVLA",
            "MKLIVTALAGALAGVLA",
            "MKRANDOMSEQUENCE",
            "MKRANDOMSEQUENCE",
            "MKRANDOMSEQUENCE",
            "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",  # Duplicate
            "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",  # Duplicate
            "COMPLETELYDIFFERENTSEQUENCE",
            "COMPLETELYDIFFERENTSEQUENCE",
            "COMPLETELYDIFFERENTSEQUENCE",
            "ANOTHERRANDOMSEQUENCE"
            "ANOTHERRANDOMSEQUENCE"
            "ANOTHERRANDOMSEQUENCE"
            "ANXYZOTHER2XYAAAZ"
            "ANXYZOTHER2XYAAAZ"
            "ANXYZOTHER2XYAAAZ"
            "ANXYZOTHER2XYAAAZ"
        ]
        
        for i, seq in enumerate(sequences):
            record = ProteinRecord(
                uid=f"P{i:05d}",
                sequence=seq,
                go_annotations=[GOAnnotation(term_id="GO:0008152", aspect="BPO")]
            )
            dataset.add_record(record)
        
        # Save dataset
        dataset_path = tmp_path / "test_dataset.json"
        dataset.save(dataset_path)
        
        return dataset_path
    
    def test_sequence_similarity_split_initialization(self, sample_dataset):
        """Test SequenceSimilaritySplit initialization."""
        thresholds = [0.3, 0.5, 0.7]
        split = SequenceSimilaritySplit(thresholds, sample_dataset)
        
        assert split.split_type == SplitType.SEQUENCE_SIMILARITY
        assert split.thresholds == thresholds
        assert len(split.dataset.records) == 13
    
    @patch('profuse.data.split.cdhit_wrapper')
    @patch('profuse.data.split.filter_by_similarity')
    def test_sequence_similarity_split_success(self, mock_filter, mock_cdhit, sample_dataset, tmp_path):
        """Test successful sequence similarity split."""
        # Mock cdhit_wrapper
        mock_cdhit.return_value = (
            {
                "P00000": 0, "P00001": 0, "P00002": 0, "P00003": 0, "P00004": 0,
                "P00005": 1, "P00006": 1, "P00007": 1, "P00008": 1, "P00009": 1,
                "P00010": 2, "P00011": 2, "P00012": 2, "P00013": 2, "P00014": 2,
            },
            {
                0: ["P00000", "P00001", "P00002", "P00003", "P00004"],
                1: ["P00005", "P00006", "P00007", "P00008", "P00009"],
                2: ["P00010", "P00011", "P00012", "P00013", "P00014"]
            }
        )
        
        mock_filter.return_value = ["P00000", "P00001", "P00002", "P00003", "P00004"]

       
        thresholds = [0.3, 0.5]
        split = SequenceSimilaritySplit(
            thresholds,
            sample_dataset,
            output_path=tmp_path,
            test_ratio=0.3,
            val_ratio=0.3
        )
        
        split.split()
        
        assert split.train_dataset is not None
        assert split.val_dataset is not None
        assert split.test_datasets is not None
        assert len(split.test_datasets) == 2
        
        assert "test_<0.3" in split.test_datasets
        assert "test_<0.5" in split.test_datasets
        
        mock_cdhit.assert_called_once()
        assert mock_filter.call_count == 2
    
    @patch('profuse.data.split.cdhit_wrapper')
    @patch('profuse.data.split.filter_by_similarity')
    def test_sequence_similarity_split_save(self, mock_filter, mock_cdhit, sample_dataset, tmp_path):
        """Test that split_and_save works correctly."""
        mock_cdhit.return_value = (
            {
                "P00000": 0, "P00001": 0, "P00002": 0, "P00003": 0, "P00004": 0,
                "P00005": 1, "P00006": 1, "P00007": 1, "P00008": 1, "P00009": 1,
                "P00010": 2, "P00011": 2, "P00012": 2, "P00013": 2, "P00014": 2,
            },
            {
                0: ["P00000", "P00001", "P00002", "P00003", "P00004"],
                1: ["P00005", "P00006", "P00007", "P00008", "P00009"],
                2: ["P00010", "P00011", "P00012", "P00013", "P00014"]
            }
        )
        
        mock_filter.return_value = ["P00000", "P00001", "P00002", "P00003", "P00004"]
        
        thresholds = [0.3]
        split = SequenceSimilaritySplit(thresholds, sample_dataset, output_path=tmp_path, test_ratio=0.3, val_ratio=0.3)
        
        split.split_and_save(protein_ids=True, annotations=False, sequences=False)
        
        # Check files were created
        train_file = tmp_path / "train.txt"
        test_file = tmp_path / "test_<0.3.txt"
        val_file = tmp_path / "val.txt"
        
        assert train_file.exists()
        assert test_file.exists()
        assert val_file.exists()


class TestStructuralSimilaritySplit:
    """Test the StructuralSimilaritySplit class."""
    
    @pytest.fixture
    def sample_dataset(self, tmp_path):
        """Create a sample dataset for testing."""
        dataset = ProteinDataset()
        
        # Add proteins with structures
        for i in range(10):
            record = ProteinRecord(
                uid=f"P{i:05d}",
                sequence=f"SEQUENCE{i}",
                structures=[StructureInfo(source="pdb", structure_id=f"1ABC_{chr(65+i)}")]
            )
            dataset.add_record(record)
        
        # Save dataset
        dataset_path = tmp_path / "test_dataset.json"
        dataset.save(dataset_path)
        
        return dataset_path
    
    def test_structural_similarity_split_initialization(self, sample_dataset):
        """Test StructuralSimilaritySplit initialization."""
        thresholds = [0.3, 0.5, 0.7]
        split = StructuralSimilaritySplit(thresholds, sample_dataset)
        
        assert split.split_type == SplitType.STRUCTURAL_SIMILARITY
        assert split.thresholds == thresholds
        assert len(split.dataset.records) == 10
    
    def test_structural_similarity_split_not_implemented(self, sample_dataset):
        """Test that StructuralSimilaritySplit.split() raises NotImplementedError."""
        thresholds = [0.3, 0.5]
        split = StructuralSimilaritySplit(thresholds, sample_dataset)
        
        with pytest.raises(NotImplementedError, match="Structural similarity split is not implemented yet"):
            split.split()


class TestEdgeCases:
    """Test edge cases and error conditions."""
    
    def test_empty_dataset_split(self, tmp_path):
        """Test splitting an empty dataset."""
        # Create empty dataset
        dataset = ProteinDataset()
        dataset_path = tmp_path / "empty_dataset.json"
        dataset.save(dataset_path)
        
        split = RandomSplit(dataset_path)
        
        # Should not raise error during initialization
        assert split.dataset is not None
        assert len(split.dataset.records) == 0
    
    def test_single_protein_dataset(self, tmp_path):
        """Test splitting a dataset with only one protein."""
        dataset = ProteinDataset()
        record = ProteinRecord(
            uid="P00533",
            sequence="MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG"
        )
        dataset.add_record(record)
        
        dataset_path = tmp_path / "single_protein_dataset.json"
        dataset.save(dataset_path)
        
        split = RandomSplit(dataset_path)
        
        # Should not raise error during initialization
        assert split.dataset is not None
        assert len(split.dataset.records) == 1
    
    def test_invalid_ratios(self, tmp_path):
        """Test that invalid ratios are handled correctly."""
        dataset = ProteinDataset()
        record = ProteinRecord(uid="P00533")
        dataset.add_record(record)
        
        dataset_path = tmp_path / "test_dataset.json"
        dataset.save(dataset_path)
        
        # Test with ratios that sum to more than 1.0
        split = RandomSplit(dataset_path, test_ratio=0.6, val_ratio=0.5)
        
        # Should not raise error during initialization
        assert split.test_ratio == 0.6
        assert split.val_ratio == 0.5 
