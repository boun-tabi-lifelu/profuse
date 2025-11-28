import pytest
import tempfile
from typing import List, cast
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
from profuse.data.dataset import OntologyAspect, ProteinDataset, ProteinRecord, GOAnnotation, StructureInfo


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
                GOAnnotation(term_id="GO:0008152", aspect="BPO", evidence_code=["EXP"]),
                GOAnnotation(term_id="GO:0003674", aspect="MFO", evidence_code=["IDA"])
            ],
            structures={
                "pdb:1AKE_A:A": StructureInfo(source="pdb", structure_id="1AKE_A", chain="A"),
                "afdb:AF-P00533-F1": StructureInfo(source="afdb", structure_id="AF-P00533-F1")
            },
            taxon_id="9606"
        )
        
        record2 = ProteinRecord(
            uid="P12345",
            sequence="MKLIVTALAGALAGVLA",
            go_annotations=[
                GOAnnotation(term_id="GO:0008150", aspect="BPO", evidence_code=["EXP"]),
                GOAnnotation(term_id="GO:0005622", aspect="CCO", evidence_code=["IDA"])
            ],
            structures={
                "pdb:2XYZ_B:B": StructureInfo(source="pdb", structure_id="2XYZ_B", chain="B")
            },
            taxon_id="9606"
        )
        
        record3 = ProteinRecord(
            uid="Q98765",
            sequence="MKRANDOMSEQUENCE",
            go_annotations=[
                GOAnnotation(term_id="GO:0003674", aspect="MFO", evidence_code=["IEA"])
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
                self.val_dataset = ProteinDataset()
                self.test_datasets = {"test": ProteinDataset()}

                # Add some records
                self.train_dataset.add_record(ProteinRecord(uid="P00533"))
                self.val_dataset.add_record(ProteinRecord(uid="Q98765"))
                self.test_datasets["test"].add_record(ProteinRecord(uid="P12345"))

        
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
                self.test_dataset = ProteinDataset()
                self.val_dataset = ProteinDataset()
                
                # Add some records
                self.train_dataset.add_record(ProteinRecord(uid="P00533"))
                self.val_dataset.add_record(ProteinRecord(uid="Q98765"))
                self.test_dataset.add_record(ProteinRecord(uid="P12345"))
        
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
                self.val_dataset = ProteinDataset()
                self.test_dataset = ProteinDataset()

                # Add records with annotations
                record = ProteinRecord(
                    uid="P00533",
                    go_annotations=[GOAnnotation(term_id="GO:0008152", aspect="BPO", evidence_code=["EXP"])]
                )
                self.train_dataset.add_record(record)
        
        split = TestSplit(SplitType.RANDOM, sample_dataset, output_path=tmp_path)
        split.split()
        split.save(protein_ids=False, annotations=True, annotation_format="json", sequences=False)
        
        # Check JSON file was created
        train_json = tmp_path / "train_annotations.json"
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
        train_fasta = tmp_path / "train_sequences.fasta"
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
                go_annotations=[GOAnnotation(term_id="GO:0008152", aspect="BPO", evidence_code=["EXP"])]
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
    """Extensive unit-tests for the TemporalSplit implementation."""

    OLD_TERM = "GO:0000001"          # present in both releases
    NEW_TERM = "GO:0000002"          # appears first in release-2
    ASPECT   = "BPO"

    # Two aspects so we can create an LK example
    TERM_MFO_OLD = "GO:0100001"   # EXP at t0 in MFO
    TERM_BPO_NEW = "GO:0200002"   # gains EXP at t1 in BPO
    ASPECT_MFO   = "MFO"
    ASPECT_BPO   = "BPO"


    @staticmethod
    def make_rec(pid: str, terms: List[str]) -> ProteinRecord:
        """Return a ProteinRecord with the given GO terms (all EXP)."""
        return ProteinRecord(
            uid         = pid,
            sequence    = f"SEQ_{pid}",
            go_annotations=[
                GOAnnotation(term_id=t, aspect=TestTemporalSplit.ASPECT, evidence_code=["EXP"])
                for t in terms
            ],
        )

    @staticmethod
    def make_rec_mult(pid: str,
                      anns: List[tuple[str, str]]) -> ProteinRecord:
        """
        Build a ProteinRecord with arbitrary (term, aspect) EXP annotations.
        """
        return ProteinRecord(
            uid        = pid,
            sequence   = f"SEQ_{pid}",
            go_annotations=[
                GOAnnotation(term_id=tid,
                             aspect=cast(OntologyAspect, asp),
                             evidence_code=["EXP"])
                for tid, asp in anns
            ],
        )

    @pytest.fixture
    def two_releases(self, tmp_path: Path):
        """
        Build two miniature releases with three protein classes

            unchanged   : A1, A2   (same EXP term set in both releases)
            incremental : I1, I2   (gain NEW_TERM at t1)
            brand-new   : N1, N2   (only appear at t1 with EXP term)
        """
        old_ds = ProteinDataset()
        new_ds = ProteinDataset()

        # unchanged
        for pid in ("A1", "A2"):
            old_ds.add_record(TestTemporalSplit.make_rec(pid, [TestTemporalSplit.OLD_TERM]))
            new_ds.add_record(TestTemporalSplit.make_rec(pid, [TestTemporalSplit.OLD_TERM]))

        # incremental  (I-proteins)
        for pid in ("I1", "I2"):
            old_ds.add_record(TestTemporalSplit.make_rec(pid, [TestTemporalSplit.OLD_TERM]))
            new_ds.add_record(TestTemporalSplit.make_rec(pid, [TestTemporalSplit.OLD_TERM, TestTemporalSplit.NEW_TERM]))   # gains EXP term

        # brand-new   (N-proteins)
        for pid in ("N1", "N2"):
            new_ds.add_record(TestTemporalSplit.make_rec(pid, [TestTemporalSplit.NEW_TERM]))             # EXP term at t1

        p_old = tmp_path / "old.json"
        p_new = tmp_path / "new.json"
        old_ds.save(p_old)
        new_ds.save(p_new)
        return p_old, p_new
    
    @pytest.fixture
    def lk_releases(self, tmp_path: Path):
        """
        old:  L1 has EXP only in *MFO*
        new:  L1 keeps MFO term + gains EXP in *BPO*   → LK for BPO
        """
        old_ds = ProteinDataset()
        new_ds = ProteinDataset()

        # one limited-knowledge protein
        old_ds.add_record(
            self.make_rec_mult("L1",
                               [(self.TERM_MFO_OLD, self.ASPECT_MFO)])
        )
        new_ds.add_record(
            self.make_rec_mult("L1",
                               [(self.TERM_MFO_OLD, self.ASPECT_MFO),
                                (self.TERM_BPO_NEW, self.ASPECT_BPO)])
        )

        p_old = tmp_path / "old_lk.json"
        p_new = tmp_path / "new_lk.json"
        old_ds.save(p_old)
        new_ds.save(p_new)
        return p_old, p_new

    def test_init(self, two_releases):
        """Test that TemporalSplit loads datasets correctly and classifies protein counts as expected."""

        p_old, p_new = two_releases
        ts = TemporalSplit(p_old, p_new)

        assert ts.split_type == SplitType.TEMPORAL
        assert len(ts.dataset.records)   == 4   # A1,A2,I1,I2
        assert len(ts.dataset_2.records) == 6   # +N1,N2
    
    # TODO: fix this test. it is not working.
    def test_split_logic(self, two_releases):
        """Test correct split behavior: sizes, disjoint splits, and annotation trimming for incremental proteins."""

        p_old, p_new = two_releases
        ts = TemporalSplit(p_old, p_new, val_ratio=0.50, seed=0)
        ts.split()

        # Test basic sizes and splits exist
        assert len(ts.train_dataset.records) == 2        # A1, A2
        assert len(ts.val_dataset.records) == 2          # I1, I2
        assert len(ts.test_dataset.records) == 2         # N1, N2

        # Test disjointness
        train_ids = set(ts.train_dataset.get_protein_ids())
        val_ids = set(ts.val_dataset.get_protein_ids())
        test_ids = set(ts.test_dataset.get_protein_ids())
        assert train_ids.isdisjoint(val_ids | test_ids)
        assert val_ids.isdisjoint(test_ids)

        # Test that test proteins are the new ones (N1, N2)
        assert test_ids == {"N1", "N2"}
        
        # Test that incremental proteins (I1, I2) are in validation, not test
        assert "I1" in val_ids
        assert "I2" in val_ids
        assert "I1" not in test_ids
        assert "I2" not in test_ids

    def test_repeatability(self, two_releases):
        """Test that TemporalSplit produces deterministic splits given the same seed and validation ratio."""
        p_old, p_new = two_releases
        ts1 = TemporalSplit(p_old, p_new, val_ratio=0.3, seed=123)
        ts2 = TemporalSplit(p_old, p_new, val_ratio=0.3, seed=123)
        ts1.split(); ts2.split()

        assert sorted(ts1.train_dataset.get_protein_ids()) == \
               sorted(ts2.train_dataset.get_protein_ids())
        assert sorted(ts1.val_dataset.get_protein_ids())   == \
               sorted(ts2.val_dataset.get_protein_ids())

    def test_lk_assignment(self, lk_releases):
        """
        Ensure LK protein is classified correctly in the test dataset
        and has the correct metadata.
        """
        p_old, p_new = lk_releases
        ts = TemporalSplit(p_old, p_new, val_ratio=0.0, seed=1)  # no val split needed
        ts.split()

        # Test that L1 is in the test dataset
        assert "L1" in ts.test_dataset.get_protein_ids()
        
        # Test that L1 has the correct metadata
        l1_rec = ts.test_dataset.records["L1"]
        split_meta = l1_rec.metadata.get("splits", {}).get("temporal", {})
        
        # Check that it's marked as LK for BPO aspect
        assert split_meta.get("is_lk") is True
        assert "BPO" in split_meta.get("lk_aspects", [])
        
        # Test that only one protein is in test
        assert len(ts.test_dataset.records) == 1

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
                go_annotations=[GOAnnotation(term_id="GO:0008152", aspect="BPO", evidence_code=["EXP"])]
            )
            dataset.add_record(record)
        
        # Mouse proteins
        for i in range(30, 60):
            record = ProteinRecord(
                uid=f"P{i:05d}",
                sequence=f"SEQUENCE{i}",
                taxon_id="10090",  # Mouse
                go_annotations=[GOAnnotation(term_id="GO:0008152", aspect="BPO", evidence_code=["EXP"])]
            )
            dataset.add_record(record)
        
        # Rat proteins
        for i in range(60, 90):
            record = ProteinRecord(
                uid=f"P{i:05d}",
                sequence=f"SEQUENCE{i}",
                taxon_id="10116",  # Rat
                go_annotations=[GOAnnotation(term_id="GO:0008152", aspect="BPO", evidence_code=["EXP"])]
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
                go_annotations=[GOAnnotation(term_id="GO:0008152", aspect="BPO", evidence_code=["EXP"])]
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
        assert split.test_dataset is not None
        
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
        test_file = tmp_path / "test.txt"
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
                structures={f"pdb:1ABC_{chr(65+i)}": StructureInfo(source="pdb", structure_id=f"1ABC_{chr(65+i)}")}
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


class TestThreeWayTemporalSplit:
    """Test the ThreeWayTemporalSplit class."""
    
    @pytest.fixture
    def three_releases(self, tmp_path):
        """Create three miniature releases for testing."""
        # Create three datasets representing t0, t1, t2
        ds_t0 = ProteinDataset()
        ds_t1 = ProteinDataset()
        ds_t2 = ProteinDataset()
        
        # t0: base proteins with old annotations
        record_t0 = ProteinRecord(
            uid="P00001",
            sequence="SEQUENCE1",
            go_annotations=[GOAnnotation(term_id="GO:0000001", aspect="BPO", evidence_code=["EXP"])]
        )
        ds_t0.add_record(record_t0)
        
        # t1: same protein with additional annotation
        record_t1 = ProteinRecord(
            uid="P00001",
            sequence="SEQUENCE1",
            go_annotations=[
                GOAnnotation(term_id="GO:0000001", aspect="BPO", evidence_code=["EXP"]),
                GOAnnotation(term_id="GO:0000002", aspect="BPO", evidence_code=["EXP"])
            ]
        )
        ds_t1.add_record(record_t1)
        
        # t2: new protein appears
        ds_t2.add_record(record_t1)
        record_t2 = ProteinRecord(
            uid="P00002",
            sequence="SEQUENCE2",
            go_annotations=[GOAnnotation(term_id="GO:0000003", aspect="BPO", evidence_code=["EXP"])]
        )
        ds_t2.add_record(record_t2)
        
        # Save datasets
        path_t0 = tmp_path / "t0.json"
        path_t1 = tmp_path / "t1.json"
        path_t2 = tmp_path / "t2.json"
        
        ds_t0.save(path_t0)
        ds_t1.save(path_t1)
        ds_t2.save(path_t2)
        
        return path_t0, path_t1, path_t2
    
    def test_three_way_split_initialization(self, three_releases):
        """Test ThreeWayTemporalSplit initialization."""
        from profuse.data.split import ThreeWayTemporalSplit
        
        path_t0, path_t1, path_t2 = three_releases
        split = ThreeWayTemporalSplit(str(path_t0), str(path_t1), str(path_t2))
        
        assert split.split_type == SplitType.TEMPORAL
        assert len(split.dataset.records) == 1  # t0
        assert len(split.dataset_2.records) == 1  # t1
        assert len(split.dataset_3.records) == 2  # t2
        
    def test_three_way_split_execution(self, three_releases):
        """Test that ThreeWayTemporalSplit.split() executes successfully."""
        from profuse.data.split import ThreeWayTemporalSplit
        
        path_t0, path_t1, path_t2 = three_releases
        split = ThreeWayTemporalSplit(str(path_t0), str(path_t1), str(path_t2))
        
        # Should execute without error
        split.split()
        
        # Should have populated datasets
        assert split.train_dataset is not None
        assert split.val_dataset is not None
        assert split.test_dataset is not None


class TestBaseSplitHelperMethods:
    """Test BaseSplit helper methods directly."""
    
    @pytest.fixture
    def sample_dataset(self, tmp_path):
        """Create a simple dataset for testing helper methods."""
        dataset = ProteinDataset()
        record = ProteinRecord(uid="P00001", sequence="TEST")
        dataset.add_record(record)
        
        dataset_path = tmp_path / "test_dataset.json"
        dataset.save(dataset_path)
        return dataset_path
    
    def test_ensure_metadata(self, sample_dataset):
        """Test _ensure_metadata method."""
        class TestSplit(BaseSplit):
            def split(self):
                pass
        
        split = TestSplit(SplitType.RANDOM, sample_dataset)
        record = ProteinRecord(uid="test")
        
        # Test with empty metadata
        metadata = split._ensure_metadata(record)
        assert isinstance(metadata, dict)
        assert record.metadata == metadata
        
        # Test with existing metadata
        record.metadata = {"existing": "data"}
        metadata = split._ensure_metadata(record)
        assert metadata["existing"] == "data"
    
    def test_get_split_meta(self, sample_dataset):
        """Test _get_split_meta method."""
        class TestSplit(BaseSplit):
            def split(self):
                pass
        
        split = TestSplit(SplitType.RANDOM, sample_dataset)
        record = ProteinRecord(uid="test")
        
        # Get split metadata (should create structure)
        split_meta = split._get_split_meta(record)
        assert isinstance(split_meta, dict)
        assert "splits" in record.metadata
        assert "random" in record.metadata["splits"]
        assert record.metadata["splits"]["random"] == split_meta
    
    def test_mark_split(self, sample_dataset):
        """Test _mark_split method."""
        class TestSplit(BaseSplit):
            def split(self):
                pass
        
        split = TestSplit(SplitType.RANDOM, sample_dataset)
        dataset = ProteinDataset()
        record = ProteinRecord(uid="test")
        dataset.add_record(record)
        
        # Mark as train
        split._mark_split(dataset, "train")
        
        assert "splits" in record.metadata
        assert "random" in record.metadata["splits"]
        assert record.metadata["splits"]["random"]["split"] == "train"


class TestSaveFormatVariations:
    """Test different save formats beyond JSON."""
    
    @pytest.fixture
    def sample_split(self, tmp_path):
        """Create a split with test data."""
        # Create sample dataset
        dataset = ProteinDataset()
        record = ProteinRecord(
            uid="P00001",
            sequence="MKTVRQERLK",
            go_annotations=[GOAnnotation(term_id="GO:0008152", aspect="BPO", evidence_code=["EXP"])]
        )
        dataset.add_record(record)
        
        dataset_path = tmp_path / "test_dataset.json"
        dataset.save(dataset_path)
        
        # Create split
        class TestSplit(BaseSplit):
            def split(self):
                self.train_dataset = ProteinDataset()
                self.val_dataset = ProteinDataset() 
                self.test_dataset = ProteinDataset()
                
                self.train_dataset.add_record(ProteinRecord(
                    uid="P00001",
                    sequence="MKTVRQERLK",
                    go_annotations=[GOAnnotation(term_id="GO:0008152", aspect="BPO", evidence_code=["EXP"])]
                ))
        
        split = TestSplit(SplitType.RANDOM, dataset_path, output_path=tmp_path)
        split.split()
        return split
    
    @patch('profuse.data.split.write_cafa5')
    def test_save_cafa5_format(self, mock_write_cafa5, sample_split, tmp_path):
        """Test saving annotations in CAFA5 format."""
        sample_split.save(protein_ids=False, annotations=True, annotation_format="cafa5", sequences=False)
        
        # Check that CAFA5 writer was called
        mock_write_cafa5.assert_called()
    
    @patch('profuse.data.split.write_pdbch') 
    def test_save_pdbch_format(self, mock_write_pdbch, sample_split, tmp_path):
        """Test saving annotations in PDBCH format."""
        sample_split.save(protein_ids=False, annotations=True, annotation_format="pdbch", sequences=False)
        
        # Check that PDBCH writer was called
        mock_write_pdbch.assert_called()


class TestTemporalSplitInternalMethods:
    """Test TemporalSplit internal methods directly."""
    
    def test_exp_terms_by_aspect(self):
        """Test _exp_terms_by_aspect method."""
        # Create test dataset with mixed evidence codes
        dataset = ProteinDataset()
        record = ProteinRecord(
            uid="P00001",
            go_annotations=[
                GOAnnotation(term_id="GO:0001", aspect="BPO", evidence_code=["EXP"]),  # Should be included
                GOAnnotation(term_id="GO:0002", aspect="MFO", evidence_code=["IEA"]),  # Should be excluded
                GOAnnotation(term_id="GO:0003", aspect="BPO", evidence_code=["TAS"]),  # Should be included
                GOAnnotation(term_id="GO:0004", aspect="CCO", evidence_code=["EXP"]),  # Should be included
            ]
        )
        dataset.add_record(record)
        
        # Create TemporalSplit to test method
        ts = TemporalSplit.__new__(TemporalSplit)  # Create without calling __init__
        
        result = ts._exp_terms_by_aspect(dataset.records)
        
        assert "P00001" in result
        assert "BPO" in result["P00001"]
        assert "MFO" in result["P00001"]
        assert "CCO" in result["P00001"]
        
        # Check that only EXP evidence codes are included
        assert "GO:0001" in result["P00001"]["BPO"]
        assert "GO:0002" not in result["P00001"]["MFO"]  # IEA excluded
        assert "GO:0003" in result["P00001"]["BPO"]
        assert "GO:0004" in result["P00001"]["CCO"]


class TestSequenceSimilarityEdgeCases:
    """Test edge cases for SequenceSimilaritySplit."""
    
    @pytest.fixture
    def small_dataset(self, tmp_path):
        """Create a very small dataset to test edge cases."""
        dataset = ProteinDataset()
        
        # Create 5 proteins - enough for splits but small enough to trigger edge cases
        for i in range(5):
            record = ProteinRecord(
                uid=f"P{i:05d}",
                sequence=f"SEQUENCE{i}",
                go_annotations=[GOAnnotation(term_id="GO:0008152", aspect="BPO", evidence_code=["EXP"])]
            )
            dataset.add_record(record)
        
        dataset_path = tmp_path / "small_dataset.json"
        dataset.save(dataset_path)
        return dataset_path
    
    @patch('profuse.data.split.cdhit_wrapper')
    def test_insufficient_clusters_error(self, mock_cdhit, small_dataset, tmp_path):
        """Test error when not enough clusters for split."""
        # Mock cdhit to return insufficient clusters (all in same cluster)
        mock_cdhit.return_value = (
            {"P00000": 0, "P00001": 0, "P00002": 0, "P00003": 0, "P00004": 0},  # All in same cluster
            {0: ["P00000", "P00001", "P00002", "P00003", "P00004"]}
        )
        
        split = SequenceSimilaritySplit([0.5], small_dataset, output_path=tmp_path)
        
        with pytest.raises(ValueError, match="Not enough clusters to perform a train/val/test split"):
            split.split()
    
    @patch('profuse.data.split.cdhit_wrapper')
    @patch('profuse.data.split.filter_by_similarity')
    def test_empty_threshold_results(self, mock_filter, mock_cdhit, small_dataset, tmp_path):
        """Test when threshold filtering returns no results.""" 
        # Create a larger dataset for this specific test
        dataset = ProteinDataset()
        for i in range(6):
            record = ProteinRecord(
                uid=f"P{i:05d}",
                sequence=f"SEQUENCE{i}",
                go_annotations=[GOAnnotation(term_id="GO:0008152", aspect="BPO", evidence_code=["EXP"])]
            )
            dataset.add_record(record)
        
        dataset_path = small_dataset.parent / "larger_dataset.json"
        dataset.save(dataset_path)
        
        # Mock sufficient clusters for initial split (3 clusters with 2 proteins each)
        mock_cdhit.return_value = (
            {"P00000": 0, "P00001": 0, "P00002": 1, "P00003": 1, "P00004": 2, "P00005": 2},
            {0: ["P00000", "P00001"], 1: ["P00002", "P00003"], 2: ["P00004", "P00005"]}
        )
        
        # Mock filter to return empty results
        mock_filter.return_value = []
        
        split = SequenceSimilaritySplit([0.9], str(dataset_path), output_path=tmp_path, test_ratio=0.3, val_ratio=0.3)
        split.split()
        
        # Should handle empty filter results gracefully
        assert len(split.test_dataset.records) == 0


class TestAdvancedErrorConditions:
    """Test advanced error conditions and edge cases."""
    
    def test_invalid_dataset_format(self, tmp_path):
        """Test behavior with invalid dataset format."""
        # Create invalid JSON file
        invalid_file = tmp_path / "invalid.json"
        invalid_file.write_text("invalid json content")
        
        with pytest.raises(json.JSONDecodeError):
            RandomSplit(str(invalid_file))
    
    def test_missing_dataset_file(self, tmp_path):
        """Test behavior with missing dataset file."""
        missing_file = tmp_path / "missing.json"
        
        with pytest.raises(FileNotFoundError):
            RandomSplit(str(missing_file))
    
    def test_temporal_split_missing_second_dataset(self, tmp_path):
        """Test TemporalSplit with missing second dataset."""
        # Create first dataset
        dataset = ProteinDataset()
        record = ProteinRecord(uid="P00001")
        dataset.add_record(record)
        
        dataset_path = tmp_path / "dataset1.json"
        dataset.save(dataset_path)
        
        missing_path = tmp_path / "missing.json"
        
        with pytest.raises(FileNotFoundError):
            TemporalSplit(str(dataset_path), str(missing_path))


class TestSplitMetadataFunctionality:
    """Test split metadata functionality."""
    
    @pytest.fixture
    def temporal_split_with_metadata(self, tmp_path):
        """Create a temporal split and run it to generate metadata."""
        # Create simple two-release scenario
        old_ds = ProteinDataset()
        new_ds = ProteinDataset()
        
        # Old release: protein with old annotation
        old_record = ProteinRecord(
            uid="P00001",
            sequence="SEQUENCE1",
            go_annotations=[GOAnnotation(term_id="GO:0000001", aspect="BPO", evidence_code=["EXP"])]
        )
        old_ds.add_record(old_record)
        
        # New release: protein with new annotation (making it LK)
        new_record = ProteinRecord(
            uid="P00001",
            sequence="SEQUENCE1",
            go_annotations=[
                GOAnnotation(term_id="GO:0000001", aspect="BPO", evidence_code=["EXP"]),
                GOAnnotation(term_id="GO:0000002", aspect="MFO", evidence_code=["EXP"])  # New in MFO
            ]
        )
        new_ds.add_record(new_record)
        
        # Add NK protein (brand new)
        nk_record = ProteinRecord(
            uid="P00002",
            sequence="SEQUENCE2",
            go_annotations=[GOAnnotation(term_id="GO:0000003", aspect="BPO", evidence_code=["EXP"])]
        )
        new_ds.add_record(nk_record)
        
        old_path = tmp_path / "old.json"
        new_path = tmp_path / "new.json"
        old_ds.save(old_path)
        new_ds.save(new_path)
        
        ts = TemporalSplit(str(old_path), str(new_path), val_ratio=0.0)
        ts.split()
        
        return ts
    
    def test_metadata_structure(self, temporal_split_with_metadata):
        """Test that metadata has correct structure."""
        ts = temporal_split_with_metadata
        
        # Check that test proteins have metadata
        for uid, record in ts.test_dataset.records.items():
            assert "splits" in record.metadata
            assert "temporal" in record.metadata["splits"]
            
            split_meta = record.metadata["splits"]["temporal"]
            assert "split" in split_meta
            assert "interval" in split_meta
            assert split_meta["split"] == "test"
            assert split_meta["interval"] == "t0_t1"
            
            # Check NK/LK classification
            assert "is_nk" in split_meta or "is_lk" in split_meta
    
    def test_nk_lk_classification(self, temporal_split_with_metadata):
        """Test that NK/LK classification is correct."""
        ts = temporal_split_with_metadata
        
        # P00001 should be LK (had annotation in old, gained in new)
        if "P00001" in ts.test_dataset.records:
            p1_meta = ts.test_dataset.records["P00001"].metadata["splits"]["temporal"]
            assert p1_meta.get("is_lk") is True
            assert "MFO" in p1_meta.get("lk_aspects", [])
        
        # P00002 should be NK (brand new protein)
        if "P00002" in ts.test_dataset.records:
            p2_meta = ts.test_dataset.records["P00002"].metadata["splits"]["temporal"]  
            assert p2_meta.get("is_nk") is True
            assert "BPO" in p2_meta.get("nk_aspects", []) 
