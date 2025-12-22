import pytest
import tempfile
from typing import List, cast
from collections import defaultdict
import copy
import json
from pathlib import Path
from unittest.mock import patch, MagicMock
from profuse.data.split import (
    SplitType,
    SplitContext,
    SplitResult,
    SplitSaveOptions,
    SplitLabelPolicy,
    RunnerConfig,
    BaseSplitStrategy,
    RandomSplit,
    TemporalSplit,
    ThreeWayTemporalSplit,
    TemporalSimilarityStratifiedSplit,
    SequenceSimilaritySplit,
    StructuralSimilaritySplit,
    SplitArtifactWriter,
    load_dataset
)
from profuse.data.dataset import OntologyAspect, ProteinDataset, ProteinRecord, GOAnnotation, StructureInfo


class TestSplitType:
    """Test the SplitType enum."""
    
    def test_split_types(self):
        """Test all split types are defined."""
        assert SplitType.RANDOM.value == "random"
        assert SplitType.TEMPORAL.value == "temporal"
        assert SplitType.SEQUENCE_SIMILARITY.value == "sequence_similarity"
        assert SplitType.STRUCTURAL_SIMILARITY.value == "structural_similarity"


class TestBaseSplit:
    """Test the BaseSplit base class."""
    
    @pytest.fixture
    def sample_dataset(self):
        """Create a sample in-memory dataset for testing."""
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
        
        return dataset
    
    def test_base_split_initialization(self):
        """Test BaseSplit initialization."""
        # Create a concrete implementation for testing
        class TestSplit(BaseSplitStrategy):
            split_type = SplitType.RANDOM
            
            def split(self, dataset: ProteinDataset, context=None) -> SplitResult:
                # Create dummy splits
                self.train_dataset = ProteinDataset()
                self.val_dataset = ProteinDataset()
                self.test_dataset = ProteinDataset()

                # Add some records
                self.train_dataset.add_record(ProteinRecord(uid="P00533"))
                self.val_dataset.add_record(ProteinRecord(uid="Q98765"))
                self.test_dataset.add_record(ProteinRecord(uid="P12345"))
                
                return self._finalize_and_label()
        
        split = TestSplit()
        assert split.test_ratio == 0.1
        assert split.val_ratio == 0.1
        assert split.seed == 42
        assert len(split.train_dataset.records) == 0  # Not yet split
        assert len(split.test_dataset.records) == 0
        assert len(split.val_dataset.records) == 0
    
    def test_base_split_custom_parameters(self):
        """Test BaseSplit with custom parameters."""
        class TestSplit(BaseSplitStrategy):
            split_type = SplitType.RANDOM
            
            def split(self, dataset: ProteinDataset, context=None) -> SplitResult:
                return self._finalize_and_label()
        
        split = TestSplit(test_ratio=0.2, val_ratio=0.15, seed=123)
        
        assert split.test_ratio == 0.2
        assert split.val_ratio == 0.15
        assert split.seed == 123
    
    def test_save_protein_ids(self, sample_dataset, tmp_path):
        """Test saving protein IDs."""
        # Create a concrete implementation for testing
        class TestSplit(BaseSplitStrategy):
            split_type = SplitType.RANDOM
            
            def split(self, dataset: ProteinDataset, context=None) -> SplitResult:
                # Create dummy splits
                self.train_dataset = ProteinDataset()
                self.test_dataset = ProteinDataset()
                self.val_dataset = ProteinDataset()
                
                # Add some records
                self.train_dataset.add_record(ProteinRecord(uid="P00533"))
                self.val_dataset.add_record(ProteinRecord(uid="Q98765"))
                self.test_dataset.add_record(ProteinRecord(uid="P12345"))
                
                return self._finalize_and_label()
        
        split = TestSplit()
        result = split.split(sample_dataset)
        
        # Save using SplitArtifactWriter
        save_opts = SplitSaveOptions(
            output_path=tmp_path,
            protein_ids=True,
            annotations=False,
            sequences=False
        )
        SplitArtifactWriter.save(result, save_opts)
        
        # Check files were created
        train_file = tmp_path / "train.txt"
        test_file = tmp_path / "test.txt"
        val_file = tmp_path / "val.txt"
        
        assert train_file.exists()
        assert test_file.exists()
        assert val_file.exists()
        
        # Check content - save_protein_ids writes one ID per line, no header
        train_lines = train_file.read_text().strip().split('\n')
        test_lines = test_file.read_text().strip().split('\n')
        val_lines = val_file.read_text().strip().split('\n')
        
        # Filter out any CSV headers if present
        train_ids = [line for line in train_lines if not line.startswith('uid')]
        test_ids = [line for line in test_lines if not line.startswith('uid')]
        val_ids = [line for line in val_lines if not line.startswith('uid')]
        
        assert "P00533" in train_ids[0]
        assert "P12345" in test_ids[0]
        assert "Q98765" in val_ids[0]
    
    def test_save_annotations_json(self, sample_dataset, tmp_path):
        """Test saving annotations in JSON format."""
        class TestSplit(BaseSplitStrategy):
            split_type = SplitType.RANDOM
            
            def split(self, dataset: ProteinDataset, context=None) -> SplitResult:
                self.train_dataset = ProteinDataset()
                self.val_dataset = ProteinDataset()
                self.test_dataset = ProteinDataset()

                # Add records with annotations
                record = ProteinRecord(
                    uid="P00533",
                    go_annotations=[GOAnnotation(term_id="GO:0008152", aspect="BPO", evidence_code=["EXP"])]
                )
                self.train_dataset.add_record(record)
                
                return self._finalize_and_label()
        
        split = TestSplit()
        result = split.split(sample_dataset)
        
        save_opts = SplitSaveOptions(
            output_path=tmp_path,
            protein_ids=False,
            annotations=True,
            annotation_format="json",
            sequences=False
        )
        SplitArtifactWriter.save(result, save_opts)
        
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
        class TestSplit(BaseSplitStrategy):
            split_type = SplitType.RANDOM
            
            def split(self, dataset: ProteinDataset, context=None) -> SplitResult:
                self.train_dataset = ProteinDataset()
                self.test_dataset = ProteinDataset()
                self.val_dataset = ProteinDataset()
                
                # Add records with sequences
                record = ProteinRecord(
                    uid="P00533",
                    sequence="MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG"
                )
                self.train_dataset.add_record(record)
                
                return self._finalize_and_label()
        
        split = TestSplit()
        result = split.split(sample_dataset)
        
        save_opts = SplitSaveOptions(
            output_path=tmp_path,
            protein_ids=False,
            annotations=False,
            sequences=True
        )
        SplitArtifactWriter.save(result, save_opts)
        
        # Check FASTA file was created
        train_fasta = tmp_path / "train_sequences.fasta"
        assert train_fasta.exists()
        
        # Check content
        content = train_fasta.read_text().replace("\n", "")
        assert ">P00533" in content
        assert "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG" in content
    
    def test_save_invalid_annotation_format(self, sample_dataset, tmp_path):
        """Test that invalid annotation format raises ValueError."""
        class TestSplit(BaseSplitStrategy):
            split_type = SplitType.RANDOM
            
            def split(self, dataset: ProteinDataset, context=None) -> SplitResult:
                self.train_dataset = ProteinDataset()
                self.test_dataset = ProteinDataset()
                self.val_dataset = ProteinDataset()
                return self._finalize_and_label()
        
        split = TestSplit()
        result = split.split(sample_dataset)
        
        save_opts = SplitSaveOptions(
            output_path=tmp_path,
            protein_ids=False,
            annotations=True,
            annotation_format="invalid",  # type: ignore
            sequences=False
        )
        
        with pytest.raises(ValueError, match="Unsupported annotation format"):
            SplitArtifactWriter.save(result, save_opts)


class TestRandomSplit:
    """Test the RandomSplit class."""
    
    @pytest.fixture
    def sample_dataset(self):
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
        
        return dataset
    
    def test_random_split_initialization(self):
        """Test RandomSplit initialization."""
        split = RandomSplit()
        
        assert split.split_type == SplitType.RANDOM
        assert split.test_ratio == 0.1
        assert split.val_ratio == 0.1
        assert split.seed == 42
    
    def test_random_split_execution(self, sample_dataset):
        """Test RandomSplit execution."""
        split = RandomSplit()
        result = split.split(sample_dataset)
        
        assert len(result.train.records) > 0
        assert len(result.val.records) > 0
        assert len(result.test.records) > 0
        
        # Check metadata labeling
        for rec in result.train.records.values():
            assert rec.metadata.get("split") == "train"
        for rec in result.val.records.values():
            assert rec.metadata.get("split") == "val"
        for rec in result.test.records.values():
            assert rec.metadata.get("split") == "test"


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
            uid=pid,
            sequence=f"SEQ_{pid}",
            go_annotations=[
                GOAnnotation(term_id=t, aspect=TestTemporalSplit.ASPECT, evidence_code=["EXP"])
                for t in terms
            ],
        )

    @staticmethod
    def make_rec_mult(pid: str, anns: List[tuple[str, str]]) -> ProteinRecord:
        """Build a ProteinRecord with arbitrary (term, aspect) EXP annotations."""
        return ProteinRecord(
            uid=pid,
            sequence=f"SEQ_{pid}",
            go_annotations=[
                GOAnnotation(term_id=tid, aspect=cast(OntologyAspect, asp), evidence_code=["EXP"])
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

        # incremental (I-proteins)
        for pid in ("I1", "I2"):
            old_ds.add_record(TestTemporalSplit.make_rec(pid, [TestTemporalSplit.OLD_TERM]))
            new_ds.add_record(TestTemporalSplit.make_rec(pid, [TestTemporalSplit.OLD_TERM, TestTemporalSplit.NEW_TERM]))

        # brand-new (N-proteins)
        for pid in ("N1", "N2"):
            new_ds.add_record(TestTemporalSplit.make_rec(pid, [TestTemporalSplit.NEW_TERM]))

        return old_ds, new_ds
    
    @pytest.fixture
    def lk_releases(self):
        """
        old: L1 has EXP only in *MFO*
        new: L1 keeps MFO term + gains EXP in *BPO* → LK for BPO
        """
        old_ds = ProteinDataset()
        new_ds = ProteinDataset()

        # one limited-knowledge protein
        old_ds.add_record(
            self.make_rec_mult("L1", [(self.TERM_MFO_OLD, self.ASPECT_MFO)])
        )
        new_ds.add_record(
            self.make_rec_mult("L1", [(self.TERM_MFO_OLD, self.ASPECT_MFO), (self.TERM_BPO_NEW, self.ASPECT_BPO)])
        )

        return old_ds, new_ds

    def test_init(self, two_releases):
        """Test that TemporalSplit loads datasets correctly."""
        old_ds, new_ds = two_releases
        
        ts = TemporalSplit()
        assert ts.split_type == SplitType.TEMPORAL

    def test_split_logic(self, two_releases):
        """Test correct split behavior."""
        old_ds, new_ds = two_releases
        
        ts = TemporalSplit(val_ratio=0.50, seed=0)
        context = SplitContext(dataset_t1=new_ds)
        result = ts.split(old_ds, context)

        # Test basic sizes
        assert len(result.train.records) == 2  # A1, A2
        assert len(result.val.records) == 2    # I1, I2
        assert len(result.test.records) == 2   # N1, N2

        # Test disjointness
        train_ids = set(result.train.get_protein_ids())
        val_ids = set(result.val.get_protein_ids())
        test_ids = set(result.test.get_protein_ids())
        assert train_ids.isdisjoint(val_ids | test_ids)
        assert val_ids.isdisjoint(test_ids)

        # Test that test proteins are the new ones (N1, N2)
        assert test_ids == {"N1", "N2"}
        
        # Test that incremental proteins (I1, I2) are in validation
        assert "I1" in val_ids
        assert "I2" in val_ids

    def test_repeatability(self, two_releases):
        """Test that TemporalSplit produces deterministic splits."""
        old_ds, new_ds = two_releases
        
        ts1 = TemporalSplit(val_ratio=0.3, seed=123)
        context1 = SplitContext(dataset_t1=new_ds)
        result1 = ts1.split(old_ds, context1)
        
        ts2 = TemporalSplit(val_ratio=0.3, seed=123)
        context2 = SplitContext(dataset_t1=new_ds)
        result2 = ts2.split(old_ds, context2)

        assert sorted(result1.train.get_protein_ids()) == sorted(result2.train.get_protein_ids())
        assert sorted(result1.val.get_protein_ids()) == sorted(result2.val.get_protein_ids())

    def test_lk_assignment(self, lk_releases):
        """Ensure LK protein is classified correctly."""
        old_ds, new_ds = lk_releases
        
        ts = TemporalSplit(val_ratio=0.0, seed=1)
        context = SplitContext(dataset_t1=new_ds)
        result = ts.split(old_ds, context)

        # Test that L1 is in the test dataset
        assert "L1" in result.test.get_protein_ids()
        
        # Test that L1 has the correct metadata
        l1_rec = result.test.records["L1"]
        split_meta = l1_rec.metadata.get("splits", {}).get("temporal", {})
        
        # Check that it's marked as LK for BPO aspect
        assert split_meta.get("is_lk") is True
        assert "BPO" in split_meta.get("lk_aspects", [])
        
        # Test that only one protein is in test
        assert len(result.test.records) == 1


class TestThreeWayTemporalSplit:
    """Test the ThreeWayTemporalSplit class with comprehensive assertions."""
    
    @pytest.fixture
    def three_releases(self):
        """Create three miniature releases for testing."""
        ds_t0 = ProteinDataset()
        ds_t1 = ProteinDataset()
        ds_t2 = ProteinDataset()
        
        # t0: base proteins with old annotations
        # Add multiple proteins to ensure proper splitting
        for i in range(3):
            record = ProteinRecord(
                uid=f"P_t0_{i:03d}",
                sequence=f"SEQUENCE_T0_{i}",
                go_annotations=[GOAnnotation(term_id="GO:0000001", aspect="BPO", evidence_code=["EXP"])]
            )
            ds_t0.add_record(record)
        
        # t1: some proteins gain new annotations (incremental), new proteins appear
        # Keep t0 proteins but with additional annotations
        for i in range(3):
            record = ProteinRecord(
                uid=f"P_t0_{i:03d}",
                sequence=f"SEQUENCE_T0_{i}",
                go_annotations=[
                    GOAnnotation(term_id="GO:0000001", aspect="BPO", evidence_code=["EXP"]),
                    GOAnnotation(term_id="GO:0000002", aspect="BPO", evidence_code=["EXP"])
                ]
            )
            ds_t1.add_record(record)
        
        # Add brand new proteins at t1 (these will be val candidates)
        for i in range(2):
            record = ProteinRecord(
                uid=f"P_t1_{i:03d}",
                sequence=f"SEQUENCE_T1_{i}",
                go_annotations=[GOAnnotation(term_id="GO:0000003", aspect="BPO", evidence_code=["EXP"])]
            )
            ds_t1.add_record(record)
        
        # t2: keep t1 proteins + add more new proteins (these will be test candidates)
        # Copy all t1 proteins
        for uid, rec in ds_t1.records.items():
            ds_t2.add_record(ProteinRecord(
                uid=rec.uid,
                sequence=rec.sequence,
                go_annotations=rec.go_annotations.copy() if rec.go_annotations else []
            ))
        
        # Add brand new proteins at t2
        for i in range(2):
            record = ProteinRecord(
                uid=f"P_t2_{i:03d}",
                sequence=f"SEQUENCE_T2_{i}",
                go_annotations=[GOAnnotation(term_id="GO:0000004", aspect="BPO", evidence_code=["EXP"])]
            )
            ds_t2.add_record(record)
        
        return ds_t0, ds_t1, ds_t2
    
    def test_three_way_split_initialization(self):
        """Test ThreeWayTemporalSplit initialization."""
        split = ThreeWayTemporalSplit()
        
        # Check split type
        assert split.split_type == SplitType.THREE_WAY_TEMPORAL
        
        # Check default parameters
        assert split.test_ratio == 0.1
        assert split.val_ratio == 0.1
        assert split.seed == 42
        
        # Check that datasets are initialized as empty
        assert len(split.train_dataset.records) == 0
        assert len(split.val_dataset.records) == 0
        assert len(split.test_dataset.records) == 0
    
    def test_three_way_split_custom_parameters(self):
        """Test ThreeWayTemporalSplit with custom parameters."""
        split = ThreeWayTemporalSplit(test_ratio=0.2, val_ratio=0.15, seed=123)
        
        assert split.test_ratio == 0.2
        assert split.val_ratio == 0.15
        assert split.seed == 123
        
    def test_three_way_split_execution(self, three_releases):
        """Test that ThreeWayTemporalSplit.split() executes successfully."""
        ds_t0, ds_t1, ds_t2 = three_releases
        
        split = ThreeWayTemporalSplit()
        context = SplitContext(dataset_t1=ds_t1, dataset_t2=ds_t2)
        result = split.split(ds_t0, context)
        
        # Should have populated datasets
        assert result.train is not None
        assert result.val is not None
        assert result.test is not None
        
        # Basic sanity checks - all splits should have proteins
        assert len(result.train.records) > 0, "Train set should not be empty"
        assert len(result.val.records) > 0, "Val set should not be empty (t0->t1 interval)"
        assert len(result.test.records) > 0, "Test set should not be empty (t1->t2 interval)"
        
        # Check total protein count conservation
        total_proteins = len(result.train.records) + len(result.val.records) + len(result.test.records)
        assert total_proteins > 0, "Total split proteins should be > 0"
        
        # Verify disjointness of splits
        train_ids = set(result.train.get_protein_ids())
        val_ids = set(result.val.get_protein_ids())
        test_ids = set(result.test.get_protein_ids())
        
        assert train_ids.isdisjoint(val_ids), "Train and val should be disjoint"
        assert train_ids.isdisjoint(test_ids), "Train and test should be disjoint"
        assert val_ids.isdisjoint(test_ids), "Val and test should be disjoint"
        
        # Check that train proteins come from t0
        t0_ids = set(ds_t0.get_protein_ids())
        assert train_ids.issubset(t0_ids), "Train proteins should come from t0"
        
        # Check metadata structure for val (t0->t1 interval)
        for uid, rec in result.val.records.items():
            assert "splits" in rec.metadata, f"Protein {uid} missing splits metadata"
            assert "three_way_temporal" in rec.metadata["splits"], f"Protein {uid} missing three_way_temporal metadata"
            
            split_meta = rec.metadata["splits"]["three_way_temporal"]
            assert "partition" in split_meta, f"Protein {uid} missing partition in metadata"
            assert split_meta["partition"] == "val", f"Protein {uid} should be marked as val"
            assert "interval" in split_meta, f"Protein {uid} missing interval in metadata"
            assert split_meta["interval"] == "t0_t1", f"Protein {uid} should have interval t0_t1"
            
            # Check NK/LK flags
            assert "is_nk" in split_meta or "is_lk" in split_meta, f"Protein {uid} missing NK/LK classification"
            
        # Check metadata structure for test (t1->t2 interval)
        for uid, rec in result.test.records.items():
            assert "splits" in rec.metadata, f"Protein {uid} missing splits metadata"
            assert "three_way_temporal" in rec.metadata["splits"], f"Protein {uid} missing three_way_temporal metadata"
            
            split_meta = rec.metadata["splits"]["three_way_temporal"]
            assert "partition" in split_meta, f"Protein {uid} missing partition in metadata"
            assert split_meta["partition"] == "test", f"Protein {uid} should be marked as test"
            assert "interval" in split_meta, f"Protein {uid} missing interval in metadata"
            assert split_meta["interval"] == "t1_t2", f"Protein {uid} should have interval t1_t2"
            
            # Check NK/LK flags
            assert "is_nk" in split_meta or "is_lk" in split_meta, f"Protein {uid} missing NK/LK classification"
    
    def test_three_way_split_deterministic(self, three_releases):
        """Test that ThreeWayTemporalSplit produces deterministic results with same seed."""
        ds_t0, ds_t1, ds_t2 = three_releases
        
        # First run
        split1 = ThreeWayTemporalSplit(seed=42)
        context1 = SplitContext(dataset_t1=ds_t1, dataset_t2=ds_t2)
        result1 = split1.split(ds_t0, context1)
        
        # Second run with same seed
        split2 = ThreeWayTemporalSplit(seed=42)
        context2 = SplitContext(dataset_t1=ds_t1, dataset_t2=ds_t2)
        result2 = split2.split(ds_t0, context2)

        # Results should be identical
        assert sorted(result1.train.get_protein_ids()) == sorted(result2.train.get_protein_ids())
        assert sorted(result1.val.get_protein_ids()) == sorted(result2.val.get_protein_ids())
        assert sorted(result1.test.get_protein_ids()) == sorted(result2.test.get_protein_ids())
    
    def test_three_way_split_missing_context(self):
        """Test that split raises error when context is missing."""
        dataset = ProteinDataset()
        record = ProteinRecord(uid="P00001")
        dataset.add_record(record)
        
        split = ThreeWayTemporalSplit()
        
        # Should raise error with no context
        with pytest.raises(ValueError, match="requires context.dataset_t1.*and context.dataset_t2"):
            split.split(dataset, context=None)
        
        # Should raise error with only dataset_t1
        with pytest.raises(ValueError, match="requires context.dataset_t1.*and context.dataset_t2"):
            split.split(dataset, context=SplitContext(dataset_t1=dataset))


class TestTemporalSimilarityStratifiedSplit:
    """Test the TemporalSimilarityStratifiedSplit class."""
    
    @pytest.fixture
    def two_temporal_releases(self):
        """Create two temporal releases for testing."""
        ds_t0 = ProteinDataset()
        ds_t1 = ProteinDataset()
        
        # t0: 10 proteins with old annotations
        for i in range(10):
            record = ProteinRecord(
                uid=f"P{i:05d}",
                sequence=f"SEQUENCE_T0_{i}",
                structures={
                    f"pdb:1ABC{chr(65+i%5)}:A": StructureInfo(
                        source="pdb",
                        structure_id=f"1ABC{chr(65+i%5)}",
                        chain="A"
                    )
                },
                go_annotations=[GOAnnotation(term_id="GO:0000001", aspect="BPO", evidence_code=["EXP"])]
            )
            ds_t0.add_record(record)
        
        # t1: Keep t0 proteins + add new annotations for some (incremental)
        for i in range(10):
            anns = [GOAnnotation(term_id="GO:0000001", aspect="BPO", evidence_code=["EXP"])]
            # Proteins 0-4 gain new annotations (incremental)
            if i < 5:
                anns.append(GOAnnotation(term_id="GO:0000002", aspect="BPO", evidence_code=["EXP"]))
            
            record = ProteinRecord(
                uid=f"P{i:05d}",
                sequence=f"SEQUENCE_T0_{i}",
                structures={
                    f"pdb:1ABC{chr(65+i%5)}:A": StructureInfo(
                        source="pdb",
                        structure_id=f"1ABC{chr(65+i%5)}",
                        chain="A"
                    )
                },
                go_annotations=anns
            )
            ds_t1.add_record(record)
        
        # Add brand new proteins at t1
        for i in range(10, 15):
            record = ProteinRecord(
                uid=f"P{i:05d}",
                sequence=f"SEQUENCE_T1_{i}",
                structures={
                    f"pdb:2XYZ{chr(65+i%5)}:A": StructureInfo(
                        source="pdb",
                        structure_id=f"2XYZ{chr(65+i%5)}",
                        chain="A"
                    )
                },
                go_annotations=[GOAnnotation(term_id="GO:0000003", aspect="BPO", evidence_code=["EXP"])]
            )
            ds_t1.add_record(record)
        
        return ds_t0, ds_t1
    
    @pytest.fixture
    def structures_dir(self, tmp_path, two_temporal_releases):
        """Create structure files for temporal datasets."""
        ds_t0, ds_t1 = two_temporal_releases
        struct_dir = tmp_path / "structures"
        struct_dir.mkdir()
        
        # Create structure files for both releases
        for ds in [ds_t0, ds_t1]:
            for uid, rec in ds.records.items():
                if rec.structures:
                    for struct_info in rec.structures.values():
                        struct_file = struct_dir / f"{struct_info.structure_id}.cif"
                        if not struct_file.exists():
                            struct_file.write_text(f"mock structure for {uid}")
        
        return struct_dir
    
    def test_temporal_similarity_stratified_initialization(self):
        """Test TemporalSimilarityStratifiedSplit initialization."""
        split = TemporalSimilarityStratifiedSplit(
            seq_thr=50.0,
            struct_thr=0.5,
            val_ratio=0.1,
            seed=42
        )
        
        assert split.split_type == SplitType.TEMPORAL_SIMILARITY_STRATIFIED
        assert split.seq_thr == 50.0
        assert split.struct_thr == 0.5
        assert split.val_ratio == 0.1
        assert split.seed == 42
        assert split.num_workers == 8
        assert split.query_suffix == ".cif"
    
    def test_temporal_similarity_stratified_custom_parameters(self):
        """Test with custom parameters."""
        split = TemporalSimilarityStratifiedSplit(
            seq_thr=60.0,
            struct_thr=0.7,
            val_ratio=0.15,
            seed=123,
            num_workers=4,
            query_suffix=".pdb"
        )
        
        assert split.seq_thr == 60.0
        assert split.struct_thr == 0.7
        assert split.val_ratio == 0.15
        assert split.seed == 123
        assert split.num_workers == 4
        assert split.query_suffix == ".pdb"
    
    def test_temporal_similarity_stratified_missing_context(self, two_temporal_releases):
        """Test that missing context raises error."""
        ds_t0, _ = two_temporal_releases
        split = TemporalSimilarityStratifiedSplit()
        
        # No context
        with pytest.raises(ValueError, match="requires context.dataset_t1"):
            split.split(ds_t0, context=None)
        
        # Context without dataset_t1
        with pytest.raises(ValueError, match="requires context.dataset_t1"):
            split.split(ds_t0, context=SplitContext())
        
        # Context without structures_dir
        with pytest.raises(ValueError, match="requires context.structures_dir"):
            split.split(ds_t0, context=SplitContext(dataset_t1=ProteinDataset()))
    
    @patch('profuse.data.split.build_uid_structure_symlink_dir')
    def test_temporal_similarity_stratified_execution(
        self, mock_build_symlinks, two_temporal_releases, structures_dir, tmp_path
    ):
        """Test successful execution."""
        ds_t0, ds_t1 = two_temporal_releases
        
        split = TemporalSimilarityStratifiedSplit(
            seq_thr=50.0,
            struct_thr=0.5,
            val_ratio=0.2,
            seed=42,
            work_dir=str(tmp_path / "work")
        )
        
        context = SplitContext(dataset_t1=ds_t1, structures_dir=structures_dir)
        result = split.split(ds_t0, context)
        
        # Check that all splits are populated
        assert result.train is not None
        assert result.val is not None
        assert result.test is not None
        
        assert len(result.train.records) > 0
        assert len(result.test.records) > 0
        
        # Check that test subsets exist
        assert "LK" in result.test_subsets
        assert "NK_easy" in result.test_subsets
        assert "NK_remote" in result.test_subsets
        assert "NK_hard" in result.test_subsets
        
        # Check disjointness
        train_ids = set(result.train.get_protein_ids())
        val_ids = set(result.val.get_protein_ids())
        test_ids = set(result.test.get_protein_ids())
        
        assert train_ids.isdisjoint(val_ids)
        assert train_ids.isdisjoint(test_ids)
        assert val_ids.isdisjoint(test_ids)
        
        # Verify symlink builder was called
        assert mock_build_symlinks.called
    
    @patch('profuse.data.split.build_uid_structure_symlink_dir')
    def test_temporal_similarity_stratified_metadata(
        self, mock_build_symlinks, two_temporal_releases, structures_dir, tmp_path
    ):
        """Test that metadata is correctly stored."""
        ds_t0, ds_t1 = two_temporal_releases
        
        split = TemporalSimilarityStratifiedSplit(
            seq_thr=50.0,
            struct_thr=0.5,
            work_dir=str(tmp_path / "work")
        )
        
        context = SplitContext(dataset_t1=ds_t1, structures_dir=structures_dir)
        result = split.split(ds_t0, context)
        
        # Check metadata for test proteins
        for uid, rec in result.test.records.items():
            assert "splits" in rec.metadata
            assert "temporal_similarity_stratified" in rec.metadata["splits"]
            
            split_meta = rec.metadata["splits"]["temporal_similarity_stratified"]
            
            # Check required fields
            assert "seq_max_to_train" in split_meta
            assert "struct_max_to_train" in split_meta
            assert "seq_thr" in split_meta
            assert "struct_thr" in split_meta
            assert "category" in split_meta
            assert "is_nk" in split_meta or "is_lk" in split_meta
            
            # Check threshold values
            assert split_meta["seq_thr"] == 50.0
            assert split_meta["struct_thr"] == 0.5
            
            # Check category is valid
            assert split_meta["category"] in ["LK", "NK_easy", "NK_remote", "NK_hard"]
    
    @patch('profuse.data.split.build_uid_structure_symlink_dir')
    def test_temporal_similarity_stratified_categorization(
        self, mock_build_symlinks, two_temporal_releases, structures_dir, tmp_path
    ):
        """Test that proteins are correctly categorized."""
        ds_t0, ds_t1 = two_temporal_releases
        
        split = TemporalSimilarityStratifiedSplit(
            seq_thr=50.0,
            struct_thr=0.5,
            work_dir=str(tmp_path / "work")
        )
        
        context = SplitContext(dataset_t1=ds_t1, structures_dir=structures_dir)
        result = split.split(ds_t0, context)
        
        # Collect categories
        categories = defaultdict(list)
        for uid, rec in result.test.records.items():
            split_meta = rec.metadata["splits"]["temporal_similarity_stratified"]
            cat = split_meta["category"]
            categories[cat].append(uid)
        
        # Check that all test proteins are categorized
        total_categorized = sum(len(ids) for ids in categories.values())
        assert total_categorized == len(result.test.records)
        
        # Check that subsets match categories
        for cat_name, subset_ds in result.test_subsets.items():
            expected_ids = set(categories[cat_name])
            actual_ids = set(subset_ds.get_protein_ids())
            assert expected_ids == actual_ids, f"Mismatch in {cat_name} subset"
    
    @patch('profuse.data.split.build_uid_structure_symlink_dir')
    def test_temporal_similarity_stratified_deterministic(
        self, mock_build_symlinks, two_temporal_releases, structures_dir, tmp_path
    ):
        """Test that split is deterministic with same seed."""
        ds_t0, ds_t1 = two_temporal_releases
        
        # First run
        split1 = TemporalSimilarityStratifiedSplit(
            seq_thr=50.0,
            struct_thr=0.5,
            seed=42,
            work_dir=str(tmp_path / "work1")
        )
        context1 = SplitContext(dataset_t1=ds_t1, structures_dir=structures_dir)
        result1 = split1.split(ds_t0, context1)
        
        # Second run with same seed
        split2 = TemporalSimilarityStratifiedSplit(
            seq_thr=50.0,
            struct_thr=0.5,
            seed=42,
            work_dir=str(tmp_path / "work2")
        )
        context2 = SplitContext(dataset_t1=ds_t1, structures_dir=structures_dir)
        result2 = split2.split(ds_t0, context2)
        
        # Results should be identical
        assert sorted(result1.train.get_protein_ids()) == sorted(result2.train.get_protein_ids())
        assert sorted(result1.val.get_protein_ids()) == sorted(result2.val.get_protein_ids())
        assert sorted(result1.test.get_protein_ids()) == sorted(result2.test.get_protein_ids())
        
        # Subsets should match
        for subset_name in result1.test_subsets:
            ids1 = sorted(result1.test_subsets[subset_name].get_protein_ids())
            ids2 = sorted(result2.test_subsets[subset_name].get_protein_ids())
            assert ids1 == ids2, f"Subset {subset_name} not deterministic"
    
    @patch('profuse.data.split.build_uid_structure_symlink_dir')
    def test_temporal_similarity_stratified_threshold_logic(
        self, mock_build_symlinks, two_temporal_releases, structures_dir, tmp_path
    ):
        """Test that threshold logic works correctly."""
        ds_t0, ds_t1 = two_temporal_releases
        
        split = TemporalSimilarityStratifiedSplit(
            seq_thr=50.0,
            struct_thr=0.5,
            work_dir=str(tmp_path / "work")
        )
        
        context = SplitContext(dataset_t1=ds_t1, structures_dir=structures_dir)
        result = split.split(ds_t0, context)
        
        # Check categorization logic for each test protein
        for uid, rec in result.test.records.items():
            split_meta = rec.metadata["splits"]["temporal_similarity_stratified"]
            
            seq_max = split_meta["seq_max_to_train"]
            struct_max = split_meta["struct_max_to_train"]
            category = split_meta["category"]
            is_nk = split_meta.get("is_nk", False)
            is_lk = split_meta.get("is_lk", False)
            
            # Verify categorization logic
            if is_lk:
                assert category == "LK"
            elif is_nk:
                seq_high = seq_max >= 50.0
                struct_high = struct_max >= 0.5
                
                if (not seq_high) and struct_high:
                    assert category == "NK_remote"
                elif seq_high or struct_high:
                    assert category == "NK_easy"
                else:
                    assert category == "NK_hard"
    
    @patch('profuse.data.split.build_uid_structure_symlink_dir')
    def test_temporal_similarity_stratified_work_dir_resolution(
        self, mock_build_symlinks, two_temporal_releases, structures_dir, tmp_path
    ):
        """Test work_dir resolution logic."""
        ds_t0, ds_t1 = two_temporal_releases
        
        # Test with explicit work_dir
        explicit_work = tmp_path / "explicit_work"
        split1 = TemporalSimilarityStratifiedSplit(work_dir=str(explicit_work))
        context1 = SplitContext(dataset_t1=ds_t1, structures_dir=structures_dir)
        
        resolved = split1._resolve_work_dir(context1)
        assert resolved == explicit_work
        
        # Test with fallback (no work_dir set)
        split2 = TemporalSimilarityStratifiedSplit()
        context2 = SplitContext(dataset_t1=ds_t1, structures_dir=structures_dir)
        
        resolved2 = split2._resolve_work_dir(context2)
        assert resolved2 == Path(".") / "work"
    
    @patch('profuse.data.split.build_uid_structure_symlink_dir')
    def test_temporal_similarity_stratified_baseline_caching(
        self, mock_build_symlinks, two_temporal_releases, structures_dir, tmp_path
    ):
        """Test that baselines are cached after first instantiation."""
        ds_t0, ds_t1 = two_temporal_releases
        
        split = TemporalSimilarityStratifiedSplit(
            work_dir=str(tmp_path / "work")
        )
        
        # Baselines should be None initially
        assert split._seq_aligner is None
        assert split._foldseek is None
        
        context = SplitContext(dataset_t1=ds_t1, structures_dir=structures_dir)
        
        # First call should create baselines
        seq_aligner1, foldseek1 = split._ensure_baselines(context)
        assert seq_aligner1 is not None
        assert foldseek1 is not None
        
        # Second call should return same instances
        seq_aligner2, foldseek2 = split._ensure_baselines(context)
        assert seq_aligner1 is seq_aligner2
        assert foldseek1 is foldseek2
    
    def test_temporal_similarity_stratified_empty_test(self, structures_dir, tmp_path):
        """Test behavior when no test proteins are found."""
        # Create datasets where no proteins gain new annotations
        ds_t0 = ProteinDataset()
        ds_t1 = ProteinDataset()
        
        for i in range(5):
            # Same annotations in both releases
            record = ProteinRecord(
                uid=f"P{i:05d}",
                sequence=f"SEQ{i}",
                structures={
                    f"pdb:1ABC{chr(65+i)}:A": StructureInfo(
                        source="pdb",
                        structure_id=f"1ABC{chr(65+i)}",
                        chain="A"
                    )
                },
                go_annotations=[GOAnnotation(term_id="GO:0000001", aspect="BPO", evidence_code=["EXP"])]
            )
            ds_t0.add_record(record)
            ds_t1.add_record(copy.deepcopy(record))
        
        split = TemporalSimilarityStratifiedSplit(
            work_dir=str(tmp_path / "work")
        )
        
        context = SplitContext(dataset_t1=ds_t1, structures_dir=structures_dir)
        
        with patch('profuse.data.split.build_uid_structure_symlink_dir'):
            result = split.split(ds_t0, context)
            
            # Should have train but empty test
            assert len(result.train.records) > 0
            assert len(result.test.records) == 0
            
            # All subsets should be empty
            for subset_ds in result.test_subsets.values():
                assert len(subset_ds.records) == 0


class TestTemporalSimilarityStratifiedEdgeCases:
    """Test edge cases for TemporalSimilarityStratifiedSplit."""
    
    def test_missing_structures_for_some_proteins(self, tmp_path):
        """Test when some proteins lack structure files."""
        ds_t0 = ProteinDataset()
        ds_t1 = ProteinDataset()
        
        # Mix of proteins with and without structures
        for i in range(5):
            has_struct = i < 3
            record_t0 = ProteinRecord(
                uid=f"P{i:05d}",
                sequence=f"SEQ{i}",
                go_annotations=[GOAnnotation(term_id="GO:0000001", aspect="BPO", evidence_code=["EXP"])]
            )
            
            record_t1 = ProteinRecord(
                uid=f"P{i:05d}",
                sequence=f"SEQ{i}",
                go_annotations=[
                    GOAnnotation(term_id="GO:0000001", aspect="BPO", evidence_code=["EXP"]),
                    GOAnnotation(term_id="GO:0000002", aspect="BPO", evidence_code=["EXP"])
                ]
            )
            
            if has_struct:
                struct_info = {
                    f"pdb:1ABC{chr(65+i)}:A": StructureInfo(
                        source="pdb",
                        structure_id=f"1ABC{chr(65+i)}",
                        chain="A"
                    )
                }
                record_t0.structures = struct_info
                record_t1.structures = struct_info
            
            ds_t0.add_record(record_t0)
            ds_t1.add_record(record_t1)
        
        struct_dir = tmp_path / "structures"
        struct_dir.mkdir()
        
        # Only create structure files for first 3 proteins
        for i in range(3):
            (struct_dir / f"1ABC{chr(65+i)}.cif").write_text(f"mock structure {i}")
        
        split = TemporalSimilarityStratifiedSplit(
            work_dir=str(tmp_path / "work")
        )
        
        context = SplitContext(dataset_t1=ds_t1, structures_dir=struct_dir)
        
        with patch('profuse.data.split.build_uid_structure_symlink_dir'):
            result = split.split(ds_t0, context)
            
            # Should succeed but only structure-based proteins in some subsets
            assert result.train is not None
            assert result.test is not None
    
    def test_all_proteins_same_category(self, tmp_path):
        """Test when all test proteins fall into same category."""
        ds_t0 = ProteinDataset()
        ds_t1 = ProteinDataset()
        
        # All brand new proteins (will all be NK)
        for i in range(5):
            record = ProteinRecord(
                uid=f"P{i:05d}",
                sequence=f"SEQ{i}",
                structures={
                    f"pdb:1ABC{chr(65+i)}:A": StructureInfo(
                        source="pdb",
                        structure_id=f"1ABC{chr(65+i)}",
                        chain="A"
                    )
                },
                go_annotations=[GOAnnotation(term_id="GO:0000001", aspect="BPO", evidence_code=["EXP"])]
            )
            ds_t1.add_record(record)
        
        struct_dir = tmp_path / "structures"
        struct_dir.mkdir()
        for i in range(5):
            (struct_dir / f"1ABC{chr(65+i)}.cif").write_text(f"mock {i}")
        
        split = TemporalSimilarityStratifiedSplit(
            work_dir=str(tmp_path / "work")
        )
        
        context = SplitContext(dataset_t1=ds_t1, structures_dir=struct_dir)
        
        with patch('profuse.data.split.build_uid_structure_symlink_dir'):
            result = split.split(ds_t0, context)
            
            # All should be in test (brand new)
            assert len(result.test.records) == 5
            
            # One category should have all proteins, others empty
            categories_with_proteins = [
                name for name, ds in result.test_subsets.items()
                if len(ds.records) > 0
            ]
            assert len(categories_with_proteins) >= 1


class TestSequenceSimilaritySplit:
    """Test the SequenceSimilaritySplit class."""
    
    @pytest.fixture
    def sample_dataset(self):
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
            "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
            "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
            "COMPLETELYDIFFERENTSEQUENCE",
            "COMPLETELYDIFFERENTSEQUENCE",
            "COMPLETELYDIFFERENTSEQUENCE",
            "ANOTHERRANDOMSEQUENCE",
            "ANOTHERRANDOMSEQUENCE",
            "ANOTHERRANDOMSEQUENCE",
            "ANXYZOTHER2XYAAAZ",
            "ANXYZOTHER2XYAAAZ",
            "ANXYZOTHER2XYAAAZ",
            "ANXYZOTHER2XYAAAZ"
        ]
        
        for i, seq in enumerate(sequences):
            record = ProteinRecord(
                uid=f"P{i:05d}",
                sequence=seq,
                go_annotations=[GOAnnotation(term_id="GO:0008152", aspect="BPO", evidence_code=["EXP"])]
            )
            dataset.add_record(record)
        
        return dataset
    
    def test_sequence_similarity_split_initialization(self):
        """Test SequenceSimilaritySplit initialization."""
        thresholds = [0.4, 0.5, 0.7]
        split = SequenceSimilaritySplit(thresholds)
        
        assert split.split_type == SplitType.SEQUENCE_SIMILARITY
        assert split.thresholds == thresholds
        assert split.max_threshold == 0.7
        assert split.n_jobs == 8
        
    def test_sequence_similarity_split_custom_parameters(self):
        """Test SequenceSimilaritySplit with custom parameters."""
        thresholds = [0.3, 0.6, 0.9]
        split = SequenceSimilaritySplit(
            thresholds=thresholds,
            test_ratio=0.2,
            val_ratio=0.15,
            seed=123,
            n_jobs=4
        )
        
        assert split.thresholds == [0.3, 0.6, 0.9]
        assert split.max_threshold == 0.9
        assert split.test_ratio == 0.2
        assert split.val_ratio == 0.15
        assert split.seed == 123
        assert split.n_jobs == 4
    
    def test_sequence_similarity_split_empty_thresholds(self):
        """Test that empty thresholds raise ValueError."""
        with pytest.raises(ValueError, match="thresholds must be non-empty"):
            SequenceSimilaritySplit(thresholds=[])
    
    @patch('profuse.data.split.cdhit_wrapper')
    @patch('profuse.data.split.filter_by_similarity')
    def test_sequence_similarity_split_success(self, mock_filter, mock_cdhit, sample_dataset):
        """Test successful sequence similarity split."""
        # Mock cdhit_wrapper to return 10 clusters (enough for split)
        num_clusters = 10
        mock_cdhit.return_value = (
            {f"P{i:05d}": i % num_clusters for i in range(19)},
            {i: [f"P{j:05d}" for j in range(19) if j % num_clusters == i] for i in range(num_clusters)}
        )
        
        # Mock filter_by_similarity to return different sets for different thresholds
        def filter_side_effect(train_seqs, test_seqs, threshold, n_jobs):
            if threshold == 0.4:
                return ["P00000", "P00001", "P00002"]
            elif threshold == 0.5:
                return ["P00000", "P00001"]
            return []
        
        mock_filter.side_effect = filter_side_effect

        thresholds = [0.4, 0.5]
        split = SequenceSimilaritySplit(thresholds, test_ratio=0.2, val_ratio=0.1)
        
        result = split.split(sample_dataset)
        
        # Check datasets are populated
        assert result.train is not None
        assert result.val is not None
        assert result.test is not None
        
        assert len(result.train.records) > 0
        assert len(result.test.records) > 0
        
        # Check that cdhit was called once
        mock_cdhit.assert_called_once()
        
        # Check that filter was called for each threshold
        assert mock_filter.call_count == 2
        
        # Check test subsets exist
        assert "lt_40" in result.test_subsets
        assert "lt_50" in result.test_subsets
        
        # Check metadata is stored
        for uid, rec in result.test.records.items():
            assert "splits" in rec.metadata
            assert "sequence_similarity" in rec.metadata["splits"]
            
            split_meta = rec.metadata["splits"]["sequence_similarity"]
            assert "thresholds" in split_meta
            assert "min_threshold" in split_meta
            assert "max_threshold" in split_meta
            assert split_meta["max_threshold"] == 0.5
    
    @patch('profuse.data.split.cdhit_wrapper')
    def test_sequence_similarity_split_insufficient_clusters(self, mock_cdhit, sample_dataset):
        """Test that insufficient clusters raise ValueError."""
        # Mock to return only 2 clusters (need at least 3)
        mock_cdhit.return_value = (
            {f"P{i:05d}": i % 2 for i in range(19)},
            {i: [f"P{j:05d}" for j in range(19) if j % 2 == i] for i in range(2)}
        )
        
        split = SequenceSimilaritySplit(thresholds=[0.5])
        
        with pytest.raises(ValueError, match="Not enough clusters"):
            split.split(sample_dataset)
    
    @patch('profuse.data.split.cdhit_wrapper')
    @patch('profuse.data.split.filter_by_similarity')
    def test_sequence_similarity_split_disjointness(self, mock_filter, mock_cdhit, sample_dataset):
        """Test that train/val/test are disjoint."""
        # Create 10 clusters with enough proteins
        num_clusters = 10
        mock_cdhit.return_value = (
            {f"P{i:05d}": i % num_clusters for i in range(19)},
            {i: [f"P{j:05d}" for j in range(19) if j % num_clusters == i] for i in range(num_clusters)}
        )
        
        # Mock filter should return proteins ONLY from test clusters (not train/val)
        # After cluster split with test_ratio=0.2, val_ratio=0.1:
        # - 7 clusters go to train (70%)
        # - 1 cluster to val (10%)
        # - 2 clusters to test (20%)
        # Let's ensure filter returns only from potential test proteins
        def filter_side_effect(train_seqs, test_seqs, threshold, n_jobs):
            # Return subset of test_seqs keys (which are already disjoint from train)
            test_ids = list(test_seqs.keys())
            return test_ids[:min(5, len(test_ids))]
        
        mock_filter.side_effect = filter_side_effect
        
        split = SequenceSimilaritySplit(thresholds=[0.5], test_ratio=0.2, val_ratio=0.1)
        result = split.split(sample_dataset)
        
        train_ids = set(result.train.get_protein_ids())
        val_ids = set(result.val.get_protein_ids())
        test_ids = set(result.test.get_protein_ids())
        
        assert train_ids.isdisjoint(val_ids), "Train and val should be disjoint"
        assert train_ids.isdisjoint(test_ids), "Train and test should be disjoint"
        assert val_ids.isdisjoint(test_ids), "Val and test should be disjoint"

    @patch('profuse.data.split.cdhit_wrapper')
    @patch('profuse.data.split.filter_by_similarity')
    def test_sequence_similarity_split_deterministic(self, mock_filter, mock_cdhit, sample_dataset):
        """Test that split is deterministic with same seed."""
        num_clusters = 10
        mock_cdhit.return_value = (
            {f"P{i:05d}": i % num_clusters for i in range(19)},
            {i: [f"P{j:05d}" for j in range(19) if j % num_clusters == i] for i in range(num_clusters)}
        )
        mock_filter.return_value = [f"P{i:05d}" for i in range(0, 5)]
        
        split1 = SequenceSimilaritySplit(thresholds=[0.5], test_ratio=0.2, val_ratio=0.1, seed=42)
        result1 = split1.split(sample_dataset)
        
        mock_cdhit.reset_mock()
        mock_filter.reset_mock()
        
        mock_cdhit.return_value = (
            {f"P{i:05d}": i % num_clusters for i in range(19)},
            {i: [f"P{j:05d}" for j in range(19) if j % num_clusters == i] for i in range(num_clusters)}
        )
        mock_filter.return_value = [f"P{i:05d}" for i in range(0, 5)]
        
        split2 = SequenceSimilaritySplit(thresholds=[0.5], test_ratio=0.2, val_ratio=0.1, seed=42)
        result2 = split2.split(sample_dataset)

        # Results should be identical
        assert sorted(result1.train.get_protein_ids()) == sorted(result2.train.get_protein_ids())
        assert sorted(result1.val.get_protein_ids()) == sorted(result2.val.get_protein_ids())
        assert sorted(result1.test.get_protein_ids()) == sorted(result2.test.get_protein_ids())
    
    @patch('profuse.data.split.cdhit_wrapper')
    @patch('profuse.data.split.filter_by_similarity')
    def test_sequence_similarity_split_subset_hierarchy(self, mock_filter, mock_cdhit, sample_dataset):
        """Test that lower thresholds are subsets of higher thresholds."""
        num_clusters = 10
        mock_cdhit.return_value = (
            {f"P{i:05d}": i % num_clusters for i in range(19)},
            {i: [f"P{j:05d}" for j in range(19) if j % num_clusters == i] for i in range(num_clusters)}
        )
        
        # Mock filter to return progressively smaller sets
        def filter_side_effect(train_seqs, test_seqs, threshold, n_jobs):
            if threshold == 0.3:
                return ["P00000", "P00001", "P00002", "P00003"]
            elif threshold == 0.5:
                return ["P00000", "P00001", "P00002"]
            elif threshold == 0.7:
                return ["P00000", "P00001"]
            return []
        
        mock_filter.side_effect = filter_side_effect
        
        split = SequenceSimilaritySplit(thresholds=[0.3, 0.5, 0.7], test_ratio=0.2, val_ratio=0.1)
        result = split.split(sample_dataset)
        
        # Check that lower thresholds contain more proteins
        lt_30_ids = set(result.test_subsets["lt_30"].get_protein_ids())
        lt_50_ids = set(result.test_subsets["lt_50"].get_protein_ids())
        lt_70_ids = set(result.test_subsets["lt_70"].get_protein_ids())
        
        assert lt_70_ids.issubset(lt_50_ids), "lt_70 should be subset of lt_50"
        assert lt_50_ids.issubset(lt_30_ids), "lt_50 should be subset of lt_30"


class TestStructuralSimilaritySplit:
    """Test the StructuralSimilaritySplit class."""
    
    @pytest.fixture
    def sample_dataset(self):
        """Create a sample dataset with structure information."""
        dataset = ProteinDataset()
        
        # Add proteins with structures - use simple structure IDs
        for i in range(20):
            struct_id = f"1ABC{chr(65+i%5)}"  # 1ABCA, 1ABCB, etc.
            record = ProteinRecord(
                uid=f"P{i:05d}",
                sequence=f"SEQUENCE{i}",
                structures={
                    f"pdb:{struct_id}:{chr(65+i%5)}": StructureInfo(
                        source="pdb",
                        structure_id=struct_id,
                        chain=chr(65+i%5)
                    )
                },
                go_annotations=[GOAnnotation(term_id="GO:0008152", aspect="BPO", evidence_code=["EXP"])]
            )
            dataset.add_record(record)
        
        return dataset
    
    @pytest.fixture
    def mock_foldseek(self, tmp_path):
        """Create a mock FoldseekBaseline."""
        from profuse.models.baselines.foldseek import FoldseekBaseline
        
        work_dir = tmp_path / "foldseek"
        work_dir.mkdir()
        
        foldseek = FoldseekBaseline(work_dir=str(work_dir))
        
        # Mock methods
        foldseek.train = MagicMock()
        foldseek.max_similarity_to_train = MagicMock(return_value={
            f"P{i:05d}": float(i % 10) / 10.0 for i in range(20)
        })
        
        return foldseek
    
    @pytest.fixture
    def structures_dir(self, tmp_path, sample_dataset):
        """Create temporary structure files matching the dataset."""
        struct_dir = tmp_path / "structures"
        struct_dir.mkdir()
        
        # Create structure files for each protein
        for uid, rec in sample_dataset.records.items():
            if rec.structures:
                for struct_info in rec.structures.values():
                    # Use just the structure_id (e.g., "1ABCA") as filename
                    struct_file = struct_dir / f"{struct_info.structure_id}.cif"
                    struct_file.write_text(f"mock structure for {uid}")
        
        return struct_dir
    
    def test_structural_similarity_split_initialization(self, mock_foldseek):
        """Test StructuralSimilaritySplit initialization."""
        thresholds = [0.3, 0.5, 0.7]
        split = StructuralSimilaritySplit(thresholds, mock_foldseek)
        
        assert split.split_type == SplitType.STRUCTURAL_SIMILARITY
        assert split.thresholds == thresholds
        assert split.max_threshold == 0.7
        assert split.foldseek == mock_foldseek
        assert split.num_workers == 8
        assert split.query_suffix == ".cif"
    
    def test_structural_similarity_split_custom_parameters(self, mock_foldseek):
        """Test StructuralSimilaritySplit with custom parameters."""
        thresholds = [0.2, 0.6, 0.8]
        split = StructuralSimilaritySplit(
            thresholds=thresholds,
            foldseek=mock_foldseek,
            test_ratio=0.25,
            val_ratio=0.2,
            seed=999,
            num_workers=4,
            query_suffix=".pdb"
        )
        
        assert split.thresholds == [0.2, 0.6, 0.8]
        assert split.max_threshold == 0.8
        assert split.test_ratio == 0.25
        assert split.val_ratio == 0.2
        assert split.seed == 999
        assert split.num_workers == 4
        assert split.query_suffix == ".pdb"
    
    def test_structural_similarity_split_empty_thresholds(self, mock_foldseek):
        """Test that empty thresholds raise ValueError."""
        with pytest.raises(ValueError, match="thresholds must be non-empty"):
            StructuralSimilaritySplit(thresholds=[], foldseek=mock_foldseek)
    
    def test_structural_similarity_split_missing_context(self, mock_foldseek, sample_dataset):
        """Test that missing context raises ValueError."""
        split = StructuralSimilaritySplit(thresholds=[0.5], foldseek=mock_foldseek)
        
        # No context
        with pytest.raises(ValueError, match="requires context.structures_dir"):
            split.split(sample_dataset, context=None)
        
        # Context without structures_dir
        with pytest.raises(ValueError, match="requires context.structures_dir"):
            split.split(sample_dataset, context=SplitContext())
    
    @patch('profuse.data.split.build_uid_structure_symlink_dir')
    def test_structural_similarity_split_success(
        self, mock_build_symlinks, mock_foldseek, sample_dataset, structures_dir
    ):
        """Test successful structural similarity split."""
        split = StructuralSimilaritySplit(
            thresholds=[0.3, 0.5, 0.7],
            foldseek=mock_foldseek,
            test_ratio=0.3,
            val_ratio=0.2
        )
        
        context = SplitContext(structures_dir=structures_dir)
        result = split.split(sample_dataset, context)
        
        # Check datasets are populated
        assert result.train is not None
        assert result.val is not None
        assert result.test is not None
        
        assert len(result.train.records) > 0
        assert len(result.test.records) > 0
        
        # Check that foldseek methods were called
        assert mock_foldseek.train.called
        assert mock_foldseek.max_similarity_to_train.called
        
        # Check that symlink builder was called
        assert mock_build_symlinks.call_count == 2  # once for train, once for test
        
        # Check test subsets exist
        assert "lt_30" in result.test_subsets
        assert "lt_50" in result.test_subsets
        assert "lt_70" in result.test_subsets
        
        # Check metadata is stored
        for uid, rec in result.test.records.items():
            assert "splits" in rec.metadata
            assert "structural_similarity" in rec.metadata["splits"]
            
            split_meta = rec.metadata["splits"]["structural_similarity"]
            assert "struct_max_to_train" in split_meta
            assert "thresholds" in split_meta
            assert "min_threshold" in split_meta
            assert "max_threshold" in split_meta
            assert split_meta["max_threshold"] == 0.7
    
    @patch('profuse.data.split.build_uid_structure_symlink_dir')
    def test_structural_similarity_split_disjointness(
        self, mock_build_symlinks, mock_foldseek, sample_dataset, structures_dir
    ):
        """Test that train/val/test are disjoint."""
        split = StructuralSimilaritySplit(
            thresholds=[0.5],
            foldseek=mock_foldseek,
            test_ratio=0.3,
            val_ratio=0.2
        )
        
        context = SplitContext(structures_dir=structures_dir)
        result = split.split(sample_dataset, context)
        
        train_ids = set(result.train.get_protein_ids())
        val_ids = set(result.val.get_protein_ids())
        test_ids = set(result.test.get_protein_ids())
        
        assert train_ids.isdisjoint(val_ids), "Train and val should be disjoint"
        assert train_ids.isdisjoint(test_ids), "Train and test should be disjoint"
        assert val_ids.isdisjoint(test_ids), "Val and test should be disjoint"
    
    @patch('profuse.data.split.build_uid_structure_symlink_dir')
    def test_structural_similarity_split_deterministic(
        self, mock_build_symlinks, tmp_path, sample_dataset, structures_dir
    ):
        """Test that split is deterministic with same seed."""
        from profuse.models.baselines.foldseek import FoldseekBaseline
        
        # Create fresh foldseek instances
        work_dir1 = tmp_path / "foldseek1"
        work_dir1.mkdir()
        foldseek1 = FoldseekBaseline(work_dir=str(work_dir1))
        foldseek1.train = MagicMock()
        foldseek1.max_similarity_to_train = MagicMock(return_value={
            f"P{i:05d}": 0.5 for i in range(20)
        })
        
        split1 = StructuralSimilaritySplit(thresholds=[0.5], foldseek=foldseek1, seed=42)
        context1 = SplitContext(structures_dir=structures_dir)
        result1 = split1.split(sample_dataset, context1)
        
        # Second run
        work_dir2 = tmp_path / "foldseek2"
        work_dir2.mkdir()
        foldseek2 = FoldseekBaseline(work_dir=str(work_dir2))
        foldseek2.train = MagicMock()
        foldseek2.max_similarity_to_train = MagicMock(return_value={
            f"P{i:05d}": 0.5 for i in range(20)
        })
        
        split2 = StructuralSimilaritySplit(thresholds=[0.5], foldseek=foldseek2, seed=42)
        context2 = SplitContext(structures_dir=structures_dir)
        result2 = split2.split(sample_dataset, context2)
        
        assert sorted(result1.train.get_protein_ids()) == sorted(result2.train.get_protein_ids())
        assert sorted(result1.val.get_protein_ids()) == sorted(result2.val.get_protein_ids())
        assert sorted(result1.test.get_protein_ids()) == sorted(result2.test.get_protein_ids())
    
    @patch('profuse.data.split.build_uid_structure_symlink_dir')
    def test_structural_similarity_split_subset_hierarchy(
        self, mock_build_symlinks, mock_foldseek, sample_dataset, structures_dir
    ):
        """Test that lower thresholds contain subsets of higher thresholds."""
        # Mock max_similarity_to_train to return various values
        mock_foldseek.max_similarity_to_train = MagicMock(return_value={
            f"P{i:05d}": float(i % 10) / 10.0 for i in range(20)
        })
        
        split = StructuralSimilaritySplit(
            thresholds=[0.3, 0.5, 0.7],
            foldseek=mock_foldseek
        )
        
        context = SplitContext(structures_dir=structures_dir)
        result = split.split(sample_dataset, context)
        
        # Check that lower thresholds have fewer proteins
        lt_30_count = len(result.test_subsets["lt_30"].records)
        lt_50_count = len(result.test_subsets["lt_50"].records)
        lt_70_count = len(result.test_subsets["lt_70"].records)
        
        # lt_30 should have fewest (only those with lddt < 0.3)
        # lt_50 should have more (lddt < 0.5)
        # lt_70 should have most (lddt < 0.7)
        assert lt_30_count <= lt_50_count <= lt_70_count
    
    @patch('profuse.data.split.build_uid_structure_symlink_dir')
    def test_structural_similarity_split_no_structures(
        self, mock_build_symlinks, mock_foldseek, structures_dir
    ):
        """Test behavior when dataset has no proteins with structures."""
        # Create dataset without structures
        dataset = ProteinDataset()
        for i in range(10):
            record = ProteinRecord(
                uid=f"P{i:05d}",
                sequence=f"SEQ{i}"
            )
            dataset.add_record(record)
        
        split = StructuralSimilaritySplit(thresholds=[0.5], foldseek=mock_foldseek)
        context = SplitContext(structures_dir=structures_dir)
        
        # Should raise error when no proteins have structures
        with pytest.raises(RuntimeError, match="No proteins.*have matching structures"):
            split.split(dataset, context)


class TestSplitLabelPolicy:
    """Test the SplitLabelPolicy metadata management."""
    
    def test_ensure_metadata_creates_dict(self):
        """Test that ensure_metadata creates metadata dict if missing."""
        record = ProteinRecord(uid="P00001")
        
        # Ensure metadata is created
        metadata = SplitLabelPolicy.ensure_metadata(record)
        
        assert isinstance(metadata, dict)
        assert hasattr(record, "metadata")
        assert record.metadata is metadata
    
    def test_ensure_metadata_preserves_existing(self):
        """Test that ensure_metadata preserves existing metadata."""
        record = ProteinRecord(uid="P00001")
        record.metadata = {"existing": "data"}
        
        metadata = SplitLabelPolicy.ensure_metadata(record)
        
        assert metadata["existing"] == "data"
    
    def test_get_split_namespace_creates_structure(self):
        """Test that get_split_namespace creates proper structure."""
        record = ProteinRecord(uid="P00001")
        
        namespace = SplitLabelPolicy.get_split_namespace(record, SplitType.RANDOM)
        
        assert "splits" in record.metadata
        assert "random" in record.metadata["splits"]
        assert record.metadata["splits"]["random"] is namespace
    
    def test_mark_dataset_backward_compat(self):
        """Test that mark_dataset sets backward-compatible split key."""
        dataset = ProteinDataset()
        record = ProteinRecord(uid="P00001")
        dataset.add_record(record)
        
        SplitLabelPolicy.mark_dataset(dataset, SplitType.RANDOM, "train")
        
        # Check backward-compatible key
        assert record.metadata["split"] == "train"
        
        # Check namespaced key
        assert record.metadata["splits"]["random"]["partition"] == "train"
    
    def test_mark_dataset_with_subset(self):
        """Test that mark_dataset handles subset names."""
        dataset = ProteinDataset()
        record = ProteinRecord(uid="P00001")
        dataset.add_record(record)
        
        SplitLabelPolicy.mark_dataset(
            dataset, SplitType.SEQUENCE_SIMILARITY, "test", subset="lt_50"
        )
        
        assert record.metadata["split"] == "test"
        assert record.metadata["splits"]["sequence_similarity"]["partition"] == "test"
        assert record.metadata["splits"]["sequence_similarity"]["subset"] == "lt_50"


class TestSplitContext:
    """Test SplitContext dataclass."""
    
    def test_context_defaults(self):
        """Test that SplitContext has correct defaults."""
        context = SplitContext()
        
        assert context.dataset_t1 is None
        assert context.dataset_t2 is None
        assert context.structures_dir is None
    
    def test_context_with_datasets(self):
        """Test SplitContext with datasets."""
        ds1 = ProteinDataset()
        ds2 = ProteinDataset()
        
        context = SplitContext(dataset_t1=ds1, dataset_t2=ds2)
        
        assert context.dataset_t1 is ds1
        assert context.dataset_t2 is ds2
    
    def test_context_with_structures_dir(self, tmp_path):
        """Test SplitContext with structures directory."""
        struct_dir = tmp_path / "structures"
        struct_dir.mkdir()
        
        context = SplitContext(structures_dir=struct_dir)
        
        assert context.structures_dir == struct_dir


class TestSplitSaveOptions:
    """Test SplitSaveOptions configuration."""
    
    def test_save_options_defaults(self, tmp_path):
        """Test default values for SplitSaveOptions."""
        opts = SplitSaveOptions(output_path=tmp_path)
        
        assert opts.protein_ids is True
        assert opts.annotations is False
        assert opts.sequences is False
        assert opts.annotation_format == "json"
    
    def test_save_options_custom(self, tmp_path):
        """Test custom SplitSaveOptions."""
        opts = SplitSaveOptions(
            output_path=tmp_path,
            protein_ids=False,
            annotations=True,
            sequences=True,
            annotation_format="cafa5"
        )
        
        assert opts.protein_ids is False
        assert opts.annotations is True
        assert opts.sequences is True
        assert opts.annotation_format == "cafa5"


class TestSplitResult:
    """Test SplitResult dataclass."""
    
    def test_split_result_structure(self):
        """Test SplitResult contains all required fields."""
        train = ProteinDataset()
        val = ProteinDataset()
        test = ProteinDataset()
        subsets = {"subset1": ProteinDataset()}
        
        result = SplitResult(
            train=train,
            val=val,
            test=test,
            test_subsets=subsets
        )
        
        assert result.train is train
        assert result.val is val
        assert result.test is test
        assert result.test_subsets is subsets


class TestBaseSplitThreeWaySplit:
    """Test BaseSplit three_way_split_ids method."""
    
    def test_three_way_split_basic(self):
        """Test basic three-way splitting."""
        ids = [f"P{i:05d}" for i in range(100)]
        
        train, val, test = BaseSplitStrategy.three_way_split_ids(
            ids, test_ratio=0.2, val_ratio=0.1, seed=42
        )
        
        # Check all splits are disjoint
        assert set(train).isdisjoint(set(val))
        assert set(train).isdisjoint(set(test))
        assert set(val).isdisjoint(set(test))
        
        # Check total count preserved
        assert len(train) + len(val) + len(test) == len(ids)
        
        # Check approximate ratios
        assert len(test) == pytest.approx(20, abs=2)
        assert len(val) == pytest.approx(10, abs=2)
    
    def test_three_way_split_deterministic(self):
        """Test that three_way_split_ids is deterministic."""
        ids = [f"P{i:05d}" for i in range(50)]
        
        train1, val1, test1 = BaseSplitStrategy.three_way_split_ids(
            ids, test_ratio=0.2, val_ratio=0.1, seed=123
        )
        
        train2, val2, test2 = BaseSplitStrategy.three_way_split_ids(
            ids, test_ratio=0.2, val_ratio=0.1, seed=123
        )
        
        assert sorted(train1) == sorted(train2)
        assert sorted(val1) == sorted(val2)
        assert sorted(test1) == sorted(test2)
    
    def test_three_way_split_zero_ratios(self):
        """Test three_way_split_ids with zero ratios."""
        ids = [f"P{i:05d}" for i in range(50)]
        
        train, val, test = BaseSplitStrategy.three_way_split_ids(
            ids, test_ratio=0.0, val_ratio=0.0, seed=42
        )
        
        assert len(train) == 50
        assert len(val) == 0
        assert len(test) == 0
    
    def test_three_way_split_too_small(self):
        """Test error when dataset is too small."""
        ids = ["P00001", "P00002"]  # Only 2 proteins
        
        with pytest.raises(ValueError, match="Dataset too small to split"):
            BaseSplitStrategy.three_way_split_ids(
                ids, test_ratio=0.2, val_ratio=0.1, seed=42
            )


class TestSplitArtifactWriter:
    """Test SplitArtifactWriter functionality."""
    
    @pytest.fixture
    def sample_result(self):
        """Create a sample SplitResult."""
        train = ProteinDataset()
        train.add_record(ProteinRecord(
            uid="P00001",
            sequence="MKTVRQERLK",
            go_annotations=[GOAnnotation(term_id="GO:0008152", aspect="BPO", evidence_code=["EXP"])]
        ))
        
        val = ProteinDataset()
        val.add_record(ProteinRecord(uid="P00002", sequence="MKLIVT"))
        
        test = ProteinDataset()
        test.add_record(ProteinRecord(uid="P00003", sequence="MKRAND"))
        
        subsets = {
            "subset1": ProteinDataset()
        }
        subsets["subset1"].add_record(ProteinRecord(uid="P00003"))
        
        return SplitResult(train=train, val=val, test=test, test_subsets=subsets)
    
    def test_save_part_protein_ids(self, sample_result, tmp_path):
        """Test save_part for protein IDs."""
        opts = SplitSaveOptions(
            output_path=tmp_path,
            protein_ids=True,
            annotations=False,
            sequences=False
        )
        
        SplitArtifactWriter.save_part(
            sample_result.train, tmp_path, "train", opts
        )
        
        assert (tmp_path / "train.txt").exists()
        content = (tmp_path / "train.txt").read_text()
        assert "P00001" in content
    
    def test_save_part_sequences(self, sample_result, tmp_path):
        """Test save_part for sequences."""
        opts = SplitSaveOptions(
            output_path=tmp_path,
            protein_ids=False,
            annotations=False,
            sequences=True
        )
        
        SplitArtifactWriter.save_part(
            sample_result.train, tmp_path, "train", opts
        )
        
        assert (tmp_path / "train_sequences.fasta").exists()
        content = (tmp_path / "train_sequences.fasta").read_text()
        assert ">P00001" in content
        assert "MKTVRQERLK" in content
    
    @patch('profuse.data.split.write_cafa5')
    def test_save_part_cafa5(self, mock_cafa5, sample_result, tmp_path):
        """Test save_part with CAFA5 format."""
        opts = SplitSaveOptions(
            output_path=tmp_path,
            protein_ids=False,
            annotations=True,
            sequences=False,
            annotation_format="cafa5"
        )
        
        SplitArtifactWriter.save_part(
            sample_result.train, tmp_path, "train", opts
        )
        
        mock_cafa5.assert_called_once()
    
    @patch('profuse.data.split.write_pdbch')
    def test_save_part_pdbch(self, mock_pdbch, sample_result, tmp_path):
        """Test save_part with PDBCH format."""
        opts = SplitSaveOptions(
            output_path=tmp_path,
            protein_ids=False,
            annotations=True,
            sequences=False,
            annotation_format="pdbch"
        )
        
        SplitArtifactWriter.save_part(
            sample_result.train, tmp_path, "train", opts
        )
        
        mock_pdbch.assert_called_once()
    
    def test_save_complete_result(self, sample_result, tmp_path):
        """Test saving complete SplitResult."""
        opts = SplitSaveOptions(
            output_path=tmp_path,
            protein_ids=True,
            annotations=False,
            sequences=False
        )
        
        SplitArtifactWriter.save(sample_result, opts)
        
        # Check all files created
        assert (tmp_path / "train.txt").exists()
        assert (tmp_path / "val.txt").exists()
        assert (tmp_path / "test.txt").exists()
        assert (tmp_path / "test_subset1.txt").exists()


class TestTemporalSplitExpTerms:
    """Test TemporalSplit _exp_terms_by_aspect method."""
    
    def test_exp_terms_filtering(self):
        """Test that only EXP evidence codes are extracted."""
        dataset = ProteinDataset()
        record = ProteinRecord(
            uid="P00001",
            go_annotations=[
                GOAnnotation(term_id="GO:0001", aspect="BPO", evidence_code=["EXP"]),
                GOAnnotation(term_id="GO:0002", aspect="MFO", evidence_code=["IEA"]),
                GOAnnotation(term_id="GO:0003", aspect="BPO", evidence_code=["TAS"]),
                GOAnnotation(term_id="GO:0004", aspect="CCO", evidence_code=["IDA"]),
            ]
        )
        dataset.add_record(record)
        
        ts = TemporalSplit()
        result = ts._exp_terms_by_aspect(dataset.records)
        
        assert "P00001" in result
        assert "GO:0001" in result["P00001"]["BPO"]  # EXP
        assert "GO:0002" not in result["P00001"]["MFO"]  # IEA excluded
        assert "GO:0003" in result["P00001"]["BPO"]  # TAS (in EXP_CODES)
        assert "GO:0004" in result["P00001"]["CCO"]  # IDA (in EXP_CODES)
    
    def test_exp_terms_aspect_separation(self):
        """Test that terms are properly separated by aspect."""
        dataset = ProteinDataset()
        record = ProteinRecord(
            uid="P00001",
            go_annotations=[
                GOAnnotation(term_id="GO:0001", aspect="BPO", evidence_code=["EXP"]),
                GOAnnotation(term_id="GO:0002", aspect="MFO", evidence_code=["EXP"]),
                GOAnnotation(term_id="GO:0003", aspect="CCO", evidence_code=["EXP"]),
            ]
        )
        dataset.add_record(record)
        
        ts = TemporalSplit()
        result = ts._exp_terms_by_aspect(dataset.records)
        
        assert "GO:0001" in result["P00001"]["BPO"]
        assert "GO:0001" not in result["P00001"]["MFO"]
        assert "GO:0001" not in result["P00001"]["CCO"]
        
        assert "GO:0002" in result["P00001"]["MFO"]
        assert "GO:0003" in result["P00001"]["CCO"]


class TestLoadDataset:
    """Test load_dataset utility function."""
    
    def test_load_json_dataset(self, tmp_path):
        """Test loading JSON format dataset."""
        dataset = ProteinDataset()
        record = ProteinRecord(uid="P00001", sequence="TEST")
        dataset.add_record(record)
        
        dataset_path = tmp_path / "test.json"
        dataset.save(dataset_path)
        
        loaded = load_dataset(dataset_path)
        
        assert isinstance(loaded, ProteinDataset)
        assert "P00001" in loaded.records
        assert loaded.records["P00001"].sequence == "TEST"

    def test_load_parquet_dataset(self, tmp_path):
        """Test loading Parquet format dataset."""
        dataset = ProteinDataset()
        record = ProteinRecord(uid="P00001", sequence="TEST")
        dataset.add_record(record)

        dataset_path = tmp_path / "test.parquet"
        dataset.save(dataset_path, fmt="parquet")

        loaded = load_dataset(dataset_path)

        assert isinstance(loaded, ProteinDataset)
        assert "P00001" in loaded.records
        assert loaded.records["P00001"].sequence == "TEST"


class TestRunnerConfig:
    """Test RunnerConfig dataclass."""
    
    def test_runner_config_defaults(self):
        """Test RunnerConfig default values."""
        cfg = RunnerConfig(
            dataset_path="path/to/dataset.json",
            output_path="path/to/output"
        )
        
        assert cfg.dataset_path_t1 is None
        assert cfg.dataset_path_t2 is None
        assert cfg.structures_dir is None
        assert cfg.protein_ids is True
        assert cfg.annotations is False
        assert cfg.sequences is False
        assert cfg.annotation_format == "json"
    
    def test_runner_config_custom(self):
        """Test RunnerConfig with custom values."""
        cfg = RunnerConfig(
            dataset_path="path/to/dataset.json",
            output_path="path/to/output",
            dataset_path_t1="path/to/t1.json",
            dataset_path_t2="path/to/t2.json",
            structures_dir="path/to/structures",
            protein_ids=False,
            annotations=True,
            sequences=True,
            annotation_format="cafa5"
        )
        
        assert cfg.dataset_path_t1 == "path/to/t1.json"
        assert cfg.dataset_path_t2 == "path/to/t2.json"
        assert cfg.structures_dir == "path/to/structures"
        assert cfg.protein_ids is False
        assert cfg.annotations is True
        assert cfg.annotation_format == "cafa5"


class TestSequenceSimilarityEdgeCases:
    """Test edge cases for SequenceSimilaritySplit."""
    
    @pytest.fixture
    def minimal_dataset(self):
        """Create minimal dataset."""
        dataset = ProteinDataset()
        for i in range(3):
            dataset.add_record(ProteinRecord(
                uid=f"P{i:05d}",
                sequence=f"SEQ{i}"
            ))
        return dataset
    
    def test_insufficient_sequences(self):
        """Test error with insufficient sequences."""
        dataset = ProteinDataset()
        dataset.add_record(ProteinRecord(uid="P00001", sequence="SEQ1"))
        dataset.add_record(ProteinRecord(uid="P00002", sequence="SEQ2"))
        
        split = SequenceSimilaritySplit(thresholds=[0.5])
        
        with pytest.raises(ValueError, match="Not enough sequences to split"):
            split.split(dataset)
    
class TestStructuralSimilarityEdgeCases:
    """Test edge cases for StructuralSimilaritySplit."""
    
    @pytest.fixture
    def dataset_no_structures(self):
        """Create dataset without structures."""
        dataset = ProteinDataset()
        for i in range(10):
            dataset.add_record(ProteinRecord(
                uid=f"P{i:05d}",
                sequence=f"SEQ{i}"
            ))
        return dataset
    
    @pytest.fixture
    def mock_foldseek_for_edge_cases(self, tmp_path):
        """Create a mock FoldseekBaseline for edge case tests."""
        from profuse.models.baselines.foldseek import FoldseekBaseline
        
        work_dir = tmp_path / "foldseek"
        work_dir.mkdir()
        
        foldseek = FoldseekBaseline(work_dir=str(work_dir))
        
        # Mock methods
        foldseek.train = MagicMock()
        foldseek.max_similarity_to_train = MagicMock(return_value={})
        
        return foldseek
    
    def test_missing_structures_dir_in_context(self, mock_foldseek_for_edge_cases):
        """Test error when structures_dir missing in context."""
        dataset = ProteinDataset()
        dataset.add_record(ProteinRecord(uid="P00001"))
        
        split = StructuralSimilaritySplit(thresholds=[0.5], foldseek=mock_foldseek_for_edge_cases)
        
        with pytest.raises(ValueError, match="requires context.structures_dir"):
            split.split(dataset, context=SplitContext())
    
    @patch('profuse.data.split.build_uid_structure_symlink_dir')
    def test_all_proteins_filtered_out(
        self, mock_build_symlinks, mock_foldseek_for_edge_cases, dataset_no_structures, tmp_path
    ):
        """Test when no proteins have structures."""
        struct_dir = tmp_path / "structures"
        struct_dir.mkdir()
        
        split = StructuralSimilaritySplit(thresholds=[0.5], foldseek=mock_foldseek_for_edge_cases)
        context = SplitContext(structures_dir=struct_dir)
        
        with pytest.raises(RuntimeError, match="No proteins.*have matching structures"):
            split.split(dataset_no_structures, context)
