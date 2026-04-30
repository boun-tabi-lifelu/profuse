"""Tests for benchmark statistics cache module."""

import pytest
import json
import tempfile
import shutil
from pathlib import Path
from datetime import datetime
from unittest.mock import Mock, patch, MagicMock

from profuse.data.benchmarks.stats_cache import (
    BenchmarkStats,
    SplitStats,
    BenchmarkStatsCache,
    get_directory_size,
    get_file_tree,
    compute_benchmark_stats,
    format_benchmark_stats_latex,
    write_benchmark_stats_latex,
    _compute_split_stats,
    _compute_split_stats_from_files,
    _format_size
)
from profuse.data.dataset import ProteinRecord, GOAnnotation, StructureInfo


class TestSplitStats:
    """Test SplitStats dataclass."""
    
    def test_split_stats_creation(self):
        """Test creating a SplitStats instance."""
        stats = SplitStats(
            name="train",
            protein_count=100,
            annotation_count=500,
            annotations_by_aspect={"MFO": 200, "BPO": 300},
            unique_terms_by_aspect={"MFO": 50, "BPO": 75},
            proteins_with_structures=10,
            avg_annotations_per_protein=5.0
        )
        
        assert stats.name == "train"
        assert stats.protein_count == 100
        assert stats.annotation_count == 500
        assert stats.annotations_by_aspect["MFO"] == 200
        assert stats.unique_terms_by_aspect["BPO"] == 75
        assert stats.proteins_with_structures == 10
        assert stats.avg_annotations_per_protein == 5.0
    
    def test_split_stats_defaults(self):
        """Test SplitStats with default values."""
        stats = SplitStats(
            name="test",
            protein_count=50,
            annotation_count=100
        )
        
        assert stats.annotations_by_aspect == {}
        assert stats.unique_terms_by_aspect == {}
        assert stats.proteins_with_structures == 0
        assert stats.avg_annotations_per_protein == 0.0


class TestBenchmarkStats:
    """Test BenchmarkStats dataclass."""
    
    def test_benchmark_stats_creation(self):
        """Test creating a BenchmarkStats instance."""
        split_stats = SplitStats(
            name="train",
            protein_count=100,
            annotation_count=500
        )
        
        stats = BenchmarkStats(
            name="test_benchmark",
            calculation_timestamp="2026-01-14T10:00:00",
            dataset_format="cafa5",
            total_proteins=200,
            total_annotations=1000,
            annotations_by_aspect={"MFO": 400, "BPO": 600},
            unique_terms_by_aspect={"MFO": 100, "BPO": 150},
            proteins_with_structures=20,
            proteins_sequence_only=180,
            structure_percentage=10.0,
            avg_annotations_per_protein=5.0,
            splits={"train": split_stats},
            actual_size_bytes=1024000,
            actual_size_mb=1.0,
            file_structure=["train.txt", "test.txt"],
            key_files=["train.txt", "test.txt"]
        )
        
        assert stats.name == "test_benchmark"
        assert stats.total_proteins == 200
        assert stats.splits["train"].protein_count == 100
        assert stats.actual_size_mb == 1.0
    
    def test_to_dict(self):
        """Test converting BenchmarkStats to dictionary."""
        split_stats = SplitStats(name="train", protein_count=100, annotation_count=500)
        stats = BenchmarkStats(
            name="test",
            calculation_timestamp="2026-01-14T10:00:00",
            dataset_format="cafa5",
            total_proteins=100,
            total_annotations=500,
            splits={"train": split_stats}
        )
        
        stats_dict = stats.to_dict()
        
        assert isinstance(stats_dict, dict)
        assert stats_dict["name"] == "test"
        assert stats_dict["total_proteins"] == 100
        assert isinstance(stats_dict["splits"]["train"], dict)
        assert stats_dict["splits"]["train"]["protein_count"] == 100
    
    def test_from_dict(self):
        """Test creating BenchmarkStats from dictionary."""
        stats_dict = {
            "name": "test",
            "calculation_timestamp": "2026-01-14T10:00:00",
            "dataset_format": "cafa5",
            "total_proteins": 100,
            "total_annotations": 500,
            "annotations_by_aspect": {"MFO": 200},
            "unique_terms_by_aspect": {"MFO": 50},
            "proteins_with_structures": 10,
            "proteins_sequence_only": 90,
            "structure_percentage": 10.0,
            "avg_annotations_per_protein": 5.0,
            "splits": {
                "train": {
                    "name": "train",
                    "protein_count": 100,
                    "annotation_count": 500,
                    "annotations_by_aspect": {},
                    "unique_terms_by_aspect": {},
                    "proteins_with_structures": 0,
                    "avg_annotations_per_protein": 5.0
                }
            },
            "actual_size_bytes": 1024,
            "actual_size_mb": 0.001,
            "file_structure": [],
            "key_files": []
        }
        
        stats = BenchmarkStats.from_dict(stats_dict)
        
        assert stats.name == "test"
        assert stats.total_proteins == 100
        assert isinstance(stats.splits["train"], SplitStats)
        assert stats.splits["train"].protein_count == 100


class TestBenchmarkStatsLatex:
    """Test LaTeX rendering for benchmark statistics."""

    def test_format_benchmark_stats_latex(self):
        split_stats = SplitStats(
            name="train",
            protein_count=800,
            annotation_count=4000,
            annotations_by_aspect={"MFO": 1600, "BPO": 2400},
            unique_terms_by_aspect={"MFO": 80, "BPO": 120},
            proteins_by_aspect={"MFO": 600, "BPO": 700},
            proteins_with_structures=20,
            avg_annotations_per_protein=5.0,
        )
        stats = BenchmarkStats(
            name="test_benchmark",
            calculation_timestamp="2026-01-14T10:00:00",
            dataset_format="json",
            total_proteins=1000,
            total_annotations=5000,
            annotations_by_aspect={"MFO": 2000, "BPO": 3000},
            unique_terms_by_aspect={"MFO": 100, "BPO": 150},
            proteins_by_aspect={"MFO": 700, "BPO": 900},
            proteins_with_structures=25,
            avg_annotations_per_protein=5.0,
            splits={"train": split_stats},
            support_thresholds={
                "s10": {
                    "support_threshold": 10,
                    "annotations_by_aspect": {"MFO": 1200},
                    "unique_terms_by_aspect": {"MFO": 60},
                    "proteins_by_aspect": {"MFO": 500},
                }
            },
        )

        latex = format_benchmark_stats_latex(stats)

        assert "\\begin{table}" in latex
        assert "\\label{tab:test-benchmark-overview}" in latex
        assert "All & 1,000 & 5,000 & 5.00 & 25 \\\\" in latex
        assert "Train & 800 & 4,000 & 5.00 & 20 \\\\" in latex
        assert "All & MFO & 700 & 100 & 2,000 \\\\" in latex
        assert "Train & BPO & 700 & 120 & 2,400 \\\\" in latex
        assert "S10 & MFO & 500 & 60 & 1,200 \\\\" in latex

    def test_write_benchmark_stats_latex(self, tmp_path):
        stats = BenchmarkStats(
            name="copy_ready",
            calculation_timestamp="2026-01-14T10:00:00",
            dataset_format="json",
            total_proteins=10,
            total_annotations=25,
            avg_annotations_per_protein=2.5,
        )
        output_path = tmp_path / "statistics.tex"

        returned_path = write_benchmark_stats_latex(stats, output_path)

        assert returned_path == output_path
        assert output_path.exists()
        assert "copy\\_ready benchmark dataset statistics" in output_path.read_text()


class TestBenchmarkStatsCache:
    """Test BenchmarkStatsCache class."""
    
    @pytest.fixture
    def temp_cache_dir(self):
        """Create a temporary directory for cache."""
        temp_dir = tempfile.mkdtemp()
        yield Path(temp_dir)
        shutil.rmtree(temp_dir, ignore_errors=True)
    
    def test_cache_initialization(self, temp_cache_dir):
        """Test cache initialization."""
        cache = BenchmarkStatsCache(temp_cache_dir)
        
        assert cache.cache_dir == temp_cache_dir
        assert cache.cache_file == temp_cache_dir / ".benchmark_stats_cache.json"
        assert isinstance(cache._cache, dict)
    
    def test_cache_set_and_get(self, temp_cache_dir):
        """Test setting and getting cached statistics."""
        cache = BenchmarkStatsCache(temp_cache_dir)
        
        stats = BenchmarkStats(
            name="test",
            calculation_timestamp="2026-01-14T10:00:00",
            dataset_format="cafa5",
            total_proteins=100,
            total_annotations=500
        )
        
        cache.set("test_benchmark", stats)
        retrieved = cache.get("test_benchmark")
        
        assert retrieved is not None
        assert retrieved.name == "test"
        assert retrieved.total_proteins == 100
        assert retrieved.total_annotations == 500
    
    def test_cache_persistence(self, temp_cache_dir):
        """Test that cache persists to disk."""
        cache1 = BenchmarkStatsCache(temp_cache_dir)
        
        stats = BenchmarkStats(
            name="test",
            calculation_timestamp="2026-01-14T10:00:00",
            dataset_format="cafa5",
            total_proteins=100,
            total_annotations=500
        )
        
        cache1.set("test_benchmark", stats)
        
        # Create new cache instance (should load from disk)
        cache2 = BenchmarkStatsCache(temp_cache_dir)
        retrieved = cache2.get("test_benchmark")
        
        assert retrieved is not None
        assert retrieved.name == "test"
        assert retrieved.total_proteins == 100
    
    def test_cache_invalidate(self, temp_cache_dir):
        """Test invalidating cached statistics."""
        cache = BenchmarkStatsCache(temp_cache_dir)
        
        stats = BenchmarkStats(
            name="test",
            calculation_timestamp="2026-01-14T10:00:00",
            dataset_format="cafa5",
            total_proteins=100,
            total_annotations=500
        )
        
        cache.set("test_benchmark", stats)
        assert cache.get("test_benchmark") is not None
        
        cache.invalidate("test_benchmark")
        assert cache.get("test_benchmark") is None
    
    def test_cache_get_nonexistent(self, temp_cache_dir):
        """Test getting non-existent cache entry."""
        cache = BenchmarkStatsCache(temp_cache_dir)
        
        retrieved = cache.get("nonexistent")
        assert retrieved is None
    
    def test_cache_corrupted_file(self, temp_cache_dir):
        """Test handling corrupted cache file."""
        cache_file = temp_cache_dir / ".benchmark_stats_cache.json"
        cache_file.write_text("invalid json {")
        
        # Should handle corruption gracefully
        cache = BenchmarkStatsCache(temp_cache_dir)
        assert cache._cache == {}


class TestFilesystemUtilities:
    """Test filesystem utility functions."""
    
    @pytest.fixture
    def test_dir(self):
        """Create a test directory structure."""
        temp_dir = tempfile.mkdtemp()
        test_path = Path(temp_dir)
        
        # Create test files
        (test_path / "file1.txt").write_text("a" * 100)
        (test_path / "file2.txt").write_text("b" * 200)
        
        # Create subdirectory with files
        subdir = test_path / "subdir"
        subdir.mkdir()
        (subdir / "file3.txt").write_text("c" * 300)
        
        yield test_path
        shutil.rmtree(temp_dir, ignore_errors=True)
    
    def test_get_directory_size(self, test_dir):
        """Test calculating directory size."""
        size = get_directory_size(test_dir)
        
        # Should be 100 + 200 + 300 = 600 bytes
        assert size == 600
    
    def test_get_directory_size_empty(self):
        """Test calculating size of empty directory."""
        temp_dir = tempfile.mkdtemp()
        test_path = Path(temp_dir)
        
        size = get_directory_size(test_path)
        assert size == 0
        
        shutil.rmtree(temp_dir)
    
    def test_get_directory_size_nonexistent(self):
        """Test calculating size of non-existent directory."""
        size = get_directory_size(Path("/nonexistent/path"))
        assert size == 0
    
    def test_get_file_tree(self, test_dir):
        """Test generating file tree structure."""
        tree = get_file_tree(test_dir, max_depth=2)
        
        assert len(tree) > 0
        # Check that files are in tree
        assert any("file1.txt" in line for line in tree)
        assert any("file2.txt" in line for line in tree)
        assert any("subdir/" in line for line in tree)
    
    def test_get_file_tree_max_depth(self, test_dir):
        """Test file tree respects max depth."""
        tree_depth_1 = get_file_tree(test_dir, max_depth=1)
        tree_depth_2 = get_file_tree(test_dir, max_depth=2)
        
        # Depth 2 should have subdirectory contents
        assert len(tree_depth_2) >= len(tree_depth_1)
    
    def test_get_file_tree_nonexistent(self):
        """Test file tree for non-existent directory."""
        tree = get_file_tree(Path("/nonexistent/path"))
        assert tree == []
    
    def test_format_size(self):
        """Test size formatting."""
        assert _format_size(100) == "100.0 B"
        assert _format_size(1024) == "1.0 KB"
        assert _format_size(1024 * 1024) == "1.0 MB"
        assert _format_size(1024 * 1024 * 1024) == "1.0 GB"


class TestComputeSplitStats:
    """Test split statistics computation."""
    
    def create_mock_record(self, uid, annotations, has_structure=False):
        """Helper to create mock protein records."""
        record = ProteinRecord(
            uid=uid,
            sequence="ACDEFGHIKLMNPQRSTVWY",
            go_annotations=annotations,
            structures={"1ABC": StructureInfo(source="pdb", structure_id="1ABC")} if has_structure else {}
        )
        return record
    
    def test_compute_split_stats_basic(self):
        """Test computing basic split statistics."""
        annotations = [
            GOAnnotation(term_id="GO:0001", aspect="MFO"),
            GOAnnotation(term_id="GO:0002", aspect="MFO"),
            GOAnnotation(term_id="GO:0003", aspect="BPO"),
        ]
        
        records = {
            "P1": self.create_mock_record("P1", annotations),
            "P2": self.create_mock_record("P2", [annotations[0]], has_structure=True)
        }
        
        stats = _compute_split_stats("train", records)
        
        assert stats.name == "train"
        assert stats.protein_count == 2
        assert stats.annotation_count == 4
        assert stats.annotations_by_aspect["MFO"] == 3
        assert stats.annotations_by_aspect["BPO"] == 1
        assert stats.unique_terms_by_aspect["MFO"] == 2
        assert stats.unique_terms_by_aspect["BPO"] == 1
        assert stats.proteins_with_structures == 1
        assert stats.avg_annotations_per_protein == 2.0
    
    def test_compute_split_stats_empty(self):
        """Test computing statistics for empty split."""
        stats = _compute_split_stats("test", {})
        
        assert stats.protein_count == 0
        assert stats.annotation_count == 0
        assert stats.avg_annotations_per_protein == 0.0


class TestComputeSplitStatsFromFiles:
    """Test computing split statistics from files."""
    
    @pytest.fixture
    def test_dataset_dir(self):
        """Create test dataset directory with split files."""
        temp_dir = tempfile.mkdtemp()
        test_path = Path(temp_dir)
        
        # Create split files
        (test_path / "train.txt").write_text("P12345\nP23456\n")
        (test_path / "test.txt").write_text("P34567\n")
        
        # Create CSV format split file
        (test_path / "val.txt").write_text("uid\nP45678\n")
        
        yield test_path
        shutil.rmtree(temp_dir, ignore_errors=True)
    
    def test_compute_split_stats_from_plain_text(self, test_dataset_dir):
        """Test computing split stats from plain text files."""
        # Create mock dataset
        mock_dataset = Mock()
        mock_dataset.records = {
            "P12345": Mock(go_annotations=[Mock(aspect="MFO", term_id="GO:0001")], structures=[]),
            "P23456": Mock(go_annotations=[Mock(aspect="MFO", term_id="GO:0002")], structures=[]),
            "P34567": Mock(go_annotations=[Mock(aspect="BPO", term_id="GO:0003")], structures=[]),
        }
        
        splits = _compute_split_stats_from_files(test_dataset_dir, mock_dataset)
        
        assert "train" in splits
        assert splits["train"].protein_count == 2
        assert "test" in splits
        assert splits["test"].protein_count == 1
    
    def test_compute_split_stats_from_csv(self, test_dataset_dir):
        """Test computing split stats from CSV files."""
        mock_dataset = Mock()
        mock_dataset.records = {
            "P45678": Mock(go_annotations=[Mock(aspect="MFO", term_id="GO:0001")], structures=[]),
        }
        
        splits = _compute_split_stats_from_files(test_dataset_dir, mock_dataset)
        
        assert "val" in splits
        assert splits["val"].protein_count == 1
    
    def test_compute_split_stats_renamed_ids(self, test_dataset_dir):
        """Test handling renamed protein IDs (e.g., P12345_1)."""
        mock_dataset = Mock()
        mock_dataset.records = {
            "P12345_1": Mock(go_annotations=[Mock(aspect="MFO", term_id="GO:0001")], structures=[]),
            "P23456": Mock(go_annotations=[Mock(aspect="MFO", term_id="GO:0002")], structures=[]),
        }
        
        splits = _compute_split_stats_from_files(test_dataset_dir, mock_dataset)
        
        # P12345_1 should match P12345 in split file
        assert "train" in splits
        assert splits["train"].protein_count == 2
    
    def test_compute_split_stats_missing_files(self):
        """Test handling missing split files."""
        temp_dir = tempfile.mkdtemp()
        test_path = Path(temp_dir)
        
        mock_dataset = Mock()
        mock_dataset.records = {}
        
        splits = _compute_split_stats_from_files(test_path, mock_dataset)
        
        assert splits == {}
        shutil.rmtree(temp_dir)


class TestComputeBenchmarkStats:
    """Test complete benchmark statistics computation."""
    
    @pytest.fixture
    def mock_dataset_dir(self):
        """Create mock dataset directory."""
        temp_dir = tempfile.mkdtemp()
        test_path = Path(temp_dir)
        
        # Create some files
        (test_path / "train.txt").write_text("P12345\n")
        (test_path / "test.txt").write_text("P23456\n")
        (test_path / "go-basic.obo").write_text("[Term]\nid: GO:0001\n")
        
        yield test_path
        shutil.rmtree(temp_dir, ignore_errors=True)
    
    @patch('profuse.data.dataset_manager.ProteinDatasetManager')
    def test_compute_benchmark_stats_success(self, mock_manager_class, mock_dataset_dir):
        """Test successful benchmark statistics computation."""
        # Create mock dataset
        mock_record = Mock()
        mock_record.go_annotations = [
            Mock(aspect="MFO", term_id="GO:0001"),
            Mock(aspect="BPO", term_id="GO:0002"),
        ]
        mock_record.structures = []
        
        mock_dataset = Mock()
        mock_dataset.records = {"P12345": mock_record}
        
        mock_manager = Mock()
        mock_manager.dataset = mock_dataset
        mock_manager_class.return_value = mock_manager
        
        stats = compute_benchmark_stats(
            benchmark_name="test_benchmark",
            dataset_dir=mock_dataset_dir,
            dataset_format="cafa5"
        )
        
        assert stats.name == "test_benchmark"
        assert stats.dataset_format == "cafa5"
        assert stats.total_proteins == 1
        assert stats.total_annotations == 2
        assert "MFO" in stats.annotations_by_aspect
        assert "BPO" in stats.annotations_by_aspect
        assert len(stats.file_structure) > 0
        assert len(stats.key_files) > 0
    
    @patch('profuse.data.dataset_manager.ProteinDatasetManager')
    def test_compute_benchmark_stats_with_structures(self, mock_manager_class, mock_dataset_dir):
        """Test statistics computation with structure data."""
        mock_record1 = Mock()
        mock_record1.go_annotations = [Mock(aspect="MFO", term_id="GO:0001")]
        mock_record1.structures = [Mock()]  # Has structure
        
        mock_record2 = Mock()
        mock_record2.go_annotations = [Mock(aspect="MFO", term_id="GO:0002")]
        mock_record2.structures = []  # No structure
        
        mock_dataset = Mock()
        mock_dataset.records = {"P1": mock_record1, "P2": mock_record2}
        
        mock_manager = Mock()
        mock_manager.dataset = mock_dataset
        mock_manager_class.return_value = mock_manager
        
        stats = compute_benchmark_stats(
            benchmark_name="test",
            dataset_dir=mock_dataset_dir,
            dataset_format="cafa5"
        )
        
        assert stats.proteins_with_structures == 1
        assert stats.proteins_sequence_only == 1
        assert stats.structure_percentage == 50.0
    
    @patch('profuse.data.dataset_manager.ProteinDatasetManager')
    def test_compute_benchmark_stats_failure(self, mock_manager_class, mock_dataset_dir):
        """Test handling dataset loading failure."""
        mock_manager_class.side_effect = Exception("Failed to load dataset")
        
        stats = compute_benchmark_stats(
            benchmark_name="test",
            dataset_dir=mock_dataset_dir,
            dataset_format="cafa5"
        )
        
        # Should still compute file system stats
        assert stats.name == "test"
        assert stats.total_proteins == 0
        assert stats.actual_size_bytes > 0
        assert len(stats.file_structure) > 0
    
    @patch('profuse.data.dataset_manager.ProteinDatasetManager')
    def test_compute_benchmark_stats_aspects(self, mock_manager_class, mock_dataset_dir):
        """Test statistics computation with multiple aspects."""
        mock_record = Mock()
        mock_record.go_annotations = [
            Mock(aspect="MFO", term_id="GO:0001"),
            Mock(aspect="MFO", term_id="GO:0001"),  # Duplicate term
            Mock(aspect="BPO", term_id="GO:0002"),
            Mock(aspect="CCO", term_id="GO:0003"),
        ]
        mock_record.structures = []
        
        mock_dataset = Mock()
        mock_dataset.records = {"P1": mock_record}
        
        mock_manager = Mock()
        mock_manager.dataset = mock_dataset
        mock_manager_class.return_value = mock_manager
        
        stats = compute_benchmark_stats(
            benchmark_name="test",
            dataset_dir=mock_dataset_dir,
            dataset_format="cafa5"
        )
        
        assert stats.annotations_by_aspect["MFO"] == 2
        assert stats.annotations_by_aspect["BPO"] == 1
        assert stats.annotations_by_aspect["CCO"] == 1
        assert stats.unique_terms_by_aspect["MFO"] == 1  # Only 1 unique term
        assert stats.avg_annotations_per_protein == 4.0


class TestPropagatedStats:
    """Test PropagatedStats dataclass and related functions."""
    
    def test_propagated_stats_creation(self):
        """Test creating a PropagatedStats instance."""
        from profuse.data.benchmarks.stats_cache import PropagatedStats
        
        stats = PropagatedStats(
            total_annotations=1000,
            annotations_by_aspect={"MFO": 400, "BPO": 600},
            unique_terms_by_aspect={"MFO": 100, "BPO": 150},
            proteins_by_aspect={"MFO": 80, "BPO": 95},
            avg_annotations_per_protein=5.0
        )
        
        assert stats.total_annotations == 1000
        assert stats.annotations_by_aspect["MFO"] == 400
        assert stats.unique_terms_by_aspect["BPO"] == 150
        assert stats.proteins_by_aspect["MFO"] == 80
        assert stats.avg_annotations_per_protein == 5.0
        assert stats.split_stats == {}
    
    def test_propagated_stats_with_splits(self):
        """Test PropagatedStats with split statistics."""
        from profuse.data.benchmarks.stats_cache import PropagatedStats, SplitStats
        
        train_split = SplitStats(
            name="train",
            protein_count=80,
            annotation_count=400,
            annotations_by_aspect={"MFO": 160, "BPO": 240},
            proteins_by_aspect={"MFO": 65, "BPO": 75}
        )
        
        stats = PropagatedStats(
            total_annotations=500,
            annotations_by_aspect={"MFO": 200, "BPO": 300},
            unique_terms_by_aspect={"MFO": 50, "BPO": 75},
            proteins_by_aspect={"MFO": 80, "BPO": 95},
            avg_annotations_per_protein=5.0,
            split_stats={"train": train_split}
        )
        
        assert "train" in stats.split_stats
        assert stats.split_stats["train"].protein_count == 80
        assert stats.split_stats["train"].proteins_by_aspect["MFO"] == 65


class TestComputePropagatedStats:
    """Test compute_propagated_stats function."""
    
    def create_mock_protein_dataset(self, num_proteins=10):
        """Helper to create mock ProteinDataset."""
        from profuse.data.dataset import ProteinDataset, ProteinRecord, GOAnnotation
        
        records = {}
        for i in range(num_proteins):
            uid = f"P{i:05d}"
            annotations = [
                GOAnnotation(term_id=f"GO:000{i % 3}", aspect=["MFO", "BPO", "CCO"][i % 3]),
                GOAnnotation(term_id=f"GO:100{i % 3}", aspect=["MFO", "BPO", "CCO"][i % 3]),
            ]
            records[uid] = ProteinRecord(
                uid=uid,
                sequence="ACDEFGHIKLM",
                go_annotations=annotations
            )
        
        dataset = ProteinDataset(records=records)
        return dataset
    
    def test_compute_propagated_stats_basic(self):
        """Test basic propagated stats computation."""
        from profuse.data.benchmarks.stats_cache import compute_propagated_stats
        
        dataset = self.create_mock_protein_dataset(num_proteins=9)
        stats = compute_propagated_stats(dataset)
        
        assert stats.total_annotations == 18  # 9 proteins * 2 annotations
        assert stats.total_annotations == sum(stats.annotations_by_aspect.values())
        assert len(stats.unique_terms_by_aspect) == 3
        assert len(stats.proteins_by_aspect) == 3
        assert stats.avg_annotations_per_protein == 2.0
    
    def test_compute_propagated_stats_with_splits(self):
        """Test propagated stats computation with split metadata."""
        from profuse.data.benchmarks.stats_cache import compute_propagated_stats
        from profuse.data.dataset import ProteinDataset, ProteinRecord, GOAnnotation
        
        records = {
            "P00001": ProteinRecord(
                uid="P00001",
                sequence="ACDEFG",
                go_annotations=[
                    GOAnnotation(term_id="GO:0001", aspect="MFO"),
                    GOAnnotation(term_id="GO:0002", aspect="BPO"),
                ]
            ),
            "P00002": ProteinRecord(
                uid="P00002",
                sequence="HIJKLM",
                go_annotations=[
                    GOAnnotation(term_id="GO:0001", aspect="MFO"),
                    GOAnnotation(term_id="GO:0003", aspect="CCO"),
                ]
            ),
            "P00003": ProteinRecord(
                uid="P00003",
                sequence="NOPQRS",
                go_annotations=[
                    GOAnnotation(term_id="GO:0002", aspect="BPO"),
                ]
            ),
        }
        
        dataset = ProteinDataset(records=records)
        dataset.metadata['splits'] = {
            'train': {"P00001", "P00002"},
            'test': {"P00003"}
        }
        
        stats = compute_propagated_stats(dataset)
        
        assert stats.total_annotations == 5
        assert stats.proteins_by_aspect["MFO"] == 2  # P00001, P00002
        assert stats.proteins_by_aspect["BPO"] == 2  # P00001, P00003
        assert stats.proteins_by_aspect["CCO"] == 1  # P00002
        
        # Check split stats
        assert "train" in stats.split_stats
        assert "test" in stats.split_stats
        assert stats.split_stats["train"].protein_count == 2
        assert stats.split_stats["test"].protein_count == 1
    
    def test_compute_propagated_stats_empty_dataset(self):
        """Test propagated stats with empty dataset."""
        from profuse.data.benchmarks.stats_cache import compute_propagated_stats
        from profuse.data.dataset import ProteinDataset
        
        dataset = ProteinDataset(records={})
        stats = compute_propagated_stats(dataset)
        
        assert stats.total_annotations == 0
        assert stats.avg_annotations_per_protein == 0.0
        assert all(count == 0 for count in stats.annotations_by_aspect.values())
        assert all(count == 0 for count in stats.proteins_by_aspect.values())
    
    def test_compute_propagated_stats_aspect_distribution(self):
        """Test that aspect distribution is calculated correctly."""
        from profuse.data.benchmarks.stats_cache import compute_propagated_stats
        from profuse.data.dataset import ProteinDataset, ProteinRecord, GOAnnotation
        
        records = {
            "P1": ProteinRecord(
                uid="P1",
                sequence="ABC",
                go_annotations=[
                    GOAnnotation(term_id="GO:0001", aspect="MFO"),
                    GOAnnotation(term_id="GO:0001", aspect="MFO"),  # Duplicate term
                ]
            ),
        }
        
        dataset = ProteinDataset(records=records)
        stats = compute_propagated_stats(dataset)
        
        assert stats.annotations_by_aspect["MFO"] == 2
        assert stats.unique_terms_by_aspect["MFO"] == 1  # Only 1 unique term
        assert stats.proteins_by_aspect["MFO"] == 1


class TestComputeSplitStatsFromDataset:
    """Test compute_split_stats_from_dataset function."""
    
    def test_compute_split_stats_from_dataset_basic(self):
        """Test basic split stats computation from dataset."""
        from profuse.data.benchmarks.stats_cache import compute_split_stats_from_dataset
        from profuse.data.dataset import ProteinDataset, ProteinRecord, GOAnnotation, StructureInfo
        
        records = {
            "P1": ProteinRecord(
                uid="P1",
                sequence="ABC",
                go_annotations=[GOAnnotation(term_id="GO:0001", aspect="MFO")],
                structures={"1ABC": StructureInfo(source="pdb", structure_id="1ABC")}
            ),
            "P2": ProteinRecord(
                uid="P2",
                sequence="DEF",
                go_annotations=[
                    GOAnnotation(term_id="GO:0002", aspect="BPO"),
                    GOAnnotation(term_id="GO:0003", aspect="CCO"),
                ]
            ),
            "P3": ProteinRecord(
                uid="P3",
                sequence="GHI",
                go_annotations=[GOAnnotation(term_id="GO:0001", aspect="MFO")]
            ),
        }
        
        dataset = ProteinDataset(records=records)
        splits_meta = {
            'train': {"P1", "P2"},
            'test': {"P3"}
        }
        
        split_stats = compute_split_stats_from_dataset(dataset, splits_meta)
        
        assert "train" in split_stats
        assert "test" in split_stats
        
        # Train stats
        assert split_stats["train"].protein_count == 2
        assert split_stats["train"].annotation_count == 3
        assert split_stats["train"].proteins_by_aspect["MFO"] == 1  # Only P1
        assert split_stats["train"].proteins_by_aspect["BPO"] == 1  # Only P2
        assert split_stats["train"].proteins_by_aspect["CCO"] == 1  # Only P2
        assert split_stats["train"].proteins_with_structures == 1
        
        # Test stats
        assert split_stats["test"].protein_count == 1
        assert split_stats["test"].annotation_count == 1
        assert split_stats["test"].proteins_by_aspect["MFO"] == 1
        assert split_stats["test"].proteins_with_structures == 0
    
    def test_compute_split_stats_proteins_by_aspect(self):
        """Test proteins_by_aspect counts unique proteins per aspect."""
        from profuse.data.benchmarks.stats_cache import compute_split_stats_from_dataset
        from profuse.data.dataset import ProteinDataset, ProteinRecord, GOAnnotation
        
        records = {
            "P1": ProteinRecord(
                uid="P1",
                sequence="ABC",
                go_annotations=[
                    GOAnnotation(term_id="GO:0001", aspect="MFO"),
                    GOAnnotation(term_id="GO:0002", aspect="MFO"),  # Same protein, same aspect
                ]
            ),
            "P2": ProteinRecord(
                uid="P2",
                sequence="DEF",
                go_annotations=[
                    GOAnnotation(term_id="GO:0001", aspect="MFO"),
                    GOAnnotation(term_id="GO:0003", aspect="BPO"),  # Different aspects
                ]
            ),
        }
        
        dataset = ProteinDataset(records=records)
        splits_meta = {'train': {"P1", "P2"}}
        
        split_stats = compute_split_stats_from_dataset(dataset, splits_meta)
        
        assert split_stats["train"].annotations_by_aspect["MFO"] == 3  # 3 total MFO annotations
        assert split_stats["train"].proteins_by_aspect["MFO"] == 2  # But only 2 proteins with MFO
        assert split_stats["train"].proteins_by_aspect["BPO"] == 1  # 1 protein with BPO

    def test_compute_split_stats_val_split(self):
        """Test handling of 'val' split name."""
        from profuse.data.benchmarks.stats_cache import compute_split_stats_from_dataset
        from profuse.data.dataset import ProteinDataset, ProteinRecord, GOAnnotation
        
        records = {"P1": ProteinRecord(uid="P1", sequence="ABC", go_annotations=[])}
        dataset = ProteinDataset(records=records)
        
        # Test 'val' split
        splits_meta = {'val': {"P1"}}
        split_stats = compute_split_stats_from_dataset(dataset, splits_meta)
        
        assert "val" in split_stats
        assert split_stats["val"].protein_count == 1
    
    def test_compute_split_stats_empty_split(self):
        """Test with empty split."""
        from profuse.data.benchmarks.stats_cache import compute_split_stats_from_dataset
        from profuse.data.dataset import ProteinDataset
        
        dataset = ProteinDataset(records={})
        splits_meta = {'train': set()}
        
        split_stats = compute_split_stats_from_dataset(dataset, splits_meta)
        
        assert split_stats["train"].protein_count == 0
        assert split_stats["train"].annotation_count == 0
        assert split_stats["train"].avg_annotations_per_protein == 0.0


class TestFormatAspectDistribution:
    """Test format_aspect_distribution function."""
    
    def test_format_aspect_distribution_all_aspects(self):
        """Test formatting with all three aspects."""
        from profuse.data.benchmarks.stats_cache import format_aspect_distribution
        
        proteins_by_aspect = {"MFO": 1000, "BPO": 2000, "CCO": 500}
        annotations_by_aspect = {"MFO": 5000, "BPO": 10000, "CCO": 2500}
        
        result = format_aspect_distribution(proteins_by_aspect, annotations_by_aspect)
        
        assert "MFO: 1,000 proteins/5,000 annots" in result
        assert "BPO: 2,000 proteins/10,000 annots" in result
        assert "CCO: 500 proteins/2,500 annots" in result
        
        # Check order: MFO, BPO, CCO
        mfo_pos = result.index("MFO")
        bpo_pos = result.index("BPO")
        cco_pos = result.index("CCO")
        assert mfo_pos < bpo_pos < cco_pos
    
    def test_format_aspect_distribution_partial_aspects(self):
        """Test formatting with some aspects having zero counts."""
        from profuse.data.benchmarks.stats_cache import format_aspect_distribution
        
        proteins_by_aspect = {"MFO": 100, "BPO": 0, "CCO": 50}
        annotations_by_aspect = {"MFO": 500, "BPO": 0, "CCO": 250}
        
        result = format_aspect_distribution(proteins_by_aspect, annotations_by_aspect)
        
        assert "MFO:" in result
        assert "CCO:" in result
        assert "BPO" not in result  # Should be excluded if zero
    
    def test_format_aspect_distribution_custom_order(self):
        """Test formatting with custom aspect order."""
        from profuse.data.benchmarks.stats_cache import format_aspect_distribution
        
        proteins_by_aspect = {"MFO": 100, "BPO": 200, "CCO": 50}
        annotations_by_aspect = {"MFO": 500, "BPO": 1000, "CCO": 250}
        
        result = format_aspect_distribution(
            proteins_by_aspect, 
            annotations_by_aspect,
            aspect_order=["CCO", "BPO", "MFO"]  # Custom order
        )
        
        # Check custom order is respected
        cco_pos = result.index("CCO")
        bpo_pos = result.index("BPO")
        mfo_pos = result.index("MFO")
        assert cco_pos < bpo_pos < mfo_pos
    
    def test_format_aspect_distribution_empty(self):
        """Test formatting with empty data."""
        from profuse.data.benchmarks.stats_cache import format_aspect_distribution
        
        proteins_by_aspect = {}
        annotations_by_aspect = {}
        
        result = format_aspect_distribution(proteins_by_aspect, annotations_by_aspect)
        
        assert result == ""
    
    def test_format_aspect_distribution_comma_formatting(self):
        """Test that large numbers are formatted with commas."""
        from profuse.data.benchmarks.stats_cache import format_aspect_distribution
        
        proteins_by_aspect = {"MFO": 70584}
        annotations_by_aspect = {"MFO": 536058}
        
        result = format_aspect_distribution(proteins_by_aspect, annotations_by_aspect)
        
        assert "70,584" in result
        assert "536,058" in result


class TestSplitStatsProteinsByAspect:
    """Test proteins_by_aspect field in SplitStats."""
    
    def test_split_stats_with_proteins_by_aspect(self):
        """Test SplitStats includes proteins_by_aspect field."""
        stats = SplitStats(
            name="train",
            protein_count=100,
            annotation_count=500,
            annotations_by_aspect={"MFO": 200, "BPO": 300},
            unique_terms_by_aspect={"MFO": 50, "BPO": 75},
            proteins_by_aspect={"MFO": 80, "BPO": 95},
            proteins_with_structures=10,
            avg_annotations_per_protein=5.0
        )
        
        assert stats.proteins_by_aspect["MFO"] == 80
        assert stats.proteins_by_aspect["BPO"] == 95
    
    def test_split_stats_proteins_by_aspect_defaults(self):
        """Test proteins_by_aspect has default value."""
        stats = SplitStats(
            name="test",
            protein_count=50,
            annotation_count=100
        )
        
        assert stats.proteins_by_aspect == {}
    
    def test_compute_split_stats_includes_proteins_by_aspect(self):
        """Test _compute_split_stats includes proteins_by_aspect."""
        from profuse.data.dataset import ProteinRecord, GOAnnotation
        
        records = {
            "P1": ProteinRecord(
                uid="P1",
                sequence="ABC",
                go_annotations=[
                    GOAnnotation(term_id="GO:0001", aspect="MFO"),
                    GOAnnotation(term_id="GO:0002", aspect="MFO"),
                ]
            ),
            "P2": ProteinRecord(
                uid="P2",
                sequence="DEF",
                go_annotations=[GOAnnotation(term_id="GO:0003", aspect="BPO")]
            ),
        }
        
        stats = _compute_split_stats("train", records)
        
        assert hasattr(stats, 'proteins_by_aspect')
        assert stats.proteins_by_aspect["MFO"] == 1  # Only P1
        assert stats.proteins_by_aspect["BPO"] == 1  # Only P2
        assert stats.proteins_by_aspect.get("CCO", 0) == 0  # No CCO proteins
