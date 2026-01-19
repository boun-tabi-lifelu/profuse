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
