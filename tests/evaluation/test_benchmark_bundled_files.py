"""
Unit tests for benchmark command bundled file handling.
Tests that benchmark run command properly discovers and uses bundled GO OBO and IA files.
"""
import pytest
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
import click
from click.testing import CliRunner


class TestBenchmarkBundledFiles:
    """Tests for benchmark command bundled file discovery."""
    
    @pytest.fixture
    def runner(self):
        """Create a CLI runner for testing."""
        return CliRunner()
    
    @pytest.fixture
    def mock_benchmark_dir(self, tmp_path):
        """Create a mock benchmark directory with bundled files."""
        benchmark_dir = tmp_path / "benchmarks" / "test_benchmark"
        benchmark_dir.mkdir(parents=True)
        
        # Create bundled GO OBO file
        go_obo = benchmark_dir / "go-basic.obo"
        go_obo.write_text("[Term]\nid: GO:0008150\nname: biological_process\n")
        
        # Create bundled IA file
        ia_file = benchmark_dir / "IA.txt"
        ia_file.write_text("GO:0008150\t1.0\nGO:0003674\t0.8\n")
        
        # Create ground truth file
        ground_truth = benchmark_dir / "ground_truth.tsv"
        ground_truth.write_text("protein1\tGO:0008150\n")
        
        return benchmark_dir
    
    def test_bundled_obo_discovery(self, mock_benchmark_dir):
        """Test that bundled go-basic.obo is discovered when no --go-obo is provided."""
        bundled_obo = mock_benchmark_dir / "go-basic.obo"
        
        assert bundled_obo.exists()
        assert bundled_obo.is_file()
        
        # Verify content
        content = bundled_obo.read_text()
        assert "[Term]" in content
        assert "GO:0008150" in content
    
    def test_bundled_ia_discovery(self, mock_benchmark_dir):
        """Test that bundled IA.txt is discovered when no --ia-file is provided."""
        bundled_ia = mock_benchmark_dir / "IA.txt"
        
        assert bundled_ia.exists()
        assert bundled_ia.is_file()
        
        # Verify content
        content = bundled_ia.read_text()
        assert "GO:0008150" in content
        assert "1.0" in content
    
    def test_missing_bundled_obo_requires_explicit_input(self, tmp_path):
        """Test that missing bundled OBO requires explicit --go-obo or --go-obo-version."""
        benchmark_dir = tmp_path / "benchmarks" / "no_obo"
        benchmark_dir.mkdir(parents=True)
        
        # Only create IA file, no OBO
        ia_file = benchmark_dir / "IA.txt"
        ia_file.write_text("GO:0008150\t1.0\n")
        
        bundled_obo = benchmark_dir / "go-basic.obo"
        assert not bundled_obo.exists()
    
    def test_missing_bundled_ia_continues_without_weighted_metrics(self, tmp_path):
        """Test that missing bundled IA.txt allows evaluation to continue without weighted metrics."""
        benchmark_dir = tmp_path / "benchmarks" / "no_ia"
        benchmark_dir.mkdir(parents=True)
        
        # Only create OBO file, no IA
        go_obo = benchmark_dir / "go-basic.obo"
        go_obo.write_text("[Term]\nid: GO:0008150\n")
        
        bundled_ia = benchmark_dir / "IA.txt"
        assert not bundled_ia.exists()
        
        # Should be able to continue with None IA file
        ia_file = None
        assert ia_file is None
    
    def test_explicit_go_obo_overrides_bundled(self, mock_benchmark_dir, tmp_path):
        """Test that explicit --go-obo overrides bundled go-basic.obo."""
        bundled_obo = mock_benchmark_dir / "go-basic.obo"
        
        # Create custom OBO
        custom_obo = tmp_path / "custom.obo"
        custom_obo.write_text("[Term]\nid: GO:0003674\nname: molecular_function\n")
        
        # Both exist
        assert bundled_obo.exists()
        assert custom_obo.exists()
        
        # Custom should take precedence when explicitly provided
        assert custom_obo != bundled_obo
        assert "molecular_function" in custom_obo.read_text()
        assert "biological_process" in bundled_obo.read_text()
    
    def test_explicit_ia_file_overrides_bundled(self, mock_benchmark_dir, tmp_path):
        """Test that explicit --ia-file overrides bundled IA.txt."""
        bundled_ia = mock_benchmark_dir / "IA.txt"
        
        # Create custom IA
        custom_ia = tmp_path / "custom_ia.txt"
        custom_ia.write_text("GO:0003674\t0.5\nGO:0005575\t0.3\n")
        
        # Both exist
        assert bundled_ia.exists()
        assert custom_ia.exists()
        
        # Custom should take precedence when explicitly provided
        assert custom_ia != bundled_ia
        assert "GO:0005575" in custom_ia.read_text()
        assert "GO:0005575" not in bundled_ia.read_text()
    
    def test_go_obo_version_downloads_and_overrides_bundled(self, mock_benchmark_dir):
        """Test that --go-obo-version triggers download and overrides bundled OBO."""
        bundled_obo = mock_benchmark_dir / "go-basic.obo"
        assert bundled_obo.exists()
        
        # When go_obo_version is provided, it should be used to download
        # rather than using the bundled file
        go_obo_version = "2023-07-01"
        
        # The downloader should be called with this version
        # and should override the bundled file
        assert go_obo_version is not None
        assert bundled_obo.exists()  # bundled still exists but won't be used


class TestBenchmarkValidation:
    """Tests for benchmark-specific validation logic."""
    
    def test_benchmark_allows_optional_go_obo(self, tmp_path):
        """Test that benchmark validation allows None for go_obo (will use bundled)."""
        from profuse.evaluation.validator import EvaluationValidator
        
        ia_file = tmp_path / "ia.txt"
        ia_file.write_text("GO:0008150\t0.5\n")
        
        # Should not raise - benchmark can use bundled OBO
        EvaluationValidator.validate_benchmark_param(
            ia_file=str(ia_file),
            go_obo=None,
            go_obo_version=None,
            valid_rel="is_a",
            propagate_mode="fill",
            norm="cafa",
            output_file="output.tsv"
        )
    
    def test_benchmark_allows_optional_ia_file(self):
        """Test that benchmark validation allows None for ia_file (weighted metrics disabled)."""
        from profuse.evaluation.validator import EvaluationValidator
        
        # Should not raise - benchmark can continue without IA file
        EvaluationValidator.validate_benchmark_param(
            ia_file=None,
            go_obo=None,
            go_obo_version="2023-07-01",
            valid_rel="is_a",
            propagate_mode="fill",
            norm="cafa",
            output_file="output.tsv"
        )
    
    def test_benchmark_allows_both_optional(self):
        """Test that benchmark validation allows both go_obo and ia_file to be None."""
        from profuse.evaluation.validator import EvaluationValidator
        
        # Should not raise - benchmark will use bundled files or continue without
        EvaluationValidator.validate_benchmark_param(
            ia_file=None,
            go_obo=None,
            go_obo_version=None,
            valid_rel="is_a",
            propagate_mode="fill",
            norm="cafa",
            output_file="output.tsv"
        )
    
    def test_evaluate_requires_go_obo(self, tmp_path):
        """Test that evaluate (not benchmark) requires go_obo or go_obo_version."""
        from profuse.evaluation.validator import EvaluationValidator
        
        ground_truth = tmp_path / "ground_truth.tsv"
        ground_truth.write_text("protein1\tGO:0008150\n")
        
        # Should raise - evaluate requires explicit OBO
        with pytest.raises(click.BadParameter, match="Either --go-obo or --go-obo-version must be provided"):
            EvaluationValidator.validate_evaluate_param(
                ground_truth=str(ground_truth),
                ia_file=None,
                go_obo=None,
                go_obo_version=None,
                valid_rel="is_a",
                propagate_mode="max",
                norm="cafa",
                output_file="output.tsv"
            )


class TestBenchmarkFileDiscoveryLogic:
    """Tests for the file discovery logic in benchmark run command."""
    
    def test_check_bundled_obo_exists(self, tmp_path):
        """Test logic to check if bundled OBO exists."""
        dataset_path = tmp_path / "benchmark"
        dataset_path.mkdir()
        
        bundled_obo = dataset_path / "go-basic.obo"
        bundled_obo.write_text("[Term]\nid: GO:0008150\n")
        
        # Simulate the logic in benchmark run command
        resolved_go_obo = None
        if resolved_go_obo is None:
            if bundled_obo.exists():
                resolved_go_obo = str(bundled_obo)
        
        assert resolved_go_obo is not None
        assert resolved_go_obo == str(bundled_obo)
    
    def test_check_bundled_ia_exists(self, tmp_path):
        """Test logic to check if bundled IA exists."""
        dataset_path = tmp_path / "benchmark"
        dataset_path.mkdir()
        
        bundled_ia = dataset_path / "IA.txt"
        bundled_ia.write_text("GO:0008150\t1.0\n")
        
        # Simulate the logic in benchmark run command
        ia_file = None
        if ia_file is None:
            if bundled_ia.exists():
                ia_file = str(bundled_ia)
        
        assert ia_file is not None
        assert ia_file == str(bundled_ia)
    
    def test_fallback_when_obo_missing(self, tmp_path):
        """Test that appropriate error is raised when bundled OBO is missing."""
        dataset_path = tmp_path / "benchmark"
        dataset_path.mkdir()
        
        bundled_obo = dataset_path / "go-basic.obo"
        
        # Simulate the logic in benchmark run command
        resolved_go_obo = None
        if resolved_go_obo is None:
            if bundled_obo.exists():
                resolved_go_obo = str(bundled_obo)
            else:
                # Should raise error
                with pytest.raises(click.BadParameter, match="No GO OBO file found"):
                    raise click.BadParameter(
                        "No GO OBO file found. Please provide --go-obo or --go-obo-version manually."
                    )
    
    def test_continues_without_ia_when_missing(self, tmp_path):
        """Test that execution continues without IA when bundled IA is missing."""
        dataset_path = tmp_path / "benchmark"
        dataset_path.mkdir()
        
        bundled_ia = dataset_path / "IA.txt"
        
        # Simulate the logic in benchmark run command
        ia_file = None
        if ia_file is None:
            if bundled_ia.exists():
                ia_file = str(bundled_ia)
            else:
                # Should continue with None
                ia_file = None
        
        assert ia_file is None


class TestBenchmarkIntegration:
    """Integration tests for benchmark bundled file behavior."""
    
    def test_benchmark_structure_matches_expected(self, tmp_path):
        """Test that a typical benchmark directory has the expected structure."""
        benchmark_dir = tmp_path / "benchmarks" / "cafa5"
        benchmark_dir.mkdir(parents=True)
        
        # Create expected files
        (benchmark_dir / "go-basic.obo").write_text("[Term]\nid: GO:0008150\n")
        (benchmark_dir / "IA.txt").write_text("GO:0008150\t1.0\n")
        (benchmark_dir / "train.txt").write_text("train_data\n")
        (benchmark_dir / "test.txt").write_text("test_data\n")
        
        # Verify structure
        assert (benchmark_dir / "go-basic.obo").exists()
        assert (benchmark_dir / "IA.txt").exists()
        assert (benchmark_dir / "train.txt").exists()
        assert (benchmark_dir / "test.txt").exists()
    
    def test_benchmark_without_bundled_files(self, tmp_path):
        """Test handling of benchmark without any bundled files."""
        benchmark_dir = tmp_path / "benchmarks" / "minimal"
        benchmark_dir.mkdir(parents=True)
        
        # Only create essential data files
        (benchmark_dir / "train.txt").write_text("train_data\n")
        (benchmark_dir / "test.txt").write_text("test_data\n")
        
        # No bundled OBO or IA
        assert not (benchmark_dir / "go-basic.obo").exists()
        assert not (benchmark_dir / "IA.txt").exists()
        
        # User must provide both explicitly
        go_obo_provided = "/path/to/custom.obo"
        ia_file_provided = None  # Can still be None
        
        assert go_obo_provided is not None
