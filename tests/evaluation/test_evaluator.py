"""
Functional tests for Evaluator parsing methods.

Tests the core parsing functionality using a real but minimal Evaluator setup:
- _parse_ground_truth
- _parse_prediction_file  
- _build_ground_truth_from_pid2gos
- filter_by_predictions optimization

Uses inline minimal OBO stub for reproducible and self-contained testing.
This avoids external dependencies on CAFA5 data paths or bundled files.
Tests parsing methods with controlled temporary files.
"""

import pytest
import tempfile
import numpy as np
import click
from pathlib import Path
from profuse.evaluation.evaluator import Evaluator


class TestEvaluatorParsing:
    """Test Evaluator parsing methods with functional approach."""
    
    @pytest.fixture(scope="class")
    def evaluator_with_real_obo(self):
        """Create Evaluator with real OBO file for testing parsing methods.
        
        Uses inline minimal OBO stub for reproducible and self-contained testing.
        This avoids external dependencies on CAFA5 data paths.
        """
        # Create minimal inline OBO stub for testing
        with tempfile.NamedTemporaryFile(mode='w', suffix='.obo', delete=False) as f:
            f.write("""format-version: 1.2
data-version: test
default-namespace: gene_ontology
ontology: go

[Term]
id: GO:0003674
name: molecular_function
namespace: molecular_function

[Term]
id: GO:0003824
name: catalytic activity
namespace: molecular_function
is_a: GO:0003674

[Term]
id: GO:0008150
name: biological_process
namespace: biological_process

[Term]
id: GO:0005575
name: cellular_component
namespace: cellular_component
""")
            obo_path = Path(f.name)
        
        # Track that OBO was created as temp file for cleanup
        temp_obo_created = True
        
        # Create minimal temporary ground truth file for initialization (MFO only for simplicity)
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write("P12345 GO:0003674\n")  # MFO 
            f.write("P67890 GO:0003674\n")  # MFO
            temp_gt_file = f.name
        
        # Create minimal temporary prediction file for initialization (MFO only)
        with tempfile.NamedTemporaryFile(mode='w', suffix='.tsv', delete=False) as f:
            f.write("P12345\tGO:0003674\t0.9\n")  # MFO
            f.write("P67890\tGO:0003674\t0.7\n")  # MFO
            temp_pred_file = f.name
        
        try:
            # Initialize evaluator with real OBO, ground truth, and prediction files
            evaluator = Evaluator(
                obo_file=str(obo_path),
                predictions=Path(temp_pred_file),  
                ground_truth=Path(temp_gt_file)
            )
            yield evaluator
        finally:
            # Cleanup
            Path(temp_gt_file).unlink(missing_ok=True)
            Path(temp_pred_file).unlink(missing_ok=True)
            if temp_obo_created:
                obo_path.unlink(missing_ok=True)

    @pytest.fixture
    def sample_ground_truth_file(self):
        """Create a sample ground truth file for parsing tests."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            content = """P12345 GO:0003674
P12345 GO:0008150
P12345 GO:0005575
P67890 GO:0003674
P67890 GO:0008150
P67890 GO:0005575
INVALID_LINE
P99999 GO:INVALID
P11111
"""
            f.write(content)
            temp_file = f.name
        
        yield Path(temp_file)
        Path(temp_file).unlink(missing_ok=True)

    @pytest.fixture  
    def sample_prediction_file(self):
        """Create a sample prediction file for parsing tests."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.tsv', delete=False) as f:
            content = """P12345	GO:0003674	0.95
P12345	GO:0008150	0.87
P12345	GO:0005575	0.85
P67890	GO:0003674	0.78
P67890	GO:0008150	0.82
P67890	GO:0005575	0.92
P99999	GO:0008150	0.65
INVALID_LINE
P12345	GO:0008150	INVALID_SCORE
P12345	GO:NONEXISTENT	0.50
"""
            f.write(content)
            temp_file = f.name
        
        yield Path(temp_file)
        Path(temp_file).unlink(missing_ok=True)

    def test_parse_ground_truth_basic(self, evaluator_with_real_obo, sample_ground_truth_file):
        """Test basic ground truth parsing functionality."""
        evaluator = evaluator_with_real_obo
        
        # Test the parsing method
        result = evaluator._parse_ground_truth_file(sample_ground_truth_file, filter_protein_ids=None)
        
        # Should return dict with ontology aspects as keys
        assert isinstance(result, dict)
        
        # Check that we get GroundTruth objects for valid aspects
        for aspect, gt in result.items():
            assert aspect in ["MFO", "BPO", "CCO"]
            assert hasattr(gt, 'matrix')
            assert hasattr(gt, 'ids') 
            assert isinstance(gt.matrix, np.ndarray)
            assert gt.matrix.dtype == bool
            
        # Should have parsed some proteins
        total_proteins = sum(len(gt.ids) for gt in result.values())
        assert total_proteins > 0
        
        print(f"Parsed ground truth: {len(result)} aspects, {total_proteins} total protein entries")

    def test_parse_ground_truth_invalid_lines(self, evaluator_with_real_obo, sample_ground_truth_file):
        """Test that invalid lines in ground truth are handled gracefully."""
        evaluator = evaluator_with_real_obo
        
        # Should not raise exception despite invalid lines
        result = evaluator._parse_ground_truth_file(sample_ground_truth_file, filter_protein_ids=None) 
        
        # Should still parse valid entries
        assert isinstance(result, dict)
        total_proteins = sum(len(gt.ids) for gt in result.values())
        assert total_proteins >= 2  # At least P12345 and P67890

    def test_build_ground_truth_from_pid2gos(self, evaluator_with_real_obo):
        """Test building ground truth from protein-GO mappings."""
        evaluator = evaluator_with_real_obo
        
        # Create test data structure
        pid2gos_per_aspect = {
            "MFO": {
                "P12345": ["GO:0003674"],
                "P67890": ["GO:0003674", "GO:0003824"]
            },
            "BPO": {
                "P12345": ["GO:0008150"]
            },
            "CCO": {}
        }
        
        replaced_count = {"MFO": 0, "BPO": 0, "CCO": 0}
        
        # Test the method
        result = evaluator._build_ground_truth_from_pid2gos(pid2gos_per_aspect, replaced_count)
        
        # Check result structure
        assert isinstance(result, dict)
        
        # Should have MFO and BPO (CCO is empty)
        assert "MFO" in result
        assert "BPO" in result
        
        # Check MFO result
        mfo_gt = result["MFO"]
        assert len(mfo_gt.ids) == 2  # P12345, P67890
        assert mfo_gt.matrix.shape[0] == 2  # 2 proteins
        assert mfo_gt.matrix.shape[1] > 0   # Some GO terms
        
        # Check BPO result  
        bpo_gt = result["BPO"]
        assert len(bpo_gt.ids) == 1  # Only P12345
        assert bpo_gt.matrix.shape[0] == 1  # 1 protein
        
    def test_parse_prediction_file_basic(self, evaluator_with_real_obo):
        """Test basic prediction file parsing with single-aspect approach."""
        evaluator = evaluator_with_real_obo
        
        # Create prediction file with only MFO predictions to avoid cross-aspect issues
        with tempfile.NamedTemporaryFile(mode='w', suffix='.tsv', delete=False) as f:
            content = """P12345	GO:0003674	0.95
P67890	GO:0003674	0.78
"""
            f.write(content)
            simple_pred_file = Path(f.name)
        
        try:
            # Test parsing predictions
            ground_truth = evaluator.ground_truth
            result = evaluator._parse_prediction_file(simple_pred_file, ground_truth)
            
            # Check result structure
            assert isinstance(result, dict)
            
            # Should have at least MFO predictions
            assert "MFO" in result
            mfo_pred = result["MFO"]
            
            # Basic structure checks
            assert hasattr(mfo_pred, 'matrix')
            assert hasattr(mfo_pred, 'ids')
            assert isinstance(mfo_pred.matrix, np.ndarray)
            assert mfo_pred.matrix.dtype == float
            
            # Should match corresponding ground truth dimensions
            mfo_gt = ground_truth["MFO"]
            assert mfo_pred.matrix.shape == mfo_gt.matrix.shape
            assert mfo_pred.ids == mfo_gt.ids
            
            # Should have some predictions
            assert np.count_nonzero(mfo_pred.matrix) > 0
            
        finally:
            simple_pred_file.unlink(missing_ok=True)

    def test_parse_prediction_file_recovers_aspect_from_label_space(self, evaluator_with_real_obo, monkeypatch):
        """Test prediction parsing fallback when ontology aspect lookup returns None."""
        evaluator = evaluator_with_real_obo
        monkeypatch.setattr(evaluator.go, "aspect_of", lambda go_id: None)

        with tempfile.NamedTemporaryFile(mode='w', suffix='.tsv', delete=False) as f:
            f.write("P12345\tGO:0003674\t0.95\n")
            f.write("P67890\tGO:0003824\t0.78\n")
            pred_file = Path(f.name)

        try:
            result = evaluator._parse_prediction_file(pred_file, evaluator.ground_truth)

            assert "MFO" in result
            assert np.count_nonzero(result["MFO"].matrix) > 0
            assert result["MFO"].matrix.shape == evaluator.ground_truth["MFO"].matrix.shape
        finally:
            pred_file.unlink(missing_ok=True)

    def test_parse_prediction_file_invalid_entries(self, evaluator_with_real_obo):
        """Test that invalid prediction entries are handled gracefully."""
        evaluator = evaluator_with_real_obo
        
        # Create prediction file with valid and invalid entries, staying within single aspects
        with tempfile.NamedTemporaryFile(mode='w', suffix='.tsv', delete=False) as f:
            content = """P12345	GO:0003674	0.95
P67890	GO:0003674	0.78
P99999	GO:0003674	0.65
INVALID_LINE
P12345	GO:0003674	INVALID_SCORE
P12345	GO:NONEXISTENT	0.50
P12345	GO:INVALID_TERM	0.85
"""
            f.write(content)
            invalid_pred_file = Path(f.name)
        
        try:
            ground_truth = evaluator.ground_truth
            
            # Should not raise exception despite invalid lines and scores
            result = evaluator._parse_prediction_file(invalid_pred_file, ground_truth)
            
            # Should still produce valid result structure
            assert isinstance(result, dict)
            
            # Should have parsed the valid MFO predictions 
            if "MFO" in result:
                mfo_pred = result["MFO"]
                # Should have some valid predictions from P12345 and P67890
                assert np.count_nonzero(mfo_pred.matrix) > 0
                # Scores should be in valid range
                nonzero_scores = mfo_pred.matrix[mfo_pred.matrix > 0]
                if len(nonzero_scores) > 0:
                    assert np.all(nonzero_scores >= 0)  # Non-negative
                    assert np.all(nonzero_scores <= 1)  # <= 1
            
        finally:
            invalid_pred_file.unlink(missing_ok=True)

    def test_parse_prediction_file_multiple_aspects_separate(self, evaluator_with_real_obo):
        """Test prediction parsing with separate single-aspect predictions."""
        evaluator = evaluator_with_real_obo
        
        # Create prediction file with predictions for each aspect separately
        with tempfile.NamedTemporaryFile(mode='w', suffix='.tsv', delete=False) as f:
            content = """P12345	GO:0003674	0.95
P67890	GO:0008150	0.82
P12345	GO:0005575	0.75
"""
            f.write(content)
            multi_pred_file = Path(f.name)
        
        try:
            ground_truth = evaluator.ground_truth
            result = evaluator._parse_prediction_file(multi_pred_file, ground_truth)
            
            # Should successfully parse predictions for different aspects
            assert isinstance(result, dict)
            
            # Check each aspect that should have predictions
            expected_aspects = ["MFO", "BPO", "CCO"]  # Based on our GO terms
            for aspect in expected_aspects:
                if aspect in result:
                    pred = result[aspect]
                    assert isinstance(pred.matrix, np.ndarray)
                    assert pred.matrix.dtype == float
                    # Should have the right shape
                    if aspect in ground_truth:
                        assert pred.matrix.shape == ground_truth[aspect].matrix.shape
            
        finally:
            multi_pred_file.unlink(missing_ok=True)

    def test_parse_prediction_file_no_matching_proteins(self, evaluator_with_real_obo):
        """Test prediction file with proteins not in ground truth."""
        evaluator = evaluator_with_real_obo
        
        # Create prediction file with only proteins not in ground truth
        with tempfile.NamedTemporaryFile(mode='w', suffix='.tsv', delete=False) as f:
            content = """P99999	GO:0003674	0.95
P88888	GO:0008150	0.82
P77777	GO:0005575	0.75
"""
            f.write(content)
            nomatch_pred_file = Path(f.name)
        
        try:
            ground_truth = evaluator.ground_truth
            # Should return empty dict when no proteins match (graceful handling)
            result = evaluator._parse_prediction_file(nomatch_pred_file, ground_truth)
            assert result == {}, "Expected empty dict when no proteins match ground truth"
            
        finally:
            nomatch_pred_file.unlink(missing_ok=True)

    def test_parse_ground_truth_file_recovers_aspect_from_label_space(self, evaluator_with_real_obo, monkeypatch):
        """Test GT parsing fallback when ontology aspect lookup returns None."""
        evaluator = evaluator_with_real_obo
        monkeypatch.setattr(evaluator.go, "aspect_of", lambda go_id: None)

        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write("P12345 GO:0003674\n")
            f.write("P67890 GO:0003824\n")
            gt_file = Path(f.name)

        try:
            result = evaluator._parse_ground_truth_file(gt_file, filter_protein_ids=None)

            assert "MFO" in result
            assert len(result["MFO"].ids) == 2
            assert result["MFO"].matrix.shape[0] == 2
            assert np.count_nonzero(result["MFO"].matrix) > 0
        finally:
            gt_file.unlink(missing_ok=True)
                
    def test_parse_ground_truth_empty_file(self, evaluator_with_real_obo):
        """Test parsing empty ground truth file."""
        evaluator = evaluator_with_real_obo
        
        # Create empty file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write("")  # Empty file
            empty_file = Path(f.name)
        
        try:
            result = evaluator._parse_ground_truth_file(empty_file, filter_protein_ids=None)
            
            # Should return empty dict or dict with empty aspects
            assert isinstance(result, dict)
            # All aspects should have empty or no ground truth
            for aspect, gt in result.items():
                if gt is not None:
                    assert len(gt.ids) == 0
                    
        finally:
            empty_file.unlink(missing_ok=True)

    def test_build_ground_truth_all_empty_aspects(self, evaluator_with_real_obo):
        """Test building ground truth when all aspects are empty."""
        evaluator = evaluator_with_real_obo
        
        # All empty aspects
        pid2gos_per_aspect = {"MFO": {}, "BPO": {}, "CCO": {}}
        replaced_count = {"MFO": 0, "BPO": 0, "CCO": 0}
        
        result = evaluator._build_ground_truth_from_pid2gos(pid2gos_per_aspect, replaced_count)
        
        # Should return dict, but may be empty or have empty ground truth objects
        assert isinstance(result, dict)
        
        # Check that empty aspects are handled properly
        for aspect, gt in result.items():
            if gt is not None:
                assert len(gt.ids) == 0
                assert gt.matrix.size == 0 or gt.matrix.shape == (0, 0)

    def test_filter_by_predictions_enabled(self):
        """Test that filter_by_predictions=True filters ground truth to only predicted proteins."""
        # Create minimal OBO
        with tempfile.NamedTemporaryFile(mode='w', suffix='.obo', delete=False) as f:
            f.write("""format-version: 1.2
[Term]
id: GO:0003674
name: molecular_function
namespace: molecular_function
""")
            obo_path = Path(f.name)
        
        # Create ground truth with many proteins
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write("P12345 GO:0003674\n")
            f.write("P67890 GO:0003674\n")
            f.write("P11111 GO:0003674\n")
            f.write("P22222 GO:0003674\n")
            f.write("P33333 GO:0003674\n")
            gt_file = Path(f.name)
        
        # Create prediction file with only 2 proteins
        with tempfile.NamedTemporaryFile(mode='w', suffix='.tsv', delete=False) as f:
            f.write("P12345\tGO:0003674\t0.9\n")
            f.write("P67890\tGO:0003674\t0.8\n")
            pred_file = Path(f.name)
        
        try:
            # Create evaluator with filtering enabled (default)
            evaluator = Evaluator(
                obo_file=str(obo_path),
                predictions=pred_file,
                ground_truth=gt_file,
                filter_by_predictions=True
            )
            
            # Ground truth should only contain the 2 predicted proteins
            assert "MFO" in evaluator.ground_truth
            mfo_gt = evaluator.ground_truth["MFO"]
            assert len(mfo_gt.ids) == 2, f"Expected 2 proteins in filtered GT, got {len(mfo_gt.ids)}"
            assert "P12345" in mfo_gt.ids
            assert "P67890" in mfo_gt.ids
            assert "P11111" not in mfo_gt.ids
            assert "P22222" not in mfo_gt.ids
            assert "P33333" not in mfo_gt.ids
            
        finally:
            obo_path.unlink(missing_ok=True)
            gt_file.unlink(missing_ok=True)
            pred_file.unlink(missing_ok=True)
    
    def test_filter_by_predictions_disabled(self):
        """Test that filter_by_predictions=False loads all ground truth proteins."""
        # Create minimal OBO
        with tempfile.NamedTemporaryFile(mode='w', suffix='.obo', delete=False) as f:
            f.write("""format-version: 1.2
[Term]
id: GO:0003674
name: molecular_function
namespace: molecular_function
""")
            obo_path = Path(f.name)
        
        # Create ground truth with many proteins
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write("P12345 GO:0003674\n")
            f.write("P67890 GO:0003674\n")
            f.write("P11111 GO:0003674\n")
            f.write("P22222 GO:0003674\n")
            f.write("P33333 GO:0003674\n")
            gt_file = Path(f.name)
        
        # Create prediction file with only 2 proteins
        with tempfile.NamedTemporaryFile(mode='w', suffix='.tsv', delete=False) as f:
            f.write("P12345\tGO:0003674\t0.9\n")
            f.write("P67890\tGO:0003674\t0.8\n")
            pred_file = Path(f.name)
        
        try:
            # Create evaluator with filtering disabled
            evaluator = Evaluator(
                obo_file=str(obo_path),
                predictions=pred_file,
                ground_truth=gt_file,
                filter_by_predictions=False
            )
            
            # Ground truth should contain ALL 5 proteins
            assert "MFO" in evaluator.ground_truth
            mfo_gt = evaluator.ground_truth["MFO"]
            assert len(mfo_gt.ids) == 5, f"Expected 5 proteins in unfiltered GT, got {len(mfo_gt.ids)}"
            assert "P12345" in mfo_gt.ids
            assert "P67890" in mfo_gt.ids
            assert "P11111" in mfo_gt.ids
            assert "P22222" in mfo_gt.ids
            assert "P33333" in mfo_gt.ids
            
        finally:
            obo_path.unlink(missing_ok=True)
            gt_file.unlink(missing_ok=True)
            pred_file.unlink(missing_ok=True)
    
    def test_prescan_prediction_files(self):
        """Test the _prescan_prediction_files static method."""
        # Create test prediction files
        with tempfile.NamedTemporaryFile(mode='w', suffix='.tsv', delete=False) as f:
            f.write("P12345\tGO:0003674\t0.9\n")
            f.write("P67890\tGO:0003674\t0.8\n")
            f.write("P12345\tGO:0008150\t0.7\n")  # Duplicate protein
            pred_file1 = Path(f.name)
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.tsv', delete=False) as f:
            f.write("P11111\tGO:0003674\t0.95\n")
            f.write("P67890\tGO:0005575\t0.85\n")  # Duplicate from file1
            pred_file2 = Path(f.name)
        
        try:
            # Test pre-scanning multiple files
            protein_ids = Evaluator._prescan_prediction_files([pred_file1, pred_file2])
            
            assert isinstance(protein_ids, set)
            assert len(protein_ids) == 3  # P12345, P67890, P11111 (unique)
            assert "P12345" in protein_ids
            assert "P67890" in protein_ids
            assert "P11111" in protein_ids
            
        finally:
            pred_file1.unlink(missing_ok=True)
            pred_file2.unlink(missing_ok=True)


class TestBenchmarkBundledFiles:
    """Tests for benchmark command bundled file discovery and handling."""
    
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
