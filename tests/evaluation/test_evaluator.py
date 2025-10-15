"""
Functional tests for Evaluator parsing methods.

Tests the core parsing functionality using a real but minimal Evaluator setup:
- _parse_ground_truth
- _parse_prediction_file  
- _build_ground_truth_from_pid2gos

Uses real OBO file from data/cafa5/go-basic.obo for realistic ontology setup,
but tests parsing methods with controlled temporary files.
"""

import pytest
import tempfile
import numpy as np
from pathlib import Path
from profuse.evaluation.evaluator import Evaluator


class TestEvaluatorParsing:
    """Test Evaluator parsing methods with functional approach."""
    
    @pytest.fixture(scope="class")
    def evaluator_with_real_obo(self):
        """Create Evaluator with real OBO file for testing parsing methods."""
        # Use existing OBO file from test data
        obo_path = Path(__file__).parent.parent.parent / "data" / "cafa5" / "go-basic.obo"
        
        if not obo_path.exists():
            pytest.skip(f"OBO file not found at {obo_path}")
        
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
        result = evaluator._parse_ground_truth(sample_ground_truth_file)
        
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
        result = evaluator._parse_ground_truth(sample_ground_truth_file) 
        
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
            # Should raise ValueError due to empty matrix when no proteins match
            with pytest.raises(ValueError, match="Matrix is empty"):
                result = evaluator._parse_prediction_file(nomatch_pred_file, ground_truth)
            
        finally:
            nomatch_pred_file.unlink(missing_ok=True)
                
    def test_parse_ground_truth_empty_file(self, evaluator_with_real_obo):
        """Test parsing empty ground truth file."""
        evaluator = evaluator_with_real_obo
        
        # Create empty file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write("")  # Empty file
            empty_file = Path(f.name)
        
        try:
            result = evaluator._parse_ground_truth(empty_file)
            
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