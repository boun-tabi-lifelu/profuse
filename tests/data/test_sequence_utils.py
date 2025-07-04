import pytest
import tempfile
import subprocess
import shutil
from pathlib import Path
from unittest.mock import patch, MagicMock
from profuse.data.sequence_utils import (
    _cdhit_word_size,
    cdhit_wrapper,
    filter_by_similarity,
)


class TestCdhitWrapper:
    """Test the cdhit_wrapper function."""
    
    @pytest.fixture
    def sample_sequences(self):
        """Sample sequences for testing."""
        return {
            "P00533": "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
            "P12345": "MKLIVTALAGALAGVLA",
            "Q98765": "MKRANDOMSEQUENCE"
        }
    
    def test_invalid_threshold_too_low(self, sample_sequences):
        """Test that invalid threshold raises ValueError."""
        ids = list(sample_sequences.keys())
        sequences = list(sample_sequences.values())
        
        with pytest.raises(AssertionError, match="Threshold must be in"):
            cdhit_wrapper(ids, sequences, threshold=0.3)
    
    def test_invalid_threshold_too_high(self, sample_sequences):
        """Test that invalid threshold raises ValueError."""
        ids = list(sample_sequences.keys())
        sequences = list(sample_sequences.values())
        
        with pytest.raises(AssertionError, match="Threshold must be in"):
            cdhit_wrapper(ids, sequences, threshold=1.1)
    
    @patch('shutil.which')
    def test_cd_hit_not_installed(self, mock_which, sample_sequences):
        """Test that missing CD-HIT raises AssertionError."""
        mock_which.return_value = None
        ids = list(sample_sequences.keys())
        sequences = list(sample_sequences.values())
        
        with pytest.raises(AssertionError, match="CD-HIT must be installed"):
            cdhit_wrapper(ids, sequences, threshold=0.95)
    
    @patch('shutil.which')
    @patch('subprocess.run')
    @patch('tempfile.TemporaryDirectory')
    def test_cdhit_wrapper_success(self, mock_tempdir, mock_run, mock_which, sample_sequences):
        """Test successful CD-HIT wrapper execution."""
        # Mock CD-HIT installation
        mock_which.return_value = "/usr/bin/cd-hit"
        
        # Mock temporary directory
        mock_tempdir.return_value.__enter__.return_value = "/tmp/test"
        
        # Mock subprocess run
        mock_run.return_value = MagicMock()
        
        # Mock cluster file content
        cluster_content = [
            ">Cluster 0",
            "0\t123aa, >P00533... at 100%",
            "1\t123aa, >P12345... at 95%",
            ">Cluster 1", 
            "0\t67aa, >Q98765... at 100%"
        ]
        
        with patch('builtins.open', create=True) as mock_open:
            mock_open.return_value.__enter__.return_value = cluster_content
            
            ids = list(sample_sequences.keys())
            sequences = list(sample_sequences.values())
            
            pdb2cluster, cluster2pdb = cdhit_wrapper(ids, sequences, threshold=0.95)
            
            # Verify results
            assert pdb2cluster["P00533"] == 0
            assert pdb2cluster["P12345"] == 0
            assert pdb2cluster["Q98765"] == 1
            
            assert cluster2pdb[0] == ["P00533", "P12345"]
            assert cluster2pdb[1] == ["Q98765"]
            
            # Verify subprocess was called correctly
            mock_run.assert_called_once()
            call_args = mock_run.call_args[0][0]
            assert "cd-hit" in call_args
            assert "-c" in call_args
            assert "0.95" in call_args


class TestFilterBySimilarity:
    """Test the filter_by_similarity function."""
    
    @pytest.fixture
    def train_sequences(self):
        """Sample train sequences."""
        return {
            "P00533": "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
            "P12345": "MKLIVTALAGALAGVLA"
        }
    
    @pytest.fixture
    def test_sequences(self):
        """Sample test sequences."""
        return {
            "Q98765": "MKRANDOMSEQUENCE",
            "X12345": "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",  # Similar to P00533
            "Y67890": "COMPLETELYDIFFERENTSEQUENCE"
        }
    
    @patch('subprocess.run')
    @patch('tempfile.TemporaryDirectory')
    def test_filter_by_similarity_no_matches(self, mock_tempdir, mock_run, train_sequences, test_sequences):
        """Test filtering when no test sequences match train sequences."""
        # Mock temporary directory
        mock_tempdir.return_value.__enter__.return_value = "/tmp/test"
        
        # Mock subprocess run
        mock_run.return_value = MagicMock()
        
        # Mock cluster file content - no test sequences clustered with train
        cluster_content = [
            ">Cluster 0",
            "0\t123aa, >train|P00533... at 100%",
            ">Cluster 1",
            "0\t123aa, >train|P12345... at 100%",
            ">Cluster 2", 
            "0\t67aa, >test|Q98765... at 100%",
            ">Cluster 3",
            "0\t123aa, >test|X12345... at 100%",
            ">Cluster 4",
            "0\t123aa, >test|Y67890... at 100%"
        ]
        
        with patch('builtins.open', create=True) as mock_open:
            mock_open.return_value.__enter__.return_value = cluster_content
            
            filtered_ids = filter_by_similarity(train_sequences, test_sequences, threshold=0.3)
            
            # All test sequences should be kept since none are clustered with train
            assert set(filtered_ids) == {"Q98765", "X12345", "Y67890"}
    
    @patch('subprocess.run')
    @patch('tempfile.TemporaryDirectory')
    def test_filter_by_similarity_with_matches(self, mock_tempdir, mock_run, train_sequences, test_sequences):
        """Test filtering when some test sequences match train sequences."""
        # Mock temporary directory
        mock_tempdir.return_value.__enter__.return_value = "/tmp/test"
        
        # Mock subprocess run
        mock_run.return_value = MagicMock()
        
        # Mock cluster file content - X12345 clustered with P00533
        cluster_content = [
            ">Cluster 0",
            "0\t123aa, >train|P00533... at 100%",
            "1\t123aa, >test|X12345... at 95%",  # This should be filtered out
            ">Cluster 1",
            "0\t123aa, >train|P12345... at 100%",
            ">Cluster 2", 
            "0\t67aa, >test|Q98765... at 100%",
            ">Cluster 3",
            "0\t123aa, >test|Y67890... at 100%"
        ]
        
        with patch('builtins.open', create=True) as mock_open:
            mock_open.return_value.__enter__.return_value = cluster_content
            
            filtered_ids = filter_by_similarity(train_sequences, test_sequences, threshold=0.3)
            
            # X12345 should be filtered out, others kept
            assert set(filtered_ids) == {"Q98765", "Y67890"}
            assert "X12345" not in filtered_ids
    
    @patch('subprocess.run')
    @patch('tempfile.TemporaryDirectory')
    def test_filter_by_similarity_empty_test(self, mock_tempdir, mock_run, train_sequences):
        """Test filtering with empty test sequences."""
        # Mock temporary directory
        mock_tempdir.return_value.__enter__.return_value = "/tmp/test"
        
        # Mock subprocess run
        mock_run.return_value = MagicMock()
        
        filtered_ids = filter_by_similarity(train_sequences, {}, threshold=0.3)
        
        # Should return empty list
        assert filtered_ids == []
    
    @patch('subprocess.run')
    @patch('tempfile.TemporaryDirectory')
    def test_filter_by_similarity_empty_train(self, mock_tempdir, mock_run, test_sequences):
        """Test filtering with empty train sequences."""
        # Mock temporary directory
        mock_tempdir.return_value.__enter__.return_value = "/tmp/test"
        
        # Mock subprocess run
        mock_run.return_value = MagicMock()
        
        filtered_ids = filter_by_similarity({}, test_sequences, threshold=0.3)
        
        # All test sequences should be kept
        assert set(filtered_ids) == set(test_sequences.keys())

class TestIntegration:
    """Integration tests that require actual CD-HIT or MMseqs installation."""
    
    @pytest.mark.skipif(not shutil.which("cd-hit"), reason="CD-HIT not installed")
    def test_cdhit_wrapper_integration(self):
        """Integration test for cdhit_wrapper with actual CD-HIT."""
        ids = ["P00533", "P12345", "Q98765"]
        sequences = [
            "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
            "MKLIVTALAGALAGVLA",
            "MKRANDOMSEQUENCE"
        ]
        
        pdb2cluster, cluster2pdb = cdhit_wrapper(ids, sequences, threshold=0.95)
        
        # Verify basic structure
        assert isinstance(pdb2cluster, dict)
        assert isinstance(cluster2pdb, dict)
        assert len(pdb2cluster) == len(ids)
        
        # Verify all IDs are in the mapping
        for id_ in ids:
            assert id_ in pdb2cluster
    
    @pytest.mark.skipif(not shutil.which("cd-hit"), reason="CD-HIT not installed")
    def test_filter_by_similarity_integration(self):
        """Integration test for filter_by_similarity with actual CD-HIT."""
        train_seqs = {
            "P00533": "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
            "P12345": "MKLIVTALAGALAGVLA"
        }
        test_seqs = {
            "Q98765": "MKRANDOMSEQUENCE",
            "X12345": "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",  # Same as P00533
            "Y67890": "COMPLETELYDIFFERENTSEQUENCE"
        }
        
        filtered_ids = filter_by_similarity(train_seqs, test_seqs, threshold=0.9)
        
        # X12345 should be filtered out (identical to P00533)
        assert "X12345" not in filtered_ids
        assert "Q98765" in filtered_ids
        assert "Y67890" in filtered_ids 