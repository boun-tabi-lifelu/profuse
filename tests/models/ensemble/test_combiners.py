"""
Tests for ensemble combiners (WeightedSumCombiner, etc.).
"""

import pytest
import torch
from profuse.models.ensemble.base import WeightedSumCombiner


class TestWeightedSumCombiner:
    """Test suite for WeightedSumCombiner class."""
    
    def test_single_member_identity(self):
        """Single member with weight=1.0 should return input unchanged."""
        combiner = WeightedSumCombiner(normalize_weights=True)
        
        scores = [torch.tensor([[0.1, 0.9, 0.5]])]  # [1 batch, 3 labels]
        weights = [1.0]
        
        result = combiner(scores, weights)
        
        torch.testing.assert_close(result, scores[0])
    
    def test_identical_members(self):
        """Two identical members with equal weights should produce identical output."""
        combiner = WeightedSumCombiner(normalize_weights=True)
        
        scores_a = torch.tensor([[0.1, 0.9, 0.5]])
        scores = [scores_a, scores_a.clone()]  # Two identical members
        weights = [1.0, 1.0]
        
        result = combiner(scores, weights)
        
        # Average of two identical tensors should be the same tensor
        torch.testing.assert_close(result, scores_a)
    
    def test_weighted_sum_correctness(self):
        """Verify correct weighted combination calculation."""
        combiner = WeightedSumCombiner(normalize_weights=True)
        
        scores = [
            torch.tensor([[1.0, 0.0]]),  # Member 1: strong on label 0
            torch.tensor([[0.0, 1.0]]),  # Member 2: strong on label 1
        ]
        weights = [0.7, 0.3]  # 70% member1, 30% member2
        
        result = combiner(scores, weights)
        
        expected = torch.tensor([[0.7, 0.3]])
        torch.testing.assert_close(result, expected)
    
    def test_weighted_sum_no_normalization(self):
        """Verify weights are not normalized when normalize_weights=False."""
        combiner = WeightedSumCombiner(normalize_weights=False)
        
        scores = [
            torch.tensor([[1.0, 0.0]]),
            torch.tensor([[0.0, 1.0]]),
        ]
        weights = [2.0, 1.0]  # Non-normalized weights
        
        result = combiner(scores, weights)
        
        # With normalize_weights=False: result = 2*[1,0] + 1*[0,1] = [2,1]
        expected = torch.tensor([[2.0, 1.0]])
        torch.testing.assert_close(result, expected)
    
    def test_three_members_weighted_combination(self):
        """Test weighted combination with three members."""
        combiner = WeightedSumCombiner(normalize_weights=True)
        
        scores = [
            torch.tensor([[0.9, 0.1, 0.0]]),  # Strong on label 0
            torch.tensor([[0.0, 0.9, 0.1]]),  # Strong on label 1
            torch.tensor([[0.1, 0.0, 0.9]]),  # Strong on label 2
        ]
        weights = [0.5, 0.3, 0.2]  # Different weights
        
        result = combiner(scores, weights)
        
        # Manual calculation:
        # Label 0: 0.5*0.9 + 0.3*0.0 + 0.2*0.1 = 0.45 + 0 + 0.02 = 0.47
        # Label 1: 0.5*0.1 + 0.3*0.9 + 0.2*0.0 = 0.05 + 0.27 + 0 = 0.32
        # Label 2: 0.5*0.0 + 0.3*0.1 + 0.2*0.9 = 0 + 0.03 + 0.18 = 0.21
        expected = torch.tensor([[0.47, 0.32, 0.21]])
        torch.testing.assert_close(result, expected, atol=1e-6, rtol=1e-5)
    
    def test_batch_size_preservation(self):
        """Verify batch size is preserved in output."""
        combiner = WeightedSumCombiner()
        
        batch_size = 5
        num_labels = 10
        scores = [torch.rand(batch_size, num_labels) for _ in range(3)]
        weights = [1.0, 1.0, 1.0]
        
        result = combiner(scores, weights)
        
        assert result.shape == (batch_size, num_labels)
    
    def test_output_dtype(self):
        """Verify output dtype is float32."""
        combiner = WeightedSumCombiner()
        
        scores = [torch.rand(2, 5) for _ in range(2)]
        weights = [1.0, 1.0]
        
        result = combiner(scores, weights)
        
        assert result.dtype == torch.float32
    
    def test_nan_safety_zero_scores(self):
        """Verify no NaN in output even with all-zero scores."""
        combiner = WeightedSumCombiner()
        
        scores = [torch.zeros(1, 5) for _ in range(2)]
        weights = [1.0, 1.0]
        
        result = combiner(scores, weights)
        
        assert not torch.isnan(result).any()
        torch.testing.assert_close(result, torch.zeros(1, 5))
    
    def test_equal_weights_averaging(self):
        """Verify equal weights produce averaging behavior."""
        combiner = WeightedSumCombiner(normalize_weights=True)
        
        scores = [
            torch.tensor([[0.8, 0.2]]),
            torch.tensor([[0.4, 0.6]]),
        ]
        weights = [1.0, 1.0]  # Equal weights
        
        result = combiner(scores, weights)
        
        # Should be average: (0.8+0.4)/2=0.6, (0.2+0.6)/2=0.4
        expected = torch.tensor([[0.6, 0.4]])
        torch.testing.assert_close(result, expected)
    
    def test_zero_weight_member_ignored(self):
        """Verify members with zero weight are effectively ignored."""
        combiner = WeightedSumCombiner(normalize_weights=True)
        
        scores = [
            torch.tensor([[1.0, 0.0]]),
            torch.tensor([[0.0, 1.0]]),  # This should be ignored
        ]
        weights = [1.0, 0.0]  # Second member has zero weight
        
        result = combiner(scores, weights)
        
        # Should only use first member
        torch.testing.assert_close(result, scores[0])
    
    def test_mismatched_shapes_error(self):
        """Verify error when score tensors have mismatched shapes."""
        combiner = WeightedSumCombiner()
        
        scores = [
            torch.tensor([[0.1, 0.9]]),      # 2 labels
            torch.tensor([[0.5, 0.3, 0.2]]),  # 3 labels - mismatch!
        ]
        weights = [1.0, 1.0]
        
        with pytest.raises(RuntimeError):  # PyTorch will raise RuntimeError for size mismatch
            combiner(scores, weights)
    
    def test_device_consistency(self):
        """Verify output is on same device as input."""
        combiner = WeightedSumCombiner()
        
        device = torch.device("cpu")
        scores = [torch.rand(1, 3, device=device) for _ in range(2)]
        weights = [1.0, 1.0]
        
        result = combiner(scores, weights)
        
        assert result.device == device
    
    def test_large_batch_performance(self):
        """Verify combiner works with large batches."""
        combiner = WeightedSumCombiner()
        
        batch_size = 1000
        num_labels = 500
        scores = [torch.rand(batch_size, num_labels) for _ in range(5)]
        weights = [0.2, 0.2, 0.2, 0.2, 0.2]
        
        result = combiner(scores, weights)
        
        assert result.shape == (batch_size, num_labels)
        assert not torch.isnan(result).any()
