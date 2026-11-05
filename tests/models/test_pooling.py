"""Tests for pooling architectures."""

import pytest
import torch
import torch.nn as nn
from unittest.mock import MagicMock

from profuse.models.encoders.base import PrecomputedProteinEncoder
from profuse.models.pooling.base import BasePooling, MeanPooling, MaxPooling, ReducePooling
from profuse.models.schema.outputs import BatchResidueEmbeddingOutput, BatchProteinEmbeddingOutput


class TestBasePooling:
    """Test base pooling functionality."""
    
    def test_base_pooling_initialization(self):
        """Test base pooling initialization."""
        pooling = BasePooling()
        
        # Test that it's a proper nn.Module
        assert isinstance(pooling, torch.nn.Module)
    
    def test_base_pooling_forward_not_implemented(self):
        """Test that base pooling forward raises NotImplementedError."""
        pooling = BasePooling()
        
        # Create mock input
        mock_input = MagicMock()
        
        with pytest.raises(NotImplementedError):
            pooling.forward(mock_input)


class TestMeanPooling:
    """Test mean pooling functionality."""
    
    @pytest.fixture
    def mean_pooling(self):
        """Create mean pooling instance."""
        return MeanPooling()
    
    @pytest.fixture
    def mock_residue_embeddings(self):
        """Create mock residue embeddings."""
        # Single protein, single layer
        embeddings = torch.randn(1, 50, 128)  # batch_size=1, seq_len=50, hidden_dim=128
        return BatchResidueEmbeddingOutput(
            embeddings=embeddings,
            sources=["test_encoder"]
        )
    
    @pytest.fixture
    def mock_batch_residue_embeddings(self):
        """Create mock batch residue embeddings."""
        # Multiple proteins, single layer
        embeddings = torch.randn(2, 50, 128)  # batch_size=2, seq_len=50, hidden_dim=128
        return BatchResidueEmbeddingOutput(
            embeddings=embeddings,
            sources=["test_encoder"]
        )
    
    @pytest.fixture
    def mock_multi_layer_embeddings(self):
        """Create mock multi-layer embeddings."""
        # Single protein, multiple layers
        embeddings = [
            torch.randn(1, 50, 128),  # layer 1
            torch.randn(1, 50, 256),  # layer 2
            torch.randn(1, 50, 512)   # layer 3
        ]
        return BatchResidueEmbeddingOutput(
            embeddings=embeddings,
            sources=["layer_1", "layer_2", "layer_3"]
        )
    
    def test_mean_pooling_initialization(self, mean_pooling):
        """Test mean pooling initialization."""
        assert isinstance(mean_pooling, MeanPooling)
        assert isinstance(mean_pooling, BasePooling)
    
    def test_mean_pooling_single_protein(self, mean_pooling, mock_residue_embeddings):
        """Test mean pooling with single protein."""
        result = mean_pooling(mock_residue_embeddings)
        
        # Verify output structure
        assert isinstance(result, BatchProteinEmbeddingOutput)
        assert result.embeddings.shape == (1, 128)  # batch_size=1, hidden_dim=128
        assert result.sources == ["test_encoder"]
        
        # Verify that it's actually a mean (not just random)
        input_mean = mock_residue_embeddings.embeddings.mean(dim=1)
        torch.testing.assert_close(result.embeddings, input_mean)
    
    def test_mean_pooling_batch_proteins(self, mean_pooling, mock_batch_residue_embeddings):
        """Test mean pooling with batch of proteins."""
        result = mean_pooling(mock_batch_residue_embeddings)
        
        # Verify output structure
        assert isinstance(result, BatchProteinEmbeddingOutput)
        assert result.embeddings.shape == (2, 128)  # batch_size=2, hidden_dim=128
        assert result.sources == ["test_encoder"]
        
        # Verify that it's actually a mean
        input_mean = mock_batch_residue_embeddings.embeddings.mean(dim=1)
        torch.testing.assert_close(result.embeddings, input_mean)
    
    def test_mean_pooling_multi_layer(self, mean_pooling, mock_multi_layer_embeddings):
        """Test mean pooling with multiple layers."""
        result = mean_pooling(mock_multi_layer_embeddings)
        
        # Verify output structure
        assert isinstance(result, BatchProteinEmbeddingOutput)
        assert isinstance(result.embeddings, list)
        assert len(result.embeddings) == 3
        
        # Verify shapes for each layer
        assert result.embeddings[0].shape == (1, 128)  # layer 1
        assert result.embeddings[1].shape == (1, 256)  # layer 2
        assert result.embeddings[2].shape == (1, 512)  # layer 3
        assert result.sources == ["layer_1", "layer_2", "layer_3"]
        
        # Verify that each is actually a mean
        for i, layer_embeddings in enumerate(mock_multi_layer_embeddings.embeddings):
            expected_mean = layer_embeddings.mean(dim=1)
            torch.testing.assert_close(result.embeddings[i], expected_mean)
    
    def test_mean_pooling_with_mask(self, mean_pooling):
        """Test mean pooling with attention mask."""
        # Create embeddings with padding
        embeddings = torch.randn(2, 10, 128)  # batch_size=2, seq_len=10, hidden_dim=128
        
        # Create attention mask (1 for real tokens, 0 for padding)
        attention_mask = torch.tensor([
            [1, 1, 1, 1, 1, 0, 0, 0, 0, 0],  # first protein has 5 tokens
            [1, 1, 1, 1, 1, 1, 1, 1, 0, 0]   # second protein has 8 tokens
        ])
        
        residue_embeddings = BatchResidueEmbeddingOutput(
            embeddings=embeddings,
            sources=["test_encoder"],
            batch_info=attention_mask
        )
        
        result = mean_pooling(residue_embeddings)
        
        # Verify output structure
        assert isinstance(result, BatchProteinEmbeddingOutput)
        assert result.embeddings.shape == (2, 128)
        
        # Verify that padding is ignored in mean calculation
        for i in range(2):
            mask = attention_mask[i].unsqueeze(-1)  # (seq_len, 1)
            masked_embeddings = embeddings[i] * mask  # (seq_len, hidden_dim)
            expected_mean = masked_embeddings.sum(dim=0) / mask.sum()
            torch.testing.assert_close(result.embeddings[i], expected_mean)


class TestMaxPooling:
    """Test max pooling functionality."""
    
    @pytest.fixture
    def max_pooling(self):
        """Create max pooling instance."""
        return MaxPooling()
    
    @pytest.fixture
    def mock_residue_embeddings(self):
        """Create mock residue embeddings."""
        embeddings = torch.randn(1, 50, 128)  # batch_size=1, seq_len=50, hidden_dim=128
        return BatchResidueEmbeddingOutput(
            embeddings=embeddings,
            sources=["test_encoder"]
        )
    
    def test_max_pooling_initialization(self, max_pooling):
        """Test max pooling initialization."""
        assert isinstance(max_pooling, MaxPooling)
        assert isinstance(max_pooling, BasePooling)
    
    def test_max_pooling_single_protein(self, max_pooling, mock_residue_embeddings):
        """Test max pooling with single protein."""
        result = max_pooling(mock_residue_embeddings)
        
        # Verify output structure
        assert isinstance(result, BatchProteinEmbeddingOutput)
        assert result.embeddings.shape == (1, 128)  # batch_size=1, hidden_dim=128
        assert result.sources == ["test_encoder"]
        
        # Verify that it's actually a max (not just random)
        input_max = mock_residue_embeddings.embeddings.max(dim=1)[0]
        torch.testing.assert_close(result.embeddings, input_max)
    
    def test_max_pooling_with_mask(self, max_pooling):
        """Test max pooling with attention mask."""
        # Create embeddings with padding
        embeddings = torch.randn(2, 10, 128)  # batch_size=2, seq_len=10, hidden_dim=128
        
        # Create attention mask (1 for real tokens, 0 for padding)
        attention_mask = torch.tensor([
            [1, 1, 1, 1, 1, 0, 0, 0, 0, 0],  # first protein has 5 tokens
            [1, 1, 1, 1, 1, 1, 1, 1, 0, 0]   # second protein has 8 tokens
        ])
        
        residue_embeddings = BatchResidueEmbeddingOutput(
            embeddings=embeddings,
            sources=["test_encoder"],
            batch_info=attention_mask
        )
        
        result = max_pooling(residue_embeddings)
        
        # Verify output structure
        assert isinstance(result, BatchProteinEmbeddingOutput)
        assert result.embeddings.shape == (2, 128)
        
        # Verify that padding is ignored in max calculation
        for i in range(2):
            mask = attention_mask[i].unsqueeze(-1)  # (seq_len, 1)
            masked_embeddings = embeddings[i] * mask  # (seq_len, hidden_dim)
            # Set padding to very negative values so they don't affect max
            masked_embeddings = masked_embeddings + (1 - mask) * -1e9
            expected_max = masked_embeddings.max(dim=0)[0]
            torch.testing.assert_close(result.embeddings[i], expected_max)


class TestPaddingFromResidueIndices:
    """Zero-padded (B, L, D) batches carry lengths via residue_indices, not batch_info."""

    @staticmethod
    def _padded(lengths, dim=8, fill=0.0):
        torch.manual_seed(0)
        proteins = [torch.randn(n, dim) for n in lengths]
        padded = torch.full((len(lengths), max(lengths), dim), fill)
        for i, x in enumerate(proteins):
            padded[i, : x.shape[0]] = x
        return proteins, padded

    @pytest.mark.parametrize("reduce_fn", ["mean", "sum", "max"])
    def test_padding_is_ignored(self, reduce_fn):
        proteins, padded = self._padded([3, 7, 5], fill=0.0)
        out = ReducePooling(reduce_fn)(
            BatchResidueEmbeddingOutput(
                embeddings=padded,
                residue_indices=[list(range(x.shape[0])) for x in proteins],
            )
        )
        expected = torch.stack([
            {"mean": x.mean(0), "sum": x.sum(0), "max": x.max(0).values}[reduce_fn]
            for x in proteins
        ])
        torch.testing.assert_close(out.embeddings, expected)

    def test_pooled_protein_does_not_depend_on_batch_partners(self):
        """A protein's embedding must not change with the longest protein in its batch."""
        proteins, padded = self._padded([4, 20])
        indices = [list(range(x.shape[0])) for x in proteins]
        batched = MeanPooling()(BatchResidueEmbeddingOutput(embeddings=padded, residue_indices=indices))
        alone = MeanPooling()(BatchResidueEmbeddingOutput(embeddings=proteins[0][None]))
        torch.testing.assert_close(batched.embeddings[0], alone.embeddings[0])

    def test_multi_source_list_uses_each_source_length(self):
        proteins, padded = self._padded([2, 6])
        wider = torch.cat([padded, torch.zeros(2, 3, 8)], dim=1)  # second source padded further
        out = MeanPooling()(
            BatchResidueEmbeddingOutput(
                embeddings=[padded, wider],
                residue_indices=[list(range(x.shape[0])) for x in proteins],
            )
        )
        expected = torch.stack([x.mean(0) for x in proteins])
        torch.testing.assert_close(out.embeddings[0], expected)
        torch.testing.assert_close(out.embeddings[1], expected)

    @pytest.mark.parametrize("reduce_fn", ["mean", "sum", "max"])
    def test_empty_protein_pools_to_zeros(self, reduce_fn):
        """Missing ids in the residue stores come back as zero-length embeddings."""
        _, padded = self._padded([0, 4], fill=-5.0)
        out = ReducePooling(reduce_fn)(
            BatchResidueEmbeddingOutput(embeddings=padded, residue_indices=[[], list(range(4))])
        )
        torch.testing.assert_close(out.embeddings[0], torch.zeros(8))
        assert torch.isfinite(out.embeddings).all()

    def test_batch_size_mismatch_raises(self):
        with pytest.raises(ValueError, match="residue_indices"):
            MeanPooling()(
                BatchResidueEmbeddingOutput(embeddings=torch.randn(2, 5, 8), residue_indices=[[0, 1]])
            )

    def test_precomputed_encoder_output_is_masked(self):
        """End to end: featurizer-style padding + __lengths -> encoder -> pooling."""
        proteins, padded = self._padded([3, 9, 6])
        encoder = PrecomputedProteinEncoder(feature_key="esm1b", level="residue")
        batch = MagicMock()
        batch.features = {
            "esm1b": padded,
            "esm1b__lengths": torch.tensor([x.shape[0] for x in proteins]),
        }
        for pooling, reduce in [(MeanPooling(), lambda x: x.mean(0)), (MaxPooling(), lambda x: x.max(0).values)]:
            out = pooling(encoder(batch))
            torch.testing.assert_close(out.embeddings, torch.stack([reduce(x) for x in proteins]))


class TestPoolingScatterErrors:
    """Tests for scatter-style pooling edge cases."""

    def test_2d_without_batch_info_raises(self):
        """2D embeddings without batch_info must raise, not silently pass through."""
        pool = MeanPooling()
        residue_emb = BatchResidueEmbeddingOutput(
            embeddings=torch.randn(16, 64),  # [N_total, D] — scatter-style
            sources=["gnn"],
            batch_info=None,
        )
        with pytest.raises(ValueError, match="batch_info is None"):
            pool(residue_emb)

    def test_2d_with_batch_info_reduces(self):
        """2D embeddings with batch_info scatter-reduces to [B, D]."""
        pool = MeanPooling()
        batch_info = torch.tensor([0, 0, 0, 1, 1, 1, 1, 2])  # 3 proteins
        residue_emb = BatchResidueEmbeddingOutput(
            embeddings=torch.randn(8, 32),
            sources=["gnn"],
            batch_info=batch_info,
        )
        result = pool(residue_emb)
        assert isinstance(result, BatchProteinEmbeddingOutput)
        assert result.embeddings.shape == (3, 32)


class TestPoolingIntegration:
    """Integration tests for pooling architectures."""

    @pytest.fixture
    def mock_encoder_output(self):
        """Create mock encoder output."""
        embeddings = torch.randn(2, 50, 128)  # batch_size=2, seq_len=50, hidden_dim=128
        return BatchResidueEmbeddingOutput(
            embeddings=embeddings,
            sources=["test_encoder"]
        )
    
    def test_pooling_pipeline(self, mock_encoder_output):
        """Test complete pooling pipeline."""
        # Test mean pooling
        mean_pooling = MeanPooling()
        mean_result = mean_pooling(mock_encoder_output)
        assert mean_result.embeddings.shape == (2, 128)
        
        # Test max pooling
        max_pooling = MaxPooling()
        max_result = max_pooling(mock_encoder_output)
        assert max_result.embeddings.shape == (2, 128)
        
    
    def test_pooling_with_different_batch_sizes(self):
        """Test pooling with different batch sizes."""
        mean_pooling = MeanPooling()
        
        for batch_size in [1, 2, 4, 8]:
            embeddings = torch.randn(batch_size, 50, 128)
            residue_embeddings = BatchResidueEmbeddingOutput(
                embeddings=embeddings,
                sources=["test_encoder"]
            )
            
            result = mean_pooling(residue_embeddings)
            assert result.embeddings.shape == (batch_size, 128)
    
    def test_pooling_with_different_sequence_lengths(self):
        """Test pooling with different sequence lengths."""
        mean_pooling = MeanPooling()
        
        for seq_len in [10, 50, 100, 200]:
            embeddings = torch.randn(2, seq_len, 128)
            residue_embeddings = BatchResidueEmbeddingOutput(
                embeddings=embeddings,
                sources=["test_encoder"]
            )
            
            result = mean_pooling(residue_embeddings)
            assert result.embeddings.shape == (2, 128)


class TestMultiHeadAttentionPooling:
    """SPROF-GO-style residue MLP + multi-head attention pooling."""

    @pytest.fixture
    def pooling(self):
        from profuse.models.pooling.attention import MultiHeadAttentionPooling

        torch.manual_seed(0)
        return MultiHeadAttentionPooling(input_dim=16, hidden_dim=8, num_heads=4, attention_dim=6).eval()

    def test_output_shape(self, pooling):
        out = pooling(BatchResidueEmbeddingOutput(embeddings=torch.randn(3, 7, 16), sources=["esm1b"]))
        assert isinstance(out, BatchProteinEmbeddingOutput)
        assert out.embeddings.shape == (3, pooling.output_dim) == (3, 32)
        assert out.sources == ["esm1b"]

    def test_padding_is_ignored_via_residue_indices(self, pooling):
        x = torch.randn(1, 5, 16)
        padded = torch.cat([x, 100 * torch.randn(1, 3, 16)], dim=1)
        alone = pooling(BatchResidueEmbeddingOutput(embeddings=x))
        masked = pooling(BatchResidueEmbeddingOutput(embeddings=padded, residue_indices=[list(range(5))]))
        assert torch.allclose(alone.embeddings, masked.embeddings, atol=1e-5)

    def test_padding_is_ignored_via_batch_info_mask(self, pooling):
        x = torch.randn(2, 6, 16)
        mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]])
        out = pooling(BatchResidueEmbeddingOutput(embeddings=x, batch_info=mask))
        first = pooling(BatchResidueEmbeddingOutput(embeddings=x[:1, :4]))
        assert torch.allclose(out.embeddings[0], first.embeddings[0], atol=1e-5)

    def test_rejects_unpadded_lists(self, pooling):
        with pytest.raises(ValueError, match=r"\(B, L, D\)"):
            pooling(BatchResidueEmbeddingOutput(embeddings=[torch.randn(5, 16)]))

    def test_factory_builds_attention_pooling(self):
        from profuse.models.pooling import get_pooling_module
        from profuse.models.pooling.attention import MultiHeadAttentionPooling

        assert isinstance(get_pooling_module("attention", input_dim=16), MultiHeadAttentionPooling)


if __name__ == "__main__":
    pytest.main([__file__]) 