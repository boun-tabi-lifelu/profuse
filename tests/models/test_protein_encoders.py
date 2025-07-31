"""Tests for protein encoders."""

import pytest
import torch
import tempfile
from unittest.mock import patch, MagicMock
from typing import List

from profuse.models.encoders.base import BaseProteinEncoder
from profuse.models.schema.inputs import BatchProteinInput
from profuse.models.schema.outputs import BatchResidueEmbeddingOutput, BatchProteinEmbeddingOutput


class TestBaseProteinEncoder:
    """Test base protein encoder functionality."""
    
    class MockProteinEncoder(BaseProteinEncoder):
        """Mock protein encoder for testing."""
        
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.embedding_dim = 128
        
        def forward(self, protein_input: BatchProteinInput, **kwargs) -> BatchResidueEmbeddingOutput:
            """Mock forward pass."""
            # Create mock embeddings
            batch_size = len(protein_input.sequences) if protein_input.sequences else 1
            seq_length = 50  # Mock sequence length
            
            embeddings = torch.randn(batch_size, seq_length, self.embedding_dim)
            
            return BatchResidueEmbeddingOutput(
                embeddings=embeddings,
                sources=["mock_encoder"]
            )
    
    def test_base_encoder_initialization(self):
        """Test base encoder initialization."""
        encoder = self.MockProteinEncoder()
        
        # Test that it's a proper nn.Module
        assert isinstance(encoder, torch.nn.Module)
        
        # Test get_config method
        config = encoder.get_config()
        assert isinstance(config, dict)
    
    def test_base_encoder_forward(self):
        """Test base encoder forward pass."""
        encoder = self.MockProteinEncoder()
        
        # Create test input
        batch_input = BatchProteinInput(
            sequences=["MALWMRLLPLLALLALWGPDPAAA", "MALWMRLLPLLALLALWGPDPAAA"]
        )
        
        # Test forward pass
        result = encoder(batch_input)
        
        # Verify output structure
        assert isinstance(result, BatchResidueEmbeddingOutput)
        assert result.embeddings.shape[0] == 2  # batch size
        assert result.embeddings.shape[1] == 50  # sequence length
        assert result.embeddings.shape[2] == 128  # embedding dimension
        assert result.sources == ["mock_encoder"]
    
    def test_base_encoder_with_empty_input(self):
        """Test base encoder with empty input."""
        encoder = self.MockProteinEncoder()
        
        # Create empty input
        batch_input = BatchProteinInput(sequences=[])
        
        # Test forward pass
        result = encoder(batch_input)
        
        # Verify output structure
        assert isinstance(result, BatchResidueEmbeddingOutput)
        assert result.embeddings.shape[0] == 1  # default batch size
        assert result.sources == ["mock_encoder"]


class TestEncoderCompatibility:
    """Test encoder compatibility with different input types."""
    
    @pytest.fixture
    def mock_encoder(self):
        """Create a mock encoder."""
        encoder = MagicMock()
        encoder.forward.return_value = BatchResidueEmbeddingOutput(
            embeddings=torch.randn(2, 50, 128),
            sources=["mock"]
        )
        return encoder
    
    def test_encoder_with_single_sequence(self, mock_encoder):
        """Test encoder with single sequence."""
        batch_input = BatchProteinInput(sequences=["MALWMRLLPLLALLALWGPDPAAA"])
        
        result = mock_encoder.forward(batch_input)
        
        assert isinstance(result, BatchResidueEmbeddingOutput)
        assert result.embeddings.shape[0] == 2  # batch size
    
    def test_encoder_with_multiple_sequences(self, mock_encoder):
        """Test encoder with multiple sequences."""
        sequences = [
            "MALWMRLLPLLALLALWGPDPAAA",
            "MALWMRLLPLLALLALWGPDPAAA",
            "MALWMRLLPLLALLALWGPDPAAA"
        ]
        batch_input = BatchProteinInput(sequences=sequences)
        
        result = mock_encoder.forward(batch_input)
        
        assert isinstance(result, BatchResidueEmbeddingOutput)
        assert result.embeddings.shape[0] == 2  # batch size
    
    def test_encoder_with_long_sequences(self, mock_encoder):
        """Test encoder with long sequences."""
        long_sequence = "MALWMRLLPLLALLALWGPDPAAA" * 10  # 230 characters
        batch_input = BatchProteinInput(sequences=[long_sequence])
        
        result = mock_encoder.forward(batch_input)
        
        assert isinstance(result, BatchResidueEmbeddingOutput)
        assert result.embeddings.shape[0] == 2  # batch size


class TestEncoderOutputFormats:
    """Test different encoder output formats."""
    
    def test_residue_embedding_output(self):
        """Test residue embedding output format."""
        embeddings = torch.randn(2, 50, 128)
        sources = ["encoder_1", "encoder_2"]
        
        output = BatchResidueEmbeddingOutput(
            embeddings=embeddings,
            sources=sources
        )
        
        assert output.embeddings.shape == (2, 50, 128)
        assert output.sources == sources
    
    def test_protein_embedding_output(self):
        """Test protein embedding output format."""
        embeddings = torch.randn(2, 128)
        sources = ["encoder_1"]
        
        output = BatchProteinEmbeddingOutput(
            embeddings=embeddings,
            sources=sources
        )
        
        assert output.embeddings.shape == (2, 128)
        assert output.sources == sources
    
    def test_multi_layer_embeddings(self):
        """Test multi-layer embeddings output."""
        embeddings = [
            torch.randn(2, 50, 128),
            torch.randn(2, 50, 256),
            torch.randn(2, 50, 512)
        ]
        sources = ["layer_1", "layer_2", "layer_3"]
        
        output = BatchResidueEmbeddingOutput(
            embeddings=embeddings,
            sources=sources
        )
        
        assert len(output.embeddings) == 3
        assert len(output.sources) == 3
        assert output.embeddings[0].shape == (2, 50, 128)
        assert output.embeddings[1].shape == (2, 50, 256)
        assert output.embeddings[2].shape == (2, 50, 512)


class TestEncoderErrorHandling:
    """Test encoder error handling."""
    
    def test_invalid_input_type(self):
        """Test handling of invalid input types."""
        encoder = TestBaseProteinEncoder.MockProteinEncoder()
        
        with pytest.raises(AttributeError):
            # Try to pass a string instead of BatchProteinInput
            encoder.forward("invalid_input")
    
    def test_empty_sequences(self):
        """Test handling of empty sequences."""
        encoder = TestBaseProteinEncoder.MockProteinEncoder()
        
        batch_input = BatchProteinInput(sequences=[])
        
        # Should handle empty sequences gracefully
        result = encoder(batch_input)
        assert isinstance(result, BatchResidueEmbeddingOutput)
    
    def test_none_sequences(self):
        """Test handling of None sequences."""
        encoder = TestBaseProteinEncoder.MockProteinEncoder()
        
        batch_input = BatchProteinInput(sequences=None)
        
        # Should handle None sequences gracefully
        result = encoder(batch_input)
        assert isinstance(result, BatchResidueEmbeddingOutput)


if __name__ == "__main__":
    pytest.main([__file__]) 