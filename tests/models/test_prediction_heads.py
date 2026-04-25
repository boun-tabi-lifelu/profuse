"""Tests for prediction heads."""

import pytest
import torch
import torch.nn as nn
from torch.nn import ReLU, Dropout
from unittest.mock import MagicMock

from profuse.models.prediction_heads.classifier import FunctionPredictionHead
from profuse.models.schema.outputs import BatchProteinEmbeddingOutput, BatchAnnotationOutput


class TestFunctionPredictionHead:
    """Test function prediction head functionality."""
    
    @pytest.fixture
    def mock_protein_embeddings(self):
        """Create mock protein embeddings."""
        embeddings = torch.randn(2, 128)  # batch_size=2, embedding_dim=128
        return BatchProteinEmbeddingOutput(
            embeddings=embeddings,
            sources=["test_encoder"]
        )
    
    @pytest.fixture
    def mock_multi_layer_embeddings(self):
        """Create mock multi-layer protein embeddings."""
        embeddings = [
            torch.randn(2, 128),  # layer 1
            torch.randn(2, 256),  # layer 2
            torch.randn(2, 512)   # layer 3
        ]
        return BatchProteinEmbeddingOutput(
            embeddings=embeddings,
            sources=["layer_1", "layer_2", "layer_3"]
        )
    
    def test_function_prediction_head_initialization(self):
        """Test function prediction head initialization."""
        head = FunctionPredictionHead(
            input_dim=128,
            output_dim=10,
            hidden_dims=[64, 32]
        )
        
        # Test that it's a proper nn.Module
        assert isinstance(head, torch.nn.Module)
        
        # Test that layers are properly initialized
        assert hasattr(head, 'architecture')
        print(head.architecture.layers)
        assert len(head.architecture.layers) == 7  #
        
        # Test layer dimensions
        assert head.architecture.layers[0].in_features == 128
        assert head.architecture.layers[0].out_features == 64
        assert isinstance(head.architecture.layers[1], ReLU)
        assert isinstance(head.architecture.layers[2], Dropout)
        assert head.architecture.layers[3].in_features == 64
        assert head.architecture.layers[3].out_features == 32
        assert isinstance(head.architecture.layers[4], ReLU)
        assert isinstance(head.architecture.layers[5], Dropout)
        assert head.architecture.layers[6].in_features == 32
        assert head.architecture.layers[6].out_features == 10
    
    def test_function_prediction_head_forward(self, mock_protein_embeddings):
        """Test function prediction head forward pass."""
        head = FunctionPredictionHead(
            input_dim=128,
            output_dim=10,
            hidden_dims=[64, 32]
        )
        
        result = head(mock_protein_embeddings)
        
        # Verify output structure
        assert isinstance(result, BatchAnnotationOutput)
        assert result.logits.shape == (2, 10)  # batch_size=2, num_classes=10

    
    def test_function_prediction_head_multi_layer(self, mock_multi_layer_embeddings):
        """Test function prediction head with multi-layer embeddings."""
        head = FunctionPredictionHead(
            input_dim=896,  # 128 + 256 + 512
            output_dim=10,
            hidden_dims=[64, 32]
        )
        
        with pytest.raises(ValueError, match="BatchEmbeddingOutput must contain a single tensor."):
            result = head(mock_multi_layer_embeddings)



    def test_function_prediction_head_different_output_dims(self, mock_protein_embeddings):
        """Test function prediction head with different output dimensions."""
        for output_dim in [1, 5, 10, 50, 100]:
            head = FunctionPredictionHead(
                input_dim=128,
                output_dim=output_dim,
                hidden_dims=[64]
            )
            
            result = head(mock_protein_embeddings)
            
            # Verify output structure
            assert isinstance(result, BatchAnnotationOutput)
            assert result.logits.shape == (2, output_dim)
    
    def test_function_prediction_head_different_hidden_dims(self, mock_protein_embeddings):
        """Test function prediction head with different hidden dimensions."""
        hidden_dims_configs = [
            [],  # No hidden layers
            [64],  # One hidden layer
            [64, 32],  # Two hidden layers
            [128, 64, 32],  # Three hidden layers
            [256, 128, 64, 32]  # Four hidden layers
        ]
        
        for hidden_dims in hidden_dims_configs:
            head = FunctionPredictionHead(
                input_dim=128,
                output_dim=10,
                hidden_dims=hidden_dims
            )
            
            result = head(mock_protein_embeddings)
            
            # Verify output structure
            assert isinstance(result, BatchAnnotationOutput)
            assert result.logits.shape == (2, 10)
    
    def test_function_prediction_head_dropout(self, mock_protein_embeddings):
        """Test function prediction head with dropout."""
        head = FunctionPredictionHead(
            input_dim=128,
            output_dim=10,
            hidden_dims=[64, 32],
            dropout=0.5
        )
        
        # Test in training mode
        head.train()
        result_train = head(mock_protein_embeddings)
        
        # Test in evaluation mode
        head.eval()
        result_eval = head(mock_protein_embeddings)
        
        # Verify output structure
        assert isinstance(result_train, BatchAnnotationOutput)
        assert isinstance(result_eval, BatchAnnotationOutput)
        assert result_train.logits.shape == (2, 10)
        assert result_eval.logits.shape == (2, 10)
    
    def test_function_prediction_head_get_config(self):
        """Test function prediction head configuration."""
        head = FunctionPredictionHead(
            input_dim=128,
            output_dim=10,
            hidden_dims=[64, 32],
            dropout=0.3,
            activation="relu"
        )
        
        config = head.get_config()
        
        # Verify configuration
        assert config["input_dim"] == 128
        assert config["output_dim"] == 10
        assert config["hidden_dims"] == [64, 32]
        assert config["dropout"] == 0.3
        assert config["activation"] == "relu"
        assert config["residual"] is False

    def test_function_prediction_head_residual_adds_input(self, mock_protein_embeddings):
        """Residual mode refines classwise scores instead of replacing them."""
        head = FunctionPredictionHead(
            input_dim=128,
            output_dim=128,
            hidden_dims=[],
            residual=True,
        )
        for parameter in head.architecture.parameters():
            parameter.data.zero_()

        result = head(mock_protein_embeddings)

        assert torch.allclose(result.logits, mock_protein_embeddings.embeddings)
        assert head.get_config()["residual"] is True
    
    def test_function_prediction_head_invalid_input_dim(self, mock_protein_embeddings):
        """Test function prediction head with invalid input dimension."""
        # Create embeddings with different dimension
        embeddings = torch.randn(2, 256)  # embedding_dim=256
        protein_embeddings = BatchProteinEmbeddingOutput(
            embeddings=embeddings,
            sources=["test_encoder"]
        )
        
        # Try to use head with wrong input dimension
        head = FunctionPredictionHead(
            input_dim=128,  # Wrong dimension
            output_dim=10,
            hidden_dims=[64]
        )
        
        with pytest.raises(RuntimeError):
            head(protein_embeddings)
    
    def test_function_prediction_head_empty_hidden_dims(self, mock_protein_embeddings):
        """Test function prediction head with empty hidden dimensions."""
        head = FunctionPredictionHead(
            input_dim=128,
            output_dim=10,
            hidden_dims=[]  # No hidden layers
        )
        
        result = head(mock_protein_embeddings)
        
        # Verify output structure
        assert isinstance(result, BatchAnnotationOutput)
        assert result.logits.shape == (2, 10)
    
    def test_function_prediction_head_different_activations(self, mock_protein_embeddings):
        """Test function prediction head with different activation functions."""
        activations = ["relu", "tanh", "silu", "gelu"]
        
        for activation in activations:
            head = FunctionPredictionHead(
                input_dim=128,
                output_dim=10,
                hidden_dims=[64],
                activation=activation
            )
            
            result = head(mock_protein_embeddings)
            
            # Verify output structure
            assert isinstance(result, BatchAnnotationOutput)
            assert result.logits.shape == (2, 10)


class TestPredictionHeadIntegration:
    """Integration tests for prediction heads."""
    
    @pytest.fixture
    def mock_encoder_pipeline(self):
        """Create mock encoder pipeline output."""
        embeddings = torch.randn(2, 128)  # batch_size=2, embedding_dim=128
        return BatchProteinEmbeddingOutput(
            embeddings=embeddings,
            sources=["test_encoder"]
        )
    
    def test_prediction_head_pipeline(self, mock_encoder_pipeline):
        """Test complete prediction head pipeline."""
        head = FunctionPredictionHead(
            input_dim=128,
            output_dim=10,
            hidden_dims=[64, 32]
        )
        
        result = head(mock_encoder_pipeline)
        
        # Verify output structure
        assert isinstance(result, BatchAnnotationOutput)
        assert result.logits.shape == (2, 10)
        
    
    def test_prediction_head_with_different_batch_sizes(self):
        """Test prediction head with different batch sizes."""
        head = FunctionPredictionHead(
            input_dim=128,
            output_dim=10,
            hidden_dims=[64]
        )
        
        for batch_size in [1, 2, 4, 8]:
            embeddings = torch.randn(batch_size, 128)
            protein_embeddings = BatchProteinEmbeddingOutput(
                embeddings=embeddings,
                sources=["test_encoder"]
            )
            
            result = head(protein_embeddings)
            
            # Verify output structure
            assert isinstance(result, BatchAnnotationOutput)
            assert result.logits.shape == (batch_size, 10)
    
    def test_prediction_head_with_different_embedding_dims(self):
        """Test prediction head with different embedding dimensions."""
        for embedding_dim in [64, 128, 256, 512]:
            head = FunctionPredictionHead(
                input_dim=embedding_dim,
                output_dim=10,
                hidden_dims=[embedding_dim // 2]
            )
            
            embeddings = torch.randn(2, embedding_dim)
            protein_embeddings = BatchProteinEmbeddingOutput(
                embeddings=embeddings,
                sources=["test_encoder"]
            )
            
            result = head(protein_embeddings)
            
            # Verify output structure
            assert isinstance(result, BatchAnnotationOutput)
            assert result.logits.shape == (2, 10)


class TestPredictionHeadErrorHandling:
    """Test prediction head error handling."""
    
    def test_invalid_activation_function(self):
        """Test prediction head with invalid activation function."""
        with pytest.raises(ValueError, match="Unsupported activation"):
            FunctionPredictionHead(
                input_dim=128,
                output_dim=10,
                hidden_dims=[64],
                activation="invalid_activation"
            )
    
    def test_invalid_input_dimension(self):
        """Test prediction head with invalid input dimension."""
        with pytest.raises(ValueError, match="input_dim must be positive, got 0"):
            FunctionPredictionHead(
                input_dim=0,
                output_dim=10,
                hidden_dims=[64]
            )
    
    def test_invalid_output_dimension(self):
        """Test prediction head with invalid output dimension."""
        with pytest.raises(ValueError, match="output_dim must be positive, got 0"):
            FunctionPredictionHead(
                input_dim=128,
                output_dim=0,
                hidden_dims=[64]
            )

    def test_residual_requires_matching_dimensions(self):
        """Residual prediction heads can only add same-shaped logits."""
        with pytest.raises(ValueError, match="residual mode requires input_dim == output_dim"):
            FunctionPredictionHead(
                input_dim=128,
                output_dim=10,
                hidden_dims=[64],
                residual=True,
            )


if __name__ == "__main__":
    pytest.main([__file__]) 
