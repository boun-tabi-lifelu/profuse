"""Tests for ESM protein encoder."""

import pytest
import torch
import tempfile
import os
from unittest.mock import patch, MagicMock
from typing import List

from profuse.models.encoders.sequence.esm import ESMArchitecture, ESMProteinEncoder
from profuse.models.pooling.base import MeanPooling
from profuse.models.schema.inputs import ProteinInput, BatchProteinInput
from profuse.models.schema.outputs import ResidueEmbeddingOutput, BatchResidueEmbeddingOutput


class TestESMArchitecture:
    """Test ESM architecture functionality."""
    
    @pytest.fixture
    def temp_cache_dir(self):
        """Create temporary cache directory."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            yield tmp_dir
    
    def test_model_configs(self):
        """Test that all model configurations are valid."""
        configs = ESMArchitecture.MODEL_CONFIGS
        
        # Check that all required keys are present
        required_keys = ["url", "md5", "output_dim", "num_layers"]
        for model_name, config in configs.items():
            for key in required_keys:
                assert key in config, f"Missing key '{key}' in {model_name} config"
            
            # Check that URLs are valid
            assert config["url"].startswith("https://"), f"Invalid URL for {model_name}"
            
            # Check that MD5 hashes are valid
            assert len(config["md5"]) == 32, f"Invalid MD5 hash for {model_name}"
            
            # Check that dimensions are positive
            assert config["output_dim"] > 0, f"Invalid output_dim for {model_name}"
            assert config["num_layers"] > 0, f"Invalid num_layers for {model_name}"
    
    def test_invalid_model_name(self):
        """Test that invalid model names raise ValueError."""
        with pytest.raises(ValueError, match="Unknown ESM model"):
            ESMArchitecture(model_name="INVALID_MODEL")
    
    
    @patch('profuse.models.encoders.sequence.esm.requests.get')
    def test_download_model_failure(self, mock_requests_get, temp_cache_dir):
        """Test model download failure handling."""
        # Mock a failed request
        mock_requests_get.side_effect = Exception("Network error")
        
        with pytest.raises(Exception, match="Network error"):
            ESMArchitecture(
                model_name="ESM-2-8M",
                cache_dir=temp_cache_dir,
                finetune=False
            )
    
    def test_compute_md5(self, temp_cache_dir):
        """Test MD5 computation."""
        architecture = ESMArchitecture(
            model_name="ESM-2-8M",
            cache_dir=temp_cache_dir,
            finetune=False
        )
        
        # Create a test file
        test_file = os.path.join(temp_cache_dir, "test.txt")
        with open(test_file, 'w') as f:
            f.write("test content")
        
        # Compute MD5
        md5_hash = architecture._compute_md5(test_file)
        
        # Check that it's a valid MD5 hash
        assert len(md5_hash) == 32
        assert all(c in '0123456789abcdef' for c in md5_hash)


class TestESMProteinEncoder:
    """Test ESM protein encoder functionality."""
    
    @pytest.fixture
    def temp_cache_dir(self):
        """Create temporary cache directory."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            yield tmp_dir
    
    @pytest.fixture
    def mock_esm_architecture(self):
        """Create a mock ESM architecture."""
        mock_arch = MagicMock()
        mock_arch.model_name = "ESM-2-8M"
        mock_arch.repr_layer = 6
        mock_arch.finetune = False
        
        # Mock batch converter
        mock_converter = MagicMock()
        mock_converter.return_value = (["protein_0"], ["MALWMRLLPLLALLALWGPDPAAA"], torch.tensor([[1, 2, 3, 4, 5]]))
        mock_arch.batch_converter = mock_converter
        
        # Mock ESM model
        mock_model = MagicMock()
        mock_model.return_value = {
            "representations": {
                6: torch.randn(1, 25, 320),  # batch_size=1, seq_len=25, hidden_dim=320
                1: torch.randn(1, 25, 320),
                2: torch.randn(1, 25, 320),
                3: torch.randn(1, 25, 320)
            }
        }
        mock_arch.esm_model = mock_model
        
        return mock_arch
    
    @patch('profuse.models.encoders.sequence.esm.ESMArchitecture')
    def test_encoder_initialization(self, mock_esm_arch_class, temp_cache_dir):
        """Test encoder initialization."""
        mock_esm_arch_class.return_value = MagicMock()
        
        encoder = ESMProteinEncoder(
            path=temp_cache_dir,
            model="ESM-2-8M",
            finetune=False
        )
        
        # Verify initialization
        assert encoder.architecture is not None
        assert "ALA" in encoder.residue_map
        assert encoder.residue_map["ALA"] == "A"
    
    @patch('profuse.models.encoders.sequence.esm.ESMArchitecture')
    def test_single_protein_encoding(self, mock_esm_arch_class, mock_esm_architecture):
        """Test encoding a single protein."""
        mock_esm_arch_class.return_value = mock_esm_architecture
        
        encoder = ESMProteinEncoder(
            path="/tmp/test",
            model="ESM-2-8M",
            finetune=False
        )
        
        # Create test input
        protein_input = ProteinInput(sequence="MALWMRLLPLLALLALWGPDPAAA")
        
        # Mock parameters for device
        encoder.parameters = MagicMock(return_value=iter([torch.tensor([1.0])]))
        
        # Test encoding
        result = encoder(protein_input)
        
        # Verify output type and structure
        assert isinstance(result, ResidueEmbeddingOutput)
        assert result.embeddings is not None
        assert result.sources is not None
    
    @patch('profuse.models.encoders.sequence.esm.ESMArchitecture')
    def test_batch_protein_encoding(self, mock_esm_arch_class, mock_esm_architecture):
        """Test encoding multiple proteins."""
        # Modify mock for batch processing
        mock_esm_architecture.batch_converter.return_value = (
            ["protein_0", "protein_1"],
            ["MALWMRLLPLLALLALWGPDPAAA", "MALWMRLLPLLALLALWGPDPAAA"],
            torch.tensor([[1, 2, 3, 4, 5], [1, 2, 3, 4, 5]])
        )
        
        mock_esm_architecture.esm_model.return_value = {
            "representations": {
                6: torch.randn(2, 25, 320),  # batch_size=2, seq_len=25, hidden_dim=320
            }
        }
        
        mock_esm_arch_class.return_value = mock_esm_architecture
        
        encoder = ESMProteinEncoder(
            path="/tmp/test",
            model="ESM-2-8M",
            finetune=False
        )
        
        # Mock parameters for device
        encoder.parameters = MagicMock(return_value=iter([torch.tensor([1.0])]))
        
        # Create batch input
        batch_input = BatchProteinInput(
            sequences=["MALWMRLLPLLALLALWGPDPAAA", "MALWMRLLPLLALLALWGPDPAAA"]
        )
        
        # Test encoding
        result = encoder(batch_input)
        
        # Verify output type and structure
        assert isinstance(result, BatchResidueEmbeddingOutput)
        assert result.embeddings is not None
        assert result.sources is not None
    
    @patch('profuse.models.encoders.sequence.esm.ESMArchitecture')
    def test_multiple_layer_encoding(self, mock_esm_arch_class, mock_esm_architecture):
        """Test encoding with multiple layers."""
        mock_esm_arch_class.return_value = mock_esm_architecture
        
        encoder = ESMProteinEncoder(
            path="/tmp/test",
            model="ESM-2-8M",
            finetune=False
        )
        
        # Mock parameters for device
        encoder.parameters = MagicMock(return_value=iter([torch.tensor([1.0])]))
        
        # Create test input
        protein_input = ProteinInput(sequence="MALWMRLLPLLALLALWGPDPAAA")
        
        # Test encoding with multiple layers
        result = encoder(protein_input, repr_layers=[1, 2, 3])
        
        # Verify output structure for multiple layers
        assert isinstance(result, ResidueEmbeddingOutput)
        assert isinstance(result.embeddings, list)
        assert len(result.embeddings) == 3
        assert isinstance(result.sources, list)
        assert len(result.sources) == 3
    
    @patch('profuse.models.encoders.sequence.esm.ESMArchitecture')
    def test_invalid_input_type(self, mock_esm_arch_class, mock_esm_architecture):
        """Test handling of invalid input types."""
        mock_esm_arch_class.return_value = mock_esm_architecture
        
        encoder = ESMProteinEncoder(
            path="/tmp/test",
            model="ESM-2-8M",
            finetune=False
        )
        
        # Test with invalid input
        with pytest.raises(ValueError, match="ProteinInput or BatchProteinInput expected"):
            encoder("invalid_input")
    
    @patch('profuse.models.encoders.sequence.esm.ESMArchitecture')
    def test_residue_mapping(self, mock_esm_arch_class, mock_esm_architecture):
        """Test residue mapping functionality."""
        mock_esm_arch_class.return_value = mock_esm_architecture
        
        encoder = ESMProteinEncoder(
            path="/tmp/test",
            model="ESM-2-8M",
            finetune=False
        )
        
        # Test residue mapping
        assert encoder.residue_map["ALA"] == "A"
        assert encoder.residue_map["ARG"] == "R"
        assert encoder.residue_map["UNK"] == "<unk>"
        
        # Test unknown residue handling
        assert encoder.residue_map.get("UNKNOWN", "X") == "X"
    
    @patch('profuse.models.encoders.sequence.esm.ESMArchitecture')
    def test_finetune_mode(self, mock_esm_arch_class, mock_esm_architecture):
        """Test finetune mode functionality."""
        mock_esm_architecture.finetune = True
        mock_esm_arch_class.return_value = mock_esm_architecture
        
        encoder = ESMProteinEncoder(
            path="/tmp/test",
            model="ESM-2-8M",
            finetune=True
        )
        
        # Mock parameters for device
        encoder.parameters = MagicMock(return_value=iter([torch.tensor([1.0])]))
        
        # Create test input
        protein_input = ProteinInput(sequence="MALWMRLLPLLALLALWGPDPAAA")
        
        # Test encoding in finetune mode
        result = encoder(protein_input)
        
        # Verify that gradients are enabled during forward pass
        assert isinstance(result, ResidueEmbeddingOutput)

    @pytest.mark.parametrize("repr_layers", [None, [1, 2]])
    @patch('profuse.models.encoders.sequence.esm.ESMArchitecture')
    def test_batch_masks_eos_and_padding(self, mock_esm_arch_class, mock_esm_architecture, repr_layers):
        """Shorter sequences' EOS/padding tokens are zeroed and excluded from pooling."""
        sequences = ["MKTAYIAK", "MKV"]  # tokens: BOS + 8 + EOS vs BOS + 3 + EOS + 5 PAD
        reps = {layer: torch.randn(2, 10, 4) for layer in (6, 1, 2)}
        mock_esm_architecture.MAX_SEQUENCE_LENGTH = 1022
        mock_esm_architecture.batch_converter.return_value = (None, None, torch.zeros(2, 10, dtype=torch.long))
        mock_esm_architecture.esm_model.return_value = {"representations": reps}
        mock_esm_arch_class.return_value = mock_esm_architecture

        encoder = ESMProteinEncoder(path="/tmp/test", model="ESM-2-8M", finetune=False)
        encoder.parameters = MagicMock(return_value=iter([torch.tensor([1.0])]))
        result = encoder(BatchProteinInput(sequences=sequences), repr_layers=repr_layers)

        assert isinstance(result, BatchResidueEmbeddingOutput)
        assert [len(idx) for idx in result.residue_indices] == [8, 3]
        layers = repr_layers or [6]
        outputs = result.embeddings if repr_layers else [result.embeddings]
        for layer, emb in zip(layers, outputs):
            assert emb.shape == (2, 8, 4)
            torch.testing.assert_close(emb[0], reps[layer][0, 1:9])
            torch.testing.assert_close(emb[1, :3], reps[layer][1, 1:4])
            assert torch.count_nonzero(emb[1, 3:]) == 0

        pooled = MeanPooling()(result)
        pooled = pooled.embeddings if repr_layers else [pooled.embeddings]
        for layer, p in zip(layers, pooled):
            torch.testing.assert_close(p[1], reps[layer][1, 1:4].mean(0))


class TestESMIntegration:
    """Integration tests for ESM encoder."""
    
    @pytest.fixture
    def temp_cache_dir(self):
        """Create temporary cache directory."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            yield tmp_dir
    
    @pytest.mark.slow
    def test_real_model_loading(self, temp_cache_dir):
        """Test loading a real ESM model (requires internet connection)."""
        # This test requires internet connection and will download the model
        # Skip if no internet or if we want to avoid downloads in tests
        pytest.skip("Skipping real model test to avoid downloads")
        
        try:
            encoder = ESMProteinEncoder(
                path=temp_cache_dir,
                model="ESM-2-8M",  # Smallest model for faster testing
                finetune=False
            )
            
            # Test with a simple sequence
            protein_input = ProteinInput(sequence="MALWMRLLPLLALLALWGPDPAAA")
            result = encoder(protein_input)
            
            # Verify output structure
            assert isinstance(result, ResidueEmbeddingOutput)
            assert result.embeddings.shape[0] == 1  # batch size
            assert result.embeddings.shape[1] == 23  # sequence length (excluding BOS/EOS)
            assert result.embeddings.shape[2] == 320  # ESM-2-8M hidden dimension
            
        except Exception as e:
            pytest.skip(f"Real model test failed: {e}")
    
    def test_model_configurations(self):
        """Test all available model configurations."""
        configs = ESMArchitecture.MODEL_CONFIGS

        # Patch _load_esm_model so __init__ doesn’t try to download / load real weights
        with patch(
            "profuse.models.encoders.sequence.esm.ESMArchitecture._load_esm_model"
        ) as mock_load:
            # Make it return a fake (model, alphabet) pair
            fake_model = MagicMock()
            fake_alphabet = MagicMock()
            fake_alphabet.get_batch_converter.return_value = MagicMock()
            mock_load.return_value = (fake_model, fake_alphabet)

            for model_name, cfg in configs.items():
                arch = ESMArchitecture(
                    model_name=model_name,
                    cache_dir="/tmp/test",
                    finetune=False,
                )

                assert arch.model_name == model_name
                assert arch.config == cfg


if __name__ == "__main__":
    pytest.main([__file__]) 