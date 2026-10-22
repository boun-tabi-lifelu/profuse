"""InterPLM encoder for protein representations using ESM2 and Sparse Autoencoders.

This module provides an InterPLM encoder that combines ESM2 embeddings with
sparse autoencoders for enhanced protein representations.
"""

import warnings
from pathlib import Path
from typing import Dict, List, Optional, Union, Any

import torch
import torch.nn as nn
from transformers import AutoTokenizer, EsmModel
from huggingface_hub import hf_hub_download
from torch import Tensor

from ...architectures.base import BaseArchitecture
from ..base import BaseProteinEncoder, zero_padded_residues
from ...schema.inputs import ProteinInput, BatchProteinInput
from ...schema.outputs import ResidueEmbeddingOutput, BatchResidueEmbeddingOutput

warnings.filterwarnings("ignore", message="TypedStorage is deprecated")

"""
Defines the SAE classes.
(Originally from https://github.com/saprmarks/dictionary_learning/blob/2d586e417cd30473e1c608146df47eb5767e2527/dictionary.py)
"""

from abc import ABC, abstractmethod

import torch as t
import torch.nn.init as init


class Dictionary(ABC):
    """
    A dictionary consists of a collection of vectors, an encoder, and a decoder.
    """

    dict_size: int  # number of features in the dictionary
    activation_dim: int  # dimension of the activation vectors

    @abstractmethod
    def encode(self, x):
        """
        Encode a vector x in the activation space.
        """
        pass

    @abstractmethod
    def decode(self, f):
        """
        Decode a dictionary vector f (i.e. a linear combination of dictionary elements)
        """
        pass


class AutoEncoder(Dictionary, nn.Module):
    """
    A one-layer autoencoder.
    """

    def __init__(self, activation_dim, dict_size):
        super().__init__()
        self.activation_dim = activation_dim
        self.dict_size = dict_size
        self.bias = nn.Parameter(t.zeros(activation_dim))
        self.encoder = nn.Linear(activation_dim, dict_size, bias=True)

        # rows of decoder weight matrix are unit vectors
        self.decoder = nn.Linear(dict_size, activation_dim, bias=False)
        dec_weight = t.randn_like(self.decoder.weight)
        dec_weight = dec_weight / dec_weight.norm(dim=0, keepdim=True)
        self.decoder.weight = nn.Parameter(dec_weight)

    def encode(self, x):
        return nn.ReLU()(self.encoder(x - self.bias))

    def decode(self, f):
        return self.decoder(f) + self.bias

    def forward(self, x, output_features=False, ghost_mask=None, **kwargs):
        """
        Forward pass of an autoencoder.
        x : activations to be autoencoded
        output_features : if True, return the encoded features as well as the decoded x
        ghost_mask : if not None, run this autoencoder in "ghost mode" where features are masked
        """
        if ghost_mask is None:  # normal mode
            f = self.encode(x)
            x_hat = self.decode(f)
            if output_features:
                return x_hat, f
            else:
                return x_hat

        else:  # ghost mode
            f_pre = self.encoder(x - self.bias)
            f_ghost = t.exp(f_pre) * ghost_mask.to(f_pre)
            f = nn.ReLU()(f_pre)

            x_ghost = self.decoder(
                f_ghost
            )  # note that this only applies the decoder weight matrix, no bias
            x_hat = self.decode(f)
            if output_features:
                return x_hat, x_ghost, f
            else:
                return x_hat, x_ghost

    def from_pretrained(path, device=None):
        """
        Load a pretrained autoencoder from a file.
        """
        state_dict = t.load(path)
        dict_size, activation_dim = state_dict["encoder.weight"].shape
        autoencoder = AutoEncoder(activation_dim, dict_size)
        autoencoder.load_state_dict(state_dict)
        if device is not None:
            autoencoder.to(device)
        return autoencoder


def get_device():
    """Get the best available device."""
    if torch.cuda.is_available():
        return "cuda"
    else:
        return "cpu"


def load_sae(model_path: Union[str, Path], device: Optional[str] = None) -> AutoEncoder:
    """
    Load a pretrained AutoEncoder model in inference mode.

    :param model_path: Path to the saved model state dictionary
    :param device: Target device for model computation ('cpu', 'cuda', etc.).
                  If None, automatically determines the best available device
    :return: Loaded AutoEncoder model in eval mode with gradients disabled

    This function:
    1. Loads the model state from disk
    2. Reconstructs the AutoEncoder architecture based on the saved weights
    3. Moves the model to the specified device
    4. Sets the model to evaluation mode
    5. Disables gradient computation for all parameters
    """
    if device is None:
        device = get_device()

    # Load state dict to the target device
    state_dict = torch.load(
        model_path, map_location=torch.device(device), weights_only=True
    )

    # Extract architecture dimensions from the encoder weights
    dict_size, activation_dim = state_dict["encoder.weight"].shape

    # Initialize and configure the model
    autoencoder = AutoEncoder(activation_dim, dict_size)
    autoencoder.load_state_dict(state_dict)
    autoencoder.to(device)
    autoencoder.eval()

    # Disable gradient computation for inference
    for param in autoencoder.parameters():
        param.requires_grad = False

    return autoencoder


def load_sae_from_hf(plm_model: str, plm_layer: str) -> AutoEncoder:
    """
    Load a pretrained PLM SAE from Hugging Face.

    :param plm_model: ESM2 model name [options = "esm2-8m" or "esm2-650m"]
    :param plm_layer: Layer to use for encoding [options = 1-6 if esm_model = "esm2-8m", or 1,9,18,24,30,33 if esm_model = "esm2-650m"]
    :return: Loaded SAE model
    """
    pretrained_models = ["esm2-8m", "esm2-650m"]
    pretrained_layers = {
        "esm2-8m": [1, 2, 3, 4, 5, 6],
        "esm2-650m": [1, 9, 18, 24, 30, 33],
    }

    # Convert to lowercase and replace underscores with hyphens
    plm_model = plm_model.lower().replace("_", "-")
    plm_layer = int(plm_layer)

    if plm_model not in pretrained_models:
        raise ValueError(
            f"Invalid ESM model: {plm_model}, options: {pretrained_models}"
        )
    if plm_layer not in pretrained_layers[plm_model]:
        raise ValueError(
            f"Invalid ESM layer for {plm_model}: {plm_layer}, options: {pretrained_layers[plm_model]}"
        )

    # Download the SAE weights from HuggingFace
    weights_path = hf_hub_download(
        repo_id=f"Elana/InterPLM-{plm_model}",
        filename=f"layer_{plm_layer}/ae_normalized.pt",
    )

    # Load the SAE model
    sae = load_sae(weights_path)

    return sae


class InterPLMArchitecture(BaseArchitecture):
    """InterPLM architecture combining ESM2 with Sparse Autoencoders.
    
    This architecture wraps the ESM2 model and sparse autoencoder to provide
    enhanced protein representations.
    """
    
    # ESM2 model configurations
    ESM_MODEL_CONFIGS = {
        "ESM2-8M": {
            "model_name": "esm2_t6_8M_UR50D",
            "output_dim": 320,
            "num_layers": 6,
        },
        "ESM2-650M": {
            "model_name": "esm2_t33_650M_UR50D", 
            "output_dim": 1280,
            "num_layers": 33,
        },
    }
    
    # Available layers for each model
    AVAILABLE_LAYERS = {
        "ESM2-8M": [1, 2, 3, 4, 5, 6],
        "ESM2-650M": [1, 9, 18, 24, 30, 33],
    }
    
    def __init__(self, 
                 model: str = "ESM2-650M",
                 layer: int = 24,
                 cache_dir: str = "~/.cache/profuse/interplm",
                 finetune: bool = False,
                 **kwargs):
        """Initialize InterPLM architecture.
        
        Args:
            model: Name of the PLM model to use ("esm2-8m" or "esm2-650m")
            layer: ESM2 layer to extract embeddings from (must be available for the model)
            cache_dir: Directory to cache model weights
            finetune: Whether to finetune the models
            **kwargs: Additional arguments passed to BaseArchitecture
        """
        if model not in self.ESM_MODEL_CONFIGS:
            raise ValueError(f"Unknown PLM model: {model}. Available: {list(self.ESM_MODEL_CONFIGS.keys())}")
        
        if layer not in self.AVAILABLE_LAYERS[model]:
            available_layers = self.AVAILABLE_LAYERS[model]
            raise ValueError(
                f"Layer {layer} not available for {model}. Available layers: {available_layers}"
            )
        
        esm_config = self.ESM_MODEL_CONFIGS[model]
        super().__init__(
            input_dim=esm_config["output_dim"],
            output_dim=esm_config["output_dim"],  # SAE output dimension matches input
            **kwargs
        )
        
        self.model = model
        self.layer = layer
        self.cache_dir = cache_dir
        self.finetune = finetune
        self.esm_config = esm_config
        
        # Load ESM2 model
        self.tokenizer = AutoTokenizer.from_pretrained(f"facebook/{esm_config['model_name']}")
        self.esm_model = EsmModel.from_pretrained(f"facebook/{esm_config['model_name']}")
        
        # Load SAE model
        self.sae_model = self._load_sae_model()
        
        # Move models to device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.esm_model.to(self.device)
        self.sae_model.to(self.device)
        
        # Set evaluation mode and freeze if not finetuning
        if not self.finetune:
            self.esm_model.eval()
            self.sae_model.eval()
            for param in self.esm_model.parameters():
                param.requires_grad = False
            for param in self.sae_model.parameters():
                param.requires_grad = False
    
    def _load_sae_model(self) -> AutoEncoder:
        """Load sparse autoencoder model from HuggingFace."""
        return load_sae_from_hf(self.model, str(self.layer))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through InterPLM architecture.
        
        Note: This is a placeholder. The actual processing is done
        in the encoder's forward method.
        
        Args:
            x: Input tensor (not used directly in InterPLM architecture)
            
        Returns:
            Output tensor
        """
        # This method is not used directly in InterPLM architecture
        # The actual processing happens in the encoder
        return x
    
    def get_config(self) -> Dict[str, Any]:
        """Get the configuration of the InterPLM architecture."""
        return {
            "model": self.model,
            "layer": self.layer,
            "cache_dir": self.cache_dir,
            "finetune": self.finetune,
            "esm_config": self.esm_config,
            "available_layers": self.AVAILABLE_LAYERS[self.model],
        }


class InterPLMEncoder(BaseProteinEncoder):
    """InterPLM encoder for protein representations.
    
    This encoder combines ESM2 embeddings with sparse autoencoders to provide
    enhanced protein representations for function prediction.
    """
    
    def __init__(self, 
                 model: str = "esm2-650m",
                 layer: int = 24,
                 cache_dir: str = "~/.cache/profuse/interplm",
                 finetune: bool = False,
                 **kwargs):
        """Initialize InterPLM protein encoder.
        
        Args:
            model: Name of the PLM model to use ("esm2-8m" or "esm2-650m")
            layer: ESM2 layer to extract embeddings from (must be available for the model)
            cache_dir: Directory to cache model weights
            finetune: Whether to finetune the models
            **kwargs: Additional arguments
        """
        super().__init__(**kwargs)
        
        self.architecture = InterPLMArchitecture(
            model=model,
            layer=layer,
            cache_dir=cache_dir,
            finetune=finetune,
        )
        
        # Get models from architecture
        self.tokenizer = self.architecture.tokenizer
        self.esm_model = self.architecture.esm_model
        self.sae_model = self.architecture.sae_model
        self.device = self.architecture.device
        self.layer = self.architecture.layer
        
        # Residue mapping for sequence processing
        self.residue_map = {
            "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
            "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
            "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
            "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
            "UNK": "<unk>"
        }
    
    def _process_sequences(self, sequences: List[str]) -> BatchResidueEmbeddingOutput:
        """Process a list of protein sequences.
        
        Args:
            sequences: List of protein sequences
            
        Returns:
            BatchResidueEmbeddingOutput with sparse autoencoder activations
        """
        # Tokenize sequences
        inputs = self.tokenizer(
            sequences, 
            padding=True, 
            return_tensors="pt"
        ).to(self.device)
        
        # Run ESM2 inference
        with torch.no_grad():
            outputs = self.esm_model(**inputs, output_hidden_states=True)
        
        # Extract embeddings from specified layer, without the CLS/EOS columns
        # esm_layer_acts has shape (batch_size, seq_len, esm_dim)
        esm_layer_acts = outputs.hidden_states[self.layer][:, 1:-1, :]
        lengths = inputs["attention_mask"].sum(dim=1) - 2  # residues, excluding CLS/EOS

        # Run SAE inference to get sparse activations, then zero shorter
        # sequences' EOS/padding positions (the SAE maps them to nonzero codes).
        # sae_acts has shape (batch_size, seq_len, sae_dim)
        sae_acts = zero_padded_residues(self.sae_model.encode(esm_layer_acts), lengths)

        return BatchResidueEmbeddingOutput(
            embeddings=sae_acts,
            residue_indices=[list(range(n)) for n in lengths.tolist()],
            sources=[f"InterPLM-{self.architecture.model}-L{self.layer}"]
        )
    
    def forward(self, protein_input: Union[ProteinInput, BatchProteinInput], **kwargs) -> BatchResidueEmbeddingOutput:
        """Forward pass through InterPLM encoder.
        
        Args:
            protein_input: Protein input data
            **kwargs: Additional arguments
            
        Returns:
            BatchResidueEmbeddingOutput with sparse autoencoder activations
        """
        if isinstance(protein_input, ProteinInput):
            # Convert single input to batch
            if protein_input.sequence is None:
                raise ValueError("ProteinInput must contain sequence data")
            sequences = [protein_input.sequence]
        else:
            # BatchProteinInput
            if protein_input.sequences is None:
                raise ValueError("BatchProteinInput must contain sequences data")
            sequences = protein_input.sequences
        
        return self._process_sequences(sequences)
    
    def get_config(self) -> Dict[str, Any]:
        """Get the configuration of the InterPLM encoder."""
        config = super().get_config()
        config.update(self.architecture.get_config())
        return config


if __name__ == "__main__":
    """Test the InterPLM encoder."""
    from ...schema.inputs import BatchProteinInput
    
    # Create InterPLM encoder
    encoder = InterPLMEncoder(
        model="ESM2-650M",
        layer=24,  # Use layer 24 which is available
        finetune=False
    )
    
    # Test sequences
    test_sequences = [
        "TTCCPSIVARSNFNVCRLPGTPEALCATYTGCIIIPGATCPGDYAN",
        "MALWMRLLPLLALLALWGPDPAAA"
    ]
    
    # Create batch input
    protein_input = BatchProteinInput(sequences=test_sequences)
    
    # Run inference
    print("Running InterPLM encoder...")
    result = encoder(protein_input)
    
    print(f"Input sequences: {test_sequences}")
    print(f"Output shape: {result.embeddings.shape}")
    print(f"Top 10 activations: {result.embeddings.topk(10, dim=-1)}")
    print(f"Sources: {result.sources}")
    print(f"Config: {encoder.get_config()}")
    # run python -m profuse.models.encoders.sequence.interplm
