"""InterProt encoder for protein representations using ESM2 and Sparse Autoencoders.

This module provides an InterProt encoder that combines ESM2 embeddings with
sparse autoencoders for enhanced protein representations.
"""

import torch
import torch.nn as nn
from transformers import AutoTokenizer, EsmModel
from safetensors.torch import load_file
from huggingface_hub import hf_hub_download
from typing import Dict, List, Optional, Union, Any

from ...architectures.base import BaseArchitecture
from ..base import BaseProteinEncoder, zero_padded_residues
from ...schema.inputs import ProteinInput, BatchProteinInput
from ...schema.outputs import ResidueEmbeddingOutput, BatchResidueEmbeddingOutput

import math
from typing import Optional

import torch
import torch.nn as nn
from torch.nn import functional as F


class SparseAutoencoder(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_hidden: int,
        k: int = 128,
        auxk: int = 256,
        batch_size: int = 256,
        dead_steps_threshold: int = 2000,
    ):
        """
        Initialize the Sparse Autoencoder.

        Args:
            d_model: Dimension of the pLM model.
            d_hidden: Dimension of the SAE hidden layer.
            k: Number of top-k activations to keep.
            auxk: Number of auxiliary activations.
            dead_steps_threshold: How many examples of inactivation before we consider
                a hidden dim dead.

        Adapted from https://github.com/tylercosgrove/sparse-autoencoder-mistral7b/blob/main/sae.py
        based on 'Scaling and evaluating sparse autoencoders' (Gao et al. 2024) https://arxiv.org/pdf/2406.04093
        """
        super().__init__()

        self.w_enc = nn.Parameter(torch.empty(d_model, d_hidden))
        self.w_dec = nn.Parameter(torch.empty(d_hidden, d_model))

        self.b_enc = nn.Parameter(torch.zeros(d_hidden))
        self.b_pre = nn.Parameter(torch.zeros(d_model))

        self.d_model = d_model
        self.d_hidden = d_hidden
        self.k = k
        self.auxk = auxk
        self.batch_size = batch_size

        self.dead_steps_threshold = dead_steps_threshold / batch_size

        # TODO: Revisit to see if this is the best way to initialize
        nn.init.kaiming_uniform_(self.w_enc, a=math.sqrt(5))
        self.w_dec.data = self.w_enc.data.T.clone()
        self.w_dec.data /= self.w_dec.data.norm(dim=0)

        # Initialize dead neuron tracking. For each hidden dimension, save the
        # index of the example at which it was last activated.
        self.register_buffer("stats_last_nonzero", torch.zeros(d_hidden, dtype=torch.long))

    def topK_activation(self, x: torch.Tensor, k: int) -> torch.Tensor:
        """
        Apply top-k activation to the input tensor.

        Args:
            x: (BATCH_SIZE, D_EMBED, D_MODEL) input tensor to apply top-k activation on.
            k: Number of top activations to keep.

        Returns:
            torch.Tensor: Tensor with only the top k activations preserved,and others
            set to zero.

        This function performs the following steps:
        1. Find the top k values and their indices in the input tensor.
        2. Apply ReLU activation to these top k values.
        3. Create a new tensor of zeros with the same shape as the input.
        4. Scatter the activated top k values back into their original positions.
        """
        topk = torch.topk(x, k=k, dim=-1, sorted=False)
        values = F.relu(topk.values)
        result = torch.zeros_like(x)
        result.scatter_(-1, topk.indices, values)
        return result

    def LN(
        self, x: torch.Tensor, eps: float = 1e-5
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Apply Layer Normalization to the input tensor.

        Args:
            x: Input tensor to be normalized.
            eps: A small value added to the denominator for numerical stability.

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]: A tuple containing:
                - The normalized tensor.
                - The mean of the input tensor.
                - The standard deviation of the input tensor.

        TODO: Is eps = 1e-5 the best value?
        """
        mu = x.mean(dim=-1, keepdim=True)
        x = x - mu
        std = x.std(dim=-1, keepdim=True)
        x = x / (std + eps)
        return x, mu, std

    def auxk_mask_fn(self) -> torch.Tensor:
        """
        Create a mask for dead neurons.

        Returns:
            torch.Tensor: A boolean tensor of shape (D_HIDDEN,) where True indicates
                a dead neuron.
        """
        dead_mask = self.stats_last_nonzero > self.dead_steps_threshold
        return dead_mask

    def forward(self, x: torch.Tensor, **kwargs) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass of the Sparse Autoencoder. If there are dead neurons, compute the
        reconstruction using the AUXK auxiliary hidden dims as well.

        Args:
            x: (BATCH_SIZE, D_EMBED, D_MODEL) input tensor to the SAE.

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]: A tuple containing:
                - The reconstructed activations via top K hidden dims.
                - If there are dead neurons, the auxiliary activations via top AUXK
                    hidden dims; otherwise, None.
                - The number of dead neurons.
        """
        x, mu, std = self.LN(x)
        x = x - self.b_pre

        pre_acts = x @ self.w_enc + self.b_enc

        # latents: (BATCH_SIZE, D_EMBED, D_HIDDEN)
        latents = self.topK_activation(pre_acts, k=self.k)

        # `(latents == 0)` creates a boolean tensor element-wise from `latents`.
        # `.all(dim=(0, 1))` preserves D_HIDDEN and does the boolean `all`
        # operation across BATCH_SIZE and D_EMBED. Finally, `.long()` turns
        # it into a vector of 0s and 1s of length D_HIDDEN.
        #
        # self.stats_last_nonzero is a vector of length D_HIDDEN. Doing
        # `*=` with `M = (latents == 0).all(dim=(0, 1)).long()` has the effect
        # of: if M[i] = 0, self.stats_last_nonzero[i] is cleared to 0, and then
        # immediately incremented; if M[i] = 1, self.stats_last_nonzero[i] is
        # unchanged. self.stats_last_nonzero[i] means "for how many consecutive
        # iterations has hidden dim i been zero".
        self.stats_last_nonzero *= (latents == 0).all(dim=(0, 1)).long()
        self.stats_last_nonzero += 1

        dead_mask = self.auxk_mask_fn()
        num_dead = dead_mask.sum().item()

        recons = latents @ self.w_dec + self.b_pre
        recons = recons * std + mu

        if num_dead > 0:
            k_aux = min(x.shape[-1] // 2, num_dead)

            auxk_latents = torch.where(dead_mask[None], pre_acts, -torch.inf)
            auxk_acts = self.topK_activation(auxk_latents, k=k_aux)

            auxk = auxk_acts @ self.w_dec + self.b_pre
            auxk = auxk * std + mu
        else:
            auxk = None

        return recons, auxk, num_dead

    @torch.no_grad()
    def forward_val(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the Sparse Autoencoder for validation.

        Args:
            x: (BATCH_SIZE, D_EMBED, D_MODEL) input tensor to the SAE.

        Returns:
            torch.Tensor: The reconstructed activations via top K hidden dims.
        """
        x, mu, std = self.LN(x)
        x = x - self.b_pre
        pre_acts = x @ self.w_enc + self.b_enc
        latents = self.topK_activation(pre_acts, self.k)

        recons = latents @ self.w_dec + self.b_pre
        recons = recons * std + mu
        return recons

    @torch.no_grad()
    def norm_weights(self) -> None:
        """
        Normalize the weights of the Sparse Autoencoder.
        """
        self.w_dec.data /= self.w_dec.data.norm(dim=0)

    @torch.no_grad()
    def norm_grad(self) -> None:
        """
        Normalize the gradient of the weights of the Sparse Autoencoder.
        """
        dot_products = torch.sum(self.w_dec.data * self.w_dec.grad, dim=0)
        self.w_dec.grad.sub_(self.w_dec.data * dot_products.unsqueeze(0))

    @torch.no_grad()
    def get_acts(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get the activations of the Sparse Autoencoder.

        Args:
            x: (BATCH_SIZE, D_EMBED, D_MODEL) input tensor to the SAE.

        Returns:
            torch.Tensor: The activations of the Sparse Autoencoder.
        """
        x, _, _ = self.LN(x)
        x = x - self.b_pre
        pre_acts = x @ self.w_enc + self.b_enc
        latents = self.topK_activation(pre_acts, self.k)
        return latents

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x, mu, std = self.LN(x)
        x = x - self.b_pre
        acts = x @ self.w_enc + self.b_enc
        return acts, mu, std

    @torch.no_grad()
    def decode(self, acts: torch.Tensor, mu: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        latents = self.topK_activation(acts, self.k)

        recons = latents @ self.w_dec + self.b_pre
        recons = recons * std + mu
        return recons


def loss_fn(
    x: torch.Tensor, recons: torch.Tensor, auxk: Optional[torch.Tensor] = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute the loss function for the Sparse Autoencoder.

    Args:
        x: (BATCH_SIZE, D_EMBED, D_MODEL) input tensor to the SAE.
        recons: (BATCH_SIZE, D_EMBED, D_MODEL) reconstructed activations via top K
            hidden dims.
        auxk: (BATCH_SIZE, D_EMBED, D_MODEL) auxiliary activations via top AUXK
            hidden dims. See A.2. in https://arxiv.org/pdf/2406.04093.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: A tuple containing:
            - The MSE loss.
            - The auxiliary loss.
    """
    mse_scale = 1
    auxk_coeff = 1.0 / 32.0  # TODO: Is this the best coefficient?

    mse_loss = mse_scale * F.mse_loss(recons, x)
    if auxk is not None:
        auxk_loss = auxk_coeff * F.mse_loss(auxk, x - recons).nan_to_num(0)
    else:
        auxk_loss = torch.tensor(0.0)
    return mse_loss, auxk_loss


class InterProtArchitecture(BaseArchitecture):
    """InterProt architecture combining ESM2 with Sparse Autoencoders.
    
    This architecture wraps the ESM2 model and sparse autoencoder to provide
    enhanced protein representations.
    """
    
    # Single ESM2 model configuration (all weights use esm2_t33_650M_UR50D)
    ESM_MODEL_NAME = "esm2_t33_650M_UR50D"
    ESM_OUTPUT_DIM = 1280
    ESM_NUM_LAYERS = 33
    
    # Available SAE layers and their corresponding weights
    AVAILABLE_LAYERS = [4,8,12,16,20,24,28,32,33]
    
    def __init__(self, 
                 sae_dim: int = 4096,
                 layer: int = 24,
                 cache_dir: str = "~/.cache/profuse/interprot",
                 finetune: bool = False,
                 **kwargs):
        """Initialize InterProt architecture.
        
        Args:
            sae_dim: Dimension of sparse autoencoder
            layer: ESM2 layer to extract embeddings from (must be one of available layers)
            cache_dir: Directory to cache model weights
            finetune: Whether to finetune the models
            **kwargs: Additional arguments passed to BaseArchitecture
        """
        if layer not in self.AVAILABLE_LAYERS:
            available_layers = list(self.AVAILABLE_LAYERS.keys())
            raise ValueError(
                f"Layer {layer} not available. Available layers: {available_layers}. "
                f"Please choose one of the available layers."
            )
        
        super().__init__(
            input_dim=self.ESM_OUTPUT_DIM,
            output_dim=sae_dim,  # SAE dimension is the output
            **kwargs
        )
        
        self.sae_dim = sae_dim
        self.layer = layer
        self.cache_dir = cache_dir
        self.finetune = finetune
        
        # Load ESM2 model (single model for all layers)
        self.tokenizer = AutoTokenizer.from_pretrained(f"facebook/{self.ESM_MODEL_NAME}")
        self.esm_model = EsmModel.from_pretrained(f"facebook/{self.ESM_MODEL_NAME}")
        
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
    
    def _load_sae_model(self) -> SparseAutoencoder:
        """Load sparse autoencoder model."""
        filename = f"esm2_plm{self.ESM_OUTPUT_DIM}_l{self.layer}_sae{self.sae_dim}.safetensors"
        
        # Download checkpoint
        checkpoint_path = hf_hub_download(
            repo_id="liambai/InterProt-ESM2-SAEs",
            filename=filename
        )
        
        # Create and load model
        sae_model = SparseAutoencoder(self.ESM_OUTPUT_DIM, self.sae_dim)
        sae_model.load_state_dict(load_file(checkpoint_path))
        
        return sae_model
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through InterProt architecture.
        
        Note: This is a placeholder. The actual processing is done
        in the encoder's forward method.
        
        Args:
            x: Input tensor (not used directly in InterProt architecture)
            
        Returns:
            Output tensor
        """
        # This method is not used directly in InterProt architecture
        # The actual processing happens in the encoder
        return x
    
    def get_config(self) -> Dict[str, Any]:
        """Get the configuration of the InterProt architecture."""
        return {
            "esm_model_name": self.ESM_MODEL_NAME,
            "sae_dim": self.sae_dim,
            "layer": self.layer,
            "cache_dir": self.cache_dir,
            "finetune": self.finetune,
            "available_layers": self.AVAILABLE_LAYERS,
        }


class InterProtProteinEncoder(BaseProteinEncoder):
    """InterProt encoder for protein representations.
    
    This encoder combines ESM2 embeddings with sparse autoencoders to provide
    enhanced protein representations for function prediction.
    """
    
    def __init__(self, 
                 sae_dim: int = 4096,
                 layer: int = 24,
                 cache_dir: str = "~/.cache/profuse/interprot",
                 finetune: bool = False,
                 **kwargs):
        """Initialize InterProt protein encoder.
        
        Args:
            sae_dim: Dimension of sparse autoencoder
            layer: ESM2 layer to extract embeddings from (must be one of available layers)
            cache_dir: Directory to cache model weights
            finetune: Whether to finetune the models
            **kwargs: Additional arguments
        """
        super().__init__(**kwargs)
        
        self.architecture = InterProtArchitecture(
            sae_dim=sae_dim,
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
        # sequences' EOS/padding positions (top-k keeps k codes for every token).
        # sae_acts has shape (batch_size, seq_len, sae_dim)
        sae_acts = zero_padded_residues(self.sae_model.get_acts(esm_layer_acts), lengths)

        return BatchResidueEmbeddingOutput(
            embeddings=sae_acts,
            residue_indices=[list(range(n)) for n in lengths.tolist()],
            sources=[f"InterProt-{self.architecture.ESM_MODEL_NAME}-L{self.layer}-SAE{self.architecture.sae_dim}"]
        )
    
    def forward(self, protein_input: Union[ProteinInput, BatchProteinInput], **kwargs) -> BatchResidueEmbeddingOutput:
        """Forward pass through InterProt encoder.
        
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
        """Get the configuration of the InterProt encoder."""
        config = super().get_config()
        config.update(self.architecture.get_config())
        return config


if __name__ == "__main__":
    """Test the InterProt encoder."""
    from ...schema.inputs import BatchProteinInput
    
    # Create InterProt encoder
    encoder = InterProtProteinEncoder(
        sae_dim=4096,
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
    print("Running InterProt encoder...")
    result = encoder(protein_input)
    
    print(f"Input sequences: {test_sequences}")
    print(f"Output shape: {result.embeddings.shape}")
    # indices of top 10 activations
    print(f"Top 10 activations: {result.embeddings.topk(10, dim=-1)}")
    print(f"Sources: {result.sources}")
    print(f"Config: {encoder.get_config()}")
    # run python -m profuse.models.encoders.sequence.interprot