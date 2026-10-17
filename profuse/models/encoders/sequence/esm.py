"""ESM (Evolutionary Scale Modeling) encoder for protein representations.

This module provides a generic ESM encoder that can work with both sequence
and structure data, separating data processing from the neural architecture.
"""

import os
import hashlib
from typing import Dict, List, Optional, Union, Any, Tuple
from dataclasses import dataclass, asdict, field

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

# Setup logging first
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)

# Add new imports for faster downloading
import requests
from tqdm import tqdm

from ...architectures.base import BaseArchitecture
from ..base import BaseProteinEncoder
from ...schema.inputs import ProteinInput, BatchProteinInput
from ...schema.outputs import ResidueEmbeddingOutput, BatchResidueEmbeddingOutput


import re

AA_ALLOWED = set("ACDEFGHIKLMNPQRSTVWYUXBOZJUO")  # X ok; B/Z/J ambiguous; U/O rare
def clean_longest_fragment(seq: str) -> str:
    seq = re.sub(r"\s+", "", seq)  # remove whitespace/newlines
    frags = [f for f in seq.split("*")]
    if not frags:
        return ""  # drop it
    # optionally strip weird chars
    frags = ["".join([aa if aa in AA_ALLOWED else "X" for aa in f]) for f in frags]
    return max(frags, key=len)

class ESMArchitecture(BaseArchitecture):
    """ESM architecture for protein language modeling.
    
    This architecture wraps the ESM model and provides a unified interface
    for both sequence and structure-based protein encoding.
    """
    
    # ESM model configurations
    MODEL_CONFIGS = {
        "ESM-1b": {
            "url": "https://dl.fbaipublicfiles.com/fair-esm/models/esm1b_t33_650M_UR50S.pt",
            "md5": "ba8914bc3358cae2254ebc8874ee67f6",
            "output_dim": 1280,
            "num_layers": 33,
        },
        "ESM-1v": {
            "url": "https://dl.fbaipublicfiles.com/fair-esm/models/esm1v_t33_650M_UR90S_1.pt",
            "md5": "1f04c2d2636b02b544ecb5fbbef8fefd",
            "output_dim": 1280,
            "num_layers": 33,
        },
        "ESM-2-8M": {
            "url": "https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t6_8M_UR50D.pt",
            "md5": "8039fc9cee7f71cd2633b13b5a38ff50",
            "output_dim": 320,
            "num_layers": 6,
        },
        "ESM-2-35M": {
            "url": "https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t12_35M_UR50D.pt",
            "md5": "a894ddb31522e511e1273abb23b5f974",
            "output_dim": 480,
            "num_layers": 12,
        },
        "ESM-2-150M": {
            "url": "https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t30_150M_UR50D.pt",
            "md5": "229fcf8f9f3d4d442215662ca001b906",
            "output_dim": 640,
            "num_layers": 30,
        },
        "ESM-2-650M": {
            "url": "https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t33_650M_UR50D.pt",
            "md5": "ba6d997e29db07a2ad9dca20e024b102",
            "output_dim": 1280,
            "num_layers": 33,
        },
        "ESM-2-3B": {
            "url": "https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t36_3B_UR50D.pt",
            "md5": "d37a0d0dbe7431e48a72072b9180b16b",
            "output_dim": 2560,
            "num_layers": 36,
        },
        "ESM-2-15B": {
            "url": "https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t48_15B_UR50D.pt",
            "md5": "af61a9c0b792ae50e244cde443b7f4ac",
            "output_dim": 5120,
            "num_layers": 48,
        },
    }
    
    MAX_SEQUENCE_LENGTH = 1024 - 2  # Account for BOS/EOS tokens
    
    def __init__(self, 
                 model_name: str = "ESM-2-650M",
                 cache_dir: str = "~/.cache/profuse/esm",
                 finetune: bool = False,
                 **kwargs):
        """Initialize ESM architecture.
        
        Args:
            model_name: Name of the ESM model to use
            cache_dir: Directory to cache model weights
            finetune: Whether to finetune the ESM model
            **kwargs: Additional arguments passed to BaseArchitecture
        """
        if model_name not in self.MODEL_CONFIGS:
            raise ValueError(f"Unknown ESM model: {model_name} . Available models: {list(self.MODEL_CONFIGS.keys())}")
        
        config = self.MODEL_CONFIGS[model_name]
        super().__init__(
            input_dim=config["output_dim"],  # ESM output dimension
            output_dim=config["output_dim"],
            **kwargs
        )
        
        self.model_name = model_name
        self.cache_dir = os.path.expanduser(cache_dir)
        self.finetune = finetune
        self.config = config
        
        # Load ESM model
        self.esm_model, self.alphabet = self._load_esm_model()
        self.batch_converter = self.alphabet.get_batch_converter()
        self.repr_layer = config["num_layers"]
        
        # Freeze model if not finetuning
        if not self.finetune:
            for param in self.esm_model.parameters():
                param.requires_grad = False
            self.esm_model.eval()
    
    def _compute_md5(self, file_path: str, chunk_size: int = 65536) -> str:
        """Compute MD5 hash of a file."""
        md5 = hashlib.md5()
        with open(file_path, "rb") as f:
            chunk = f.read(chunk_size)
            while chunk:
                md5.update(chunk)
                chunk = f.read(chunk_size)
        return md5.hexdigest()
    
    def _download_model(self, url: str, md5: str) -> str:
        """Download ESM model weights with progress bar."""
        os.makedirs(self.cache_dir, exist_ok=True)
        filename = os.path.basename(url.split("?")[0])
        filepath = os.path.join(self.cache_dir, filename)
        
        # Check if file exists and MD5 matches
        if os.path.exists(filepath) and self._compute_md5(filepath) == md5:
            logger.info(f"Model {self.model_name} already exists and MD5 matches")
            return filepath
        
        # Download file with progress bar
        logger.info(f"Downloading {self.model_name} model to {filepath}")
        
        try:
            # Use larger timeout and chunk size for faster downloads
            response = requests.get(url, stream=True, timeout=30)
            response.raise_for_status()
            
            # Get total file size for progress bar
            total_size = int(response.headers.get('content-length', 0))
            
         
            with open(filepath, 'wb') as f, tqdm(
                desc=f"Downloading {self.model_name}",
                total=total_size,
                unit='B',
                unit_scale=True,
                unit_divisor=1024,
                ncols=80,
            ) as pbar:
                for chunk in response.iter_content(chunk_size=32768):  # Larger chunk size
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))
            
            logger.info(f"Downloaded {self.model_name} model to {filepath}")
            
            # Verify MD5
            logger.info("Verifying MD5 checksum...")
            if self._compute_md5(filepath) != md5:
                # Clean up corrupted file
                os.remove(filepath)
                raise ValueError(f"MD5 mismatch for {filepath}")
            
            logger.info("MD5 verification successful")
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Download failed: {e}")
            if os.path.exists(filepath):
                os.remove(filepath)
            raise
        
        return filepath
    
    def _load_esm_model(self) -> Tuple[nn.Module, Any]:
        """Load ESM model and alphabet."""
        try:
            import esm
        except ImportError:
            raise ImportError(
                "ESM package not found. Install with: pip install fair-esm"
            )
        
        model_file = self._download_model(
            self.config["url"], 
            self.config["md5"]
        )
        
        model_data = torch.load(model_file, map_location="cpu", weights_only=False)
        
        # Load regression model for older ESM versions
        if not self.model_name.startswith("ESM-2") and self.model_name != "ESM-1v":
            regression_name = f"{self.model_name}-regression"
            if regression_name in self.MODEL_CONFIGS:
                reg_config = self.MODEL_CONFIGS[regression_name]
                regression_file = self._download_model(
                    reg_config["url"], 
                    reg_config["md5"]
                )
                regression_data = torch.load(regression_file, map_location="cpu")
            else:
                regression_data = None
        else:
            regression_data = None
        
        model_name = os.path.basename(self.config["url"])
        return esm.pretrained.load_model_and_alphabet_core(
            model_name, model_data, regression_data
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through ESM architecture.
        
        Note: This is a placeholder. The actual ESM processing is done
        in the encoder's encode method.
        
        Args:
            x: Input tensor (not used in ESM architecture)
            
        Returns:
            Output tensor
        """
        # This method is not used directly in ESM architecture
        # The actual processing happens in the encoder
        return x
    
    def get_config(self) -> Dict[str, Any]:
        """Get ESM architecture configuration."""
        config = super().get_config()
        config.update({
            "model_name": self.model_name,
            "finetune": self.finetune,
            "repr_layer": self.repr_layer,
        })
        return config

@dataclass
class ESMEncoderConfig:
    path: str = "~/.cache/profuse/esm"
    model: str = "ESM-2-8M"
    finetune: bool = False
    layers: Optional[List[int]] = None
    save_backbone: Optional[bool] = None  # None -> follow finetune

    def to_kwargs(self) -> Dict[str, Any]:
        return asdict(self)

class ESMProteinEncoder(BaseProteinEncoder):
    """ESM encoder for protein representations.
    
    This encoder can work with both sequence and structure data,
    providing a unified interface for protein encoding.
    """
    
    def __init__(self, 
                 model: str,
                 path: str = "~/.cache/profuse/esm",
                 finetune: bool = False,
                 layers: Optional[List[int]] = None,
                 save_backbone: Optional[bool] = None,
                 **kwargs):
        """Initialize ESM protein encoder.
        
        Args:
            path: path to store ESM model weights
            model: model name. Available model names are ``ESM-1b``, ``ESM-1v`` and ``ESM-1b-regression``.
            **kwargs: Additional arguments
        """
        super().__init__(**kwargs)
        
        self.architecture = ESMArchitecture(
            model_name=model,
            cache_dir=path,
            finetune=finetune,
        )
        self.layers = layers
        self._save_backbone = finetune if save_backbone is None else save_backbone

        # Residue mapping for sequence processing
        self.residue_map = {
            "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
            "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
            "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
            "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
            "UNK": "<unk>"
        }

    @property
    def output_dim(self) -> int:
        """Get output dimension of the encoder."""
        return self.architecture.output_dim

    def _process_sequences(self, sequences: List[str], repr_layers: Optional[List[int]] = None) -> Union[ResidueEmbeddingOutput, BatchResidueEmbeddingOutput]:
        """Process protein sequences for ESM encoding.
        Args:
            sequences: List of protein sequences.
            repr_layers: List of ESM layers to extract representations from.
        Returns:
            Residue embeddings of shape (batch_size, sequence_length, embedding_dim).
        """
        if repr_layers is None:
            if self.layers is not None:
                repr_layers = self.layers
            else:
                repr_layers = [self.architecture.repr_layer]
            source = f"{self.architecture.model_name}-L{self.architecture.repr_layer}"
        else:
            source = [f"{self.architecture.model_name}-L{layer}" for layer in repr_layers]
        
        max_length = self.architecture.MAX_SEQUENCE_LENGTH
        
        # Convert sequences to ESM format
        data = [(f"protein_{i}", clean_longest_fragment(seq)[:max_length]) for i, seq in enumerate(sequences)]
        
        # Convert to batch format
        _, _, batch_tokens = self.architecture.batch_converter(data)
        batch_tokens = batch_tokens.to(next(self.parameters()).device)
        
        # Get ESM embeddings
        with torch.set_grad_enabled(self.architecture.finetune):
            output = self.architecture.esm_model(
                batch_tokens, 
                repr_layers=repr_layers
            )
        
        # Extract representations (remove BOS/EOS tokens)
        representations = output["representations"]
        lengths = torch.tensor([len(seq) for _, seq in data], device=batch_tokens.device)

        def strip_special_tokens(layer_embeddings: torch.Tensor) -> torch.Tensor:
            # Dropping the first/last column removes BOS and the longest sequence's
            # EOS; shorter sequences still hold their EOS and padding tokens, so
            # zero those positions to match the zero-padded precomputed stores.
            residues = layer_embeddings[:, 1:-1, :]
            positions = torch.arange(residues.shape[1], device=residues.device)
            is_residue = positions.unsqueeze(0) < lengths.to(residues.device).unsqueeze(1)
            return residues.masked_fill(~is_residue.unsqueeze(-1), 0.0)

        # Handle single layer vs multiple layers
        if len(repr_layers) == 1:
            # Single layer: extract the tensor directly
            embeddings = strip_special_tokens(representations[repr_layers[0]])
            source = f"{self.architecture.model_name}-L{repr_layers[0]}"
        else:
            # Multiple layers:
            embeddings = [strip_special_tokens(representations[layer]) for layer in repr_layers]
            source = [f"{self.architecture.model_name}-L{layer}" for layer in repr_layers]

        # Return single or batch embeddings
        if len(sequences) == 1:
            return ResidueEmbeddingOutput(
                embeddings=embeddings,
                sources=source,
            )
        else:
            # residue_indices carries per-protein lengths so pooling and fusion
            # modules can mask the zero padding.
            return BatchResidueEmbeddingOutput(
                embeddings=embeddings,
                residue_indices=[list(range(len(seq))) for _, seq in data],
                sources=source,
            )
    

    # TODO: eliminate this function, use _process_sequences instead.
    def _process_structure_data(self, structure_data: Dict[str, Any], repr_layers: Optional[List[int]] = None) -> torch.Tensor:
        """Process protein structure data for ESM encoding."""
        # Extract sequences from structure data
        sequences = []
        for protein_data in structure_data.get("proteins", []):
            residues = protein_data.get("residues", [])
            seq = "".join([self.residue_map.get(res, "X") for res in residues])
            sequences.append(seq)
        
        return self._process_sequences(sequences, repr_layers=repr_layers)
    
    def forward(self, protein_input: Union[ProteinInput, BatchProteinInput], repr_layers: Optional[List[int]] = None) -> ResidueEmbeddingOutput:
        """Encode protein inputs using ESM.
        
        Args:
            protein_input: Protein data containing sequence or structure information
            
        Returns:
            Residue embeddings of shape (batch_size, sequence_length, embedding_dim).
        """
        # Handle different input types
        if isinstance(protein_input, ProteinInput):
            # Sequence data
            sequences = [protein_input.sequence]
            embeddings = self._process_sequences(sequences, repr_layers=repr_layers)
        elif isinstance(protein_input, BatchProteinInput):
            # Batch data
            embeddings = self._process_sequences(protein_input.sequences, repr_layers=repr_layers)
        else:
            raise ValueError("ProteinInput or BatchProteinInput expected")
        
        return embeddings
    
    # TODO: fix this function or remove it.
    def _extract_batch_info(self, structure_data: Dict[str, Any]) -> Optional[torch.Tensor]:
        """Extract batch information from structure data."""
        batch_info = []
        for i, protein_data in enumerate(structure_data.get("proteins", [])):
            num_residues = len(protein_data.get("residues", []))
            batch_info.extend([i] * num_residues)
        
        if batch_info:
            return torch.tensor(batch_info, device=next(self.parameters()).device)
        return None
    
    def state_dict(self, *args, **kwargs):
        """
        When not finetuning, drop raw ESM backbone weights so checkpoints stay small
        and avoid tied-weight issues. Keep any extra params you added on top.
        """
        sd = super().state_dict(*args, **kwargs)
        if not self._save_backbone:
            for k in [k for k in sd.keys() if k.startswith("architecture.esm_model.")]:
                sd.pop(k)
        return sd

    def load_state_dict(self, state_dict: dict, strict: bool = False):
        """
        Accept checkpoints that don’t include ESM backbone weights (common when finetune=False).
        """
        # Nothing special required: missing ESM keys are fine when not finetuning.
        return super().load_state_dict(state_dict, strict=strict)
    
if __name__ == "__main__":
    encoder = ESMProteinEncoder(
        path="~/.cache/profuse/esm",
        model="ESM-2-8M",
        finetune=False,
    )
    protein_input = ProteinInput(
        sequence="MALWMRLLPLLALLALWGPDPAAA"
    )
    embeddings = encoder(protein_input)
    print('single protein')
    print(embeddings.embeddings.shape)
    embeddings = encoder(protein_input, repr_layers=[1, 2, 3])
    print('multiple layers')
    print(embeddings.embeddings[0].shape)
    print(embeddings.embeddings[1].shape)
    protein_input = BatchProteinInput(
        sequences=["MALWMRLLPLLALLALWGPDPAAA", "MALWMRLLPLLALLALWGPDPAAA"]
    )
    embeddings = encoder(protein_input)
    print('batch')
    print(embeddings.embeddings.shape)
    print(embeddings.embeddings[0].shape)
    print(embeddings.embeddings[1].shape)
    # run python -m profuse.models.encoders.sequence.esm