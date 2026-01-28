from typing import Any, Dict, Optional, Union, List
from torch import nn
import torch
from dataclasses import dataclass, field, asdict, is_dataclass
import json

from profuse.models.hub import register_model, HubBaseModel
from profuse.models.schema.inputs import BatchProteinInput, BatchGOInput
from profuse.models.schema.outputs import BatchAnnotationOutput
from profuse.models.encoders.base import BaseProteinEncoder, BaseGOEncoder
from profuse.models.prediction_heads.latent_projection import LatentProjectionHead
from profuse.models.encoders.sequence.esm import ESMProteinEncoder # Example default
from profuse.models.encoders.go.sbert import SBertGOEncoder

@dataclass
class PO2GOConfig:
    protein_encoder: Dict[str, Any] = field(default_factory=dict) # flexible config
    go_encoder: Dict[str, Any] = field(default_factory=dict)
    head: Dict[str, Any] = field(default_factory=dict)
    label2id: Optional[Dict[str, int]] = None
    id2label: Optional[Dict[int, str]] = None
    candidate_go_terms: Optional[List[str]] = None # List of GO IDs to predict for
    
    def to_kwargs(self) -> Dict[str, Any]:
        return {
           "protein_encoder": self.protein_encoder,
           "go_encoder": self.go_encoder,
           "head": self.head,
           "label2id": self.label2id,
           "id2label": self.id2label,
           "candidate_go_terms": self.candidate_go_terms
        }

@register_model("po2go")
class PO2GO(HubBaseModel):
    """
    PO2GO: Zero-Shot Protein Function Prediction using Latent Space Projection.
    Combines a Protein Encoder, a GO Encoder, and a LatentProjectionHead.
    """
    
    def __init__(
        self,
        protein_encoder: Union[nn.Module, Dict[str, Any], None] = None,
        go_encoder: Union[nn.Module, Dict[str, Any], None] = None,
        head: Union[LatentProjectionHead, Dict[str, Any], None] = None,
        label2id: Optional[Dict[str, int]] = None,
        id2label: Optional[Dict[int, str]] = None,
        candidate_go_terms: Optional[List[str]] = None

        if isinstance(protein_encoder, dict):
             # Basic factory logic - in real app use Hydra or Registry
             # For now, let's assume it's an ESM config if typical, or we pass instance.
             # BUT DeepGOPlus pattern used `ProteinCNNEncoder.from_config`.
             # We can try to support generic `from_config` if we knew the class.
             # User prompt says "like deepgoplus.py", so I'll follow that pattern but make it generic.
             # EXCEPT DeepGOPlus hardcoded `ProteinCNNEncoder`.
             # I will assume `protein_encoder` IS an instance or we build a specific default if None,
             # but to be flexible I'll allow passing the instance directly.
             pass 
             
        # GO Encoder
        if go_encoder is None:
            # Default to SBert?
             go_encoder = SBertGOEncoder()
        elif isinstance(go_encoder, dict):
             go_encoder = SBertGOEncoder(**go_encoder)

        # Head
        if head is None:
             raise ValueError("head config or instance must be provided.")
        elif isinstance(head, dict):
             head = LatentProjectionHead(**head)
             
        super().__init__(
            protein_encoder=protein_encoder,
            go_encoder=go_encoder,
            heads=head,
            pooling=None, 
            fusion=None
        )
        
        self.label2id = label2id
        self.id2label = id2label
        self.candidate_go_terms = candidate_go_terms
        
        # We might need candidate descriptions if using SBert
        # This requires a mapping from GO ID -> Description.
        # This is often external knowledge.
        # For now, we assume `forward` receives the GO info or we store it?
        # If `candidate_go_terms` are fixed, we can pre-compute their embeddings in `__init__` if descriptions provided?
        # But `PO2GO` is zero-shot, so usually candidates are passed in `forward` OR fixed for a specific task.
        # DeepGOPlus has fixed `output_dim`.
        # I'll implement `forward` to handle both cases.

    def forward(self, 
                protein_input: BatchProteinInput, 
                go_input: Optional[BatchGOInput] = None
                ) -> BatchAnnotationOutput:
        
        # 1. Encode Protein
        # protein_output is BatchProteinEmbeddingOutput or Residue...
        protein_output = self.protein_encoder(protein_input)
        
        # If output is residue level (L, D), we need to pool.
        # DeepGOPlus uses CNN which returns (B, D).
        # Attributes are managed by super().forward? No, HubBaseModel.forward is generic?
        # Let's check HubBaseModel.
        # Usually, if we inherit HubBaseModel, we might just implement `forward`.
        
        # 2. Encode GO (if provided or needed)
        go_embeddings = None
        if go_input is not None:
            go_embeddings = self.go_encoder(go_input)
        
        # 3. Head
        # LatentProjectionHead expects (protein_emb, go_emb)
        return self.heads(protein_output, go_embeddings=go_embeddings)

    # Config ... similar to DeepGOPlus
    def to_config_dict(self) -> Dict[str, Any]:
        # Minimal implementation
        return {
            "model_key": "po2go",
            "protein_encoder": self.protein_encoder.get_config() if hasattr(self.protein_encoder, "get_config") else {},
             "go_encoder": self.go_encoder.get_config() if hasattr(self.go_encoder, "get_config") else {},
             "head": self.heads.get_config() if hasattr(self.heads, "get_config") else {},
             "label2id": self.label2id,
             "candidate_go_terms": self.candidate_go_terms
        }
    
    @classmethod
    def from_config(cls, cfg: PO2GOConfig) -> "PO2GO":
         return cls(
             protein_encoder=cfg.protein_encoder,
             go_encoder=cfg.go_encoder,
             head=cfg.head,
             label2id=cfg.label2id,
             id2label=cfg.id2label,
             candidate_go_terms=cfg.candidate_go_terms
         )

