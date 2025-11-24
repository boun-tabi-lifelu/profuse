from profuse.models.base_model import BaseModel
from profuse.models.hub import register_model, ProfuseHubMixin
from profuse.models.prediction_heads.classifier import FunctionHeadConfig
from profuse.models.architectures.cnn import MultiKernelCNN
from profuse.models.encoders.base import BaseProteinEncoder
from profuse.models.schema.inputs import BatchProteinInput
from profuse.models.schema.outputs import BatchProteinEmbeddingOutput
from typing import Any, Dict, List, Optional, Sequence, Union
from dataclasses import dataclass, field, asdict, is_dataclass

@dataclass
class ProteinCNNEncoderConfig:
    """
    Configuration for ProteinCNNEncoder (DeepGOPlus-style multi-kernel Conv1d).
    You can pass this dataclass to ProteinCNNEncoder.from_config().
    """
    in_channels: int = 23
    nb_filters: int = 512

    # Either pass explicit kernel_sizes or use the inclusive range (min..max step)
    kernel_sizes: Optional[Sequence[int]] = None  # e.g., [8, 16, ..., 128]
    min_kernel: int = 8
    max_kernel: int = 128
    step: int = 8

    padding: str = "same"          # {"valid","same"}
    use_batch_norm: bool = True
    activation: str = "relu"        # via profuse.models.utils.get_activation inside MultiKernelCNN
    dropout: float = 0.0
    initializer: Optional[str] = "glorot_normal"
    default_feature_key: str = "seq"

    def to_kwargs(self) -> Dict[str, Any]:
        # Safe conversion to a plain kwargs dict that matches ProteinCNNEncoder.__init__
        return {
            "in_channels": int(self.in_channels),
            "nb_filters": int(self.nb_filters),
            "kernel_sizes": list(self.kernel_sizes) if self.kernel_sizes is not None else None,
            "min_kernel": int(self.min_kernel),
            "max_kernel": int(self.max_kernel),
            "step": int(self.step),
            "padding": str(self.padding),
            "use_batch_norm": bool(self.use_batch_norm),
            "activation": str(self.activation),
            "dropout": float(self.dropout),
            "initializer": self.initializer,
            "default_feature_key": self.default_feature_key
        }


class ProteinCNNEncoder(BaseProteinEncoder):
    """
    Wraps MultiKernelCNN; exposes .output_dim for downstream heads.
    """
    def __init__(
        self,
        in_channels: int = 23,
        nb_filters: int = 512,
        kernel_sizes: Optional[Sequence[int]] = None,
        min_kernel: int = 8,
        max_kernel: int = 128,
        step: int = 8,
        padding: str = "same",
        activation: str = "relu",
        use_batch_norm: bool = True,
        dropout: float = 0.0,
        initializer: Optional[str] = "glorot_normal",
        default_feature_key: str = "seq"
    ):
        super().__init__()
        self.cnn = MultiKernelCNN(
            in_channels=in_channels,
            nb_filters=nb_filters,
            kernel_sizes=kernel_sizes,
            min_kernel=min_kernel,
            max_kernel=max_kernel,
            step=step,
            padding=padding,
            activation=activation,
            use_batch_norm=use_batch_norm,
            dropout=dropout,
            initializer=initializer,
        )
        self.output_dim = self.cnn.output_dim
        self.default_feature_key = default_feature_key
    @classmethod
    def from_config(cls, cfg: Union[Dict, object]) -> "ProteinCNNEncoder":
        if is_dataclass(cfg):
            cfg = asdict(cfg)
        if not isinstance(cfg, dict):
            raise TypeError("cfg must be a dict or dataclass with encoder params")
        return cls(**cfg)

    def forward(self, protein_input: BatchProteinInput, feature_key: Optional[str]=None, **kwargs) -> BatchProteinEmbeddingOutput:
        key = feature_key or self.default_feature_key

        if protein_input.features is None:
            raise ValueError("ProteinCNNEncoder: protein_input.features is None")

        if not isinstance(protein_input.features, dict):
            # legacy case: features is directly a tensor
            x = protein_input.features
        else:
            if key not in protein_input.features:
                raise KeyError(
                    f"ProteinCNNEncoder: features['{key}'] not found in batch.features"
                )
            x = protein_input.features[key] # [B, L, C]
        lengths = getattr(protein_input, "lengths", None)
        z = self.cnn(x, lengths=lengths)  # [B, D]
        return BatchProteinEmbeddingOutput(embeddings=z)