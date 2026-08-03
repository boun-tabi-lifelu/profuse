from ..prediction_heads.base import BasePredictionHead
from ..architectures.mlp import MLPArchitecture
import torch
import torch.nn as nn
from collections.abc import Mapping
from typing import Dict, Any, List, Optional, Union, Mapping
from dataclasses import asdict, dataclass, field, is_dataclass
from ..schema.outputs import BatchEmbeddingOutput, BatchAnnotationOutput


@dataclass
class FunctionHeadConfig:
    input_dim: int = 0
    output_dim: int = 0
    hidden_dims: List[int] = field(default_factory=lambda: [512, 256])
    dropout: float = 0.1
    activation: str = "relu"
    input_norm: bool = False
    residual: bool = False
    def __post_init__(self):
        if self.output_dim <= 0:
            raise ValueError("FunctionHeadConfig.output_dim must be > 0")
        if self.hidden_dims is None:
            self.hidden_dims = []
        else:
            self.hidden_dims = list(self.hidden_dims)
        if any(h <= 0 for h in self.hidden_dims):
            raise ValueError("FunctionHeadConfig.hidden_dims must contain only positive ints.")


class FunctionPredictionHead(BasePredictionHead):
    """Function prediction head."""
    
    def __init__(self, input_dim: int, output_dim: int,
                 hidden_dims: List[int], dropout: float = 0.1,
                 activation: str = "relu", input_norm: bool = False,
                 residual: bool = False, **kwargs):
        super().__init__()
        if input_dim is None or int(input_dim) <= 0:
            raise ValueError(
                f"FunctionPredictionHead.input_dim must be positive, got {input_dim}. "
                "If this head is supposed to infer input_dim from the model, do not let "
                "Hydra eagerly instantiate it; keep the head as raw config and let the "
                "owning model or BaseModel resolve it first."
            )
        if output_dim is None or int(output_dim) <= 0:
            raise ValueError(
                f"FunctionPredictionHead.output_dim must be positive, got {output_dim}."
            )
        if residual and int(input_dim) != int(output_dim):
            raise ValueError(
                "FunctionPredictionHead residual mode requires input_dim == output_dim, "
                f"got input_dim={input_dim}, output_dim={output_dim}."
            )
        # Optional LayerNorm on the pooled protein vector (before the MLP).
        # Removes the length-dependent scale that SumPooling introduces, so the
        # head sees a stable input regardless of protein length / aggregation.
        self.input_norm = nn.LayerNorm(int(input_dim)) if input_norm else None
        self.residual = bool(residual)
        self.architecture = MLPArchitecture(input_dim, output_dim, hidden_dims, dropout, activation, **kwargs)
        self.config = self.architecture.get_config()
        self.config["input_norm"] = self.input_norm is not None
        self.config["residual"] = self.residual

    def forward(self, embeddings: BatchEmbeddingOutput, go_embeddings: Optional[BatchEmbeddingOutput] = None) -> BatchAnnotationOutput:
        if isinstance(embeddings.embeddings, torch.Tensor):
            x = embeddings.embeddings
            if self.input_norm is not None:
                x = self.input_norm(x)
            logits = self.architecture(x)
            if self.residual:
                logits = logits + embeddings.embeddings
            return BatchAnnotationOutput(
                logits=logits,
            )
        else:
            raise ValueError("BatchEmbeddingOutput must contain a single tensor. But got: {}".format(type(embeddings.embeddings)))
    
    def get_config(self) -> Dict[str, Any]:
        return dict(self.config)


class IdentityPredictionHead(BasePredictionHead):
    """Return incoming classwise logits unchanged."""

    def __init__(self, **kwargs):
        super().__init__()
        self.extra_config = dict(kwargs)

    def forward(
        self,
        embeddings: BatchEmbeddingOutput,
        go_embeddings: Optional[BatchEmbeddingOutput] = None,
    ) -> BatchAnnotationOutput:
        if not isinstance(embeddings.embeddings, torch.Tensor):
            raise ValueError(
                "IdentityPredictionHead requires tensor embeddings, "
                f"got {type(embeddings.embeddings)}."
            )
        return BatchAnnotationOutput(logits=embeddings.embeddings)

    def get_config(self) -> Dict[str, Any]:
        cfg = {
            "_target_": "profuse.models.prediction_heads.classifier.IdentityPredictionHead"
        }
        cfg.update(self.extra_config)
        return cfg


def normalize_function_head_config(
    head: Optional[
        Union["FunctionPredictionHead", FunctionHeadConfig, Dict[str, Any], Mapping[str, Any]]
    ],
    *,
    default_output_dim: int,
    default_hidden_dims: List[int],
    default_dropout: float,
    default_activation: str = "relu",
) -> Dict[str, Any]:
    if head is None:
        return {
            "output_dim": default_output_dim,
            "hidden_dims": list(default_hidden_dims),
            "dropout": default_dropout,
            "activation": default_activation,
        }

    if isinstance(head, FunctionPredictionHead):
        cfg = dict(head.get_config())
        return {
            "output_dim": cfg["output_dim"],
            "hidden_dims": list(cfg.get("hidden_dims", default_hidden_dims)),
            "dropout": cfg.get("dropout", default_dropout),
            "activation": cfg.get("activation", default_activation),
            "input_norm": cfg.get("input_norm", False),
            "residual": cfg.get("residual", False),
        }

    if isinstance(head, Mapping):
        output_dim = head.get("output_dim", default_output_dim)
        if output_dim is None:
            output_dim = default_output_dim
        return {
            "output_dim": output_dim,
            "hidden_dims": list(head.get("hidden_dims", default_hidden_dims)),
            "dropout": head.get("dropout", default_dropout),
            "activation": head.get("activation", default_activation),
            "input_norm": head.get("input_norm", False),
            "residual": head.get("residual", False),
        }

    if is_dataclass(head):
        output_dim = head.output_dim
        if output_dim is None:
            output_dim = default_output_dim
        return {
            "output_dim": output_dim,
            "hidden_dims": list(head.hidden_dims),
            "dropout": head.dropout,
            "activation": getattr(head, "activation", default_activation),
            "input_norm": getattr(head, "input_norm", False),
            "residual": getattr(head, "residual", False),
        }

    raise TypeError(f"Unsupported function head type: {type(head)}")

    
if __name__ == "__main__":
    from ..schema.inputs import ProteinInput, BatchProteinInput
    from ..schema.outputs import BatchResidueEmbeddingOutput
    from ..encoders.sequence.esm import ESMProteinEncoder
    from ..pooling.base import MeanPooling

    encoder = ESMProteinEncoder(path="~/.cache/profuse/esm", model="ESM-2-8M")
    protein_input = ProteinInput(sequence="MALWMRLLPLLALLALWGPDPAAA")
    residue_embeddings = encoder(protein_input)
    print(residue_embeddings.embeddings.shape)
    pooling = MeanPooling()
    protein_embeddings = pooling(residue_embeddings)
    print(protein_embeddings.embeddings.shape)
    head = FunctionPredictionHead(input_dim=protein_embeddings.embeddings.shape[-1], output_dim=10, hidden_dims=[100, 100])
    print(head.get_config())
    annotations = head(protein_embeddings)
    print(annotations.logits.shape)
    print(annotations.logits)
    protein_input = BatchProteinInput(
        sequences=["MALWMRLLPLLALLALWGPDPAAA", "MALWMRLLPLLALLALWGPDPAAA"]
    )
    residue_embeddings = encoder(protein_input)
    print(residue_embeddings.embeddings.shape)
    protein_embeddings = pooling(residue_embeddings)
    print(protein_embeddings.embeddings.shape)
    annotations = head(protein_embeddings)
    print(annotations.scores.shape)
    # run python -m profuse.models.prediction_heads.classifier
