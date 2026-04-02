from ..prediction_heads.base import BasePredictionHead
from ..architectures.mlp import MLPArchitecture
import torch
<<<<<<< unify-model-instantiation
from typing import Dict, Any, List, Optional, Union, Mapping
from dataclasses import dataclass, field, is_dataclass
=======
from collections.abc import Mapping
from typing import Dict, Any, List, Optional
from dataclasses import asdict, dataclass, field, is_dataclass
>>>>>>> main
from ..schema.outputs import BatchEmbeddingOutput, BatchAnnotationOutput


@dataclass
class FunctionHeadConfig:
    input_dim: int = 0
    output_dim: int = 0
    hidden_dims: List[int] = field(default_factory=lambda: [512, 256])
    dropout: float = 0.1
    activation: str = "relu"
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
                 activation: str = "relu", **kwargs):
        super().__init__()
        self.architecture = MLPArchitecture(input_dim, output_dim, hidden_dims, dropout, activation, **kwargs)
        self.config = self.architecture.get_config()
    
    def forward(self, embeddings: BatchEmbeddingOutput, go_embeddings: Optional[BatchEmbeddingOutput] = None) -> BatchAnnotationOutput:
        if isinstance(embeddings.embeddings, torch.Tensor):
            return BatchAnnotationOutput(
                logits=self.architecture(embeddings.embeddings),
            )
        else:
            raise ValueError("BatchEmbeddingOutput must contain a single tensor. But got: {}".format(type(embeddings.embeddings)))
    
    def get_config(self) -> Dict[str, Any]:
        return self.architecture.get_config()


def normalize_function_head_config(
<<<<<<< unify-model-instantiation
    head: Optional[
        Union["FunctionPredictionHead", FunctionHeadConfig, Dict[str, Any], Mapping[str, Any]]
    ],
=======
    head: Any,
>>>>>>> main
    *,
    default_output_dim: int,
    default_hidden_dims: List[int],
    default_dropout: float,
    default_activation: str = "relu",
) -> Dict[str, Any]:
<<<<<<< unify-model-instantiation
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
        }

    if isinstance(head, Mapping):
        return {
            "output_dim": head["output_dim"],
            "hidden_dims": list(head.get("hidden_dims", default_hidden_dims)),
            "dropout": head.get("dropout", default_dropout),
            "activation": head.get("activation", default_activation),
        }

    if is_dataclass(head):
        return {
            "output_dim": head.output_dim,
            "hidden_dims": list(head.hidden_dims),
            "dropout": head.dropout,
            "activation": getattr(head, "activation", default_activation),
        }

    raise TypeError(f"Unsupported function head type: {type(head)}")
=======
    """Normalize supported head inputs into a dict-like config."""
    if head is None:
        normalized: Dict[str, Any] = {
            "output_dim": default_output_dim,
            "hidden_dims": default_hidden_dims,
            "dropout": default_dropout,
            "activation": default_activation,
        }
    elif isinstance(head, FunctionPredictionHead):
        normalized = dict(head.get_config())
    elif is_dataclass(head):
        normalized = asdict(head)
    elif isinstance(head, Mapping):
        normalized = dict(head)
    else:
        raise TypeError(
            "head must be FunctionHeadConfig, FunctionPredictionHead, a mapping, or None. "
            f"Got {type(head)}."
        )

    normalized.setdefault("output_dim", default_output_dim)
    normalized.setdefault("hidden_dims", default_hidden_dims)
    normalized.setdefault("dropout", default_dropout)
    normalized.setdefault("activation", default_activation)
    return normalized
>>>>>>> main
    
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
