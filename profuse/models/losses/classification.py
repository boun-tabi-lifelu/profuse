from .base import BaseObjective
from typing import Dict, Any
import torch
import torch.nn as nn


class BaseClassificationObjective(BaseObjective):
    """Base class for classification objectives.
    
    This class extends BaseObjective with classification-specific
    functionality and validation.
    """
    
    def __init__(self, num_classes: int, **kwargs):
        """Initialize the classification objective.
        
        Args:
            num_classes: Number of classes for classification
            **kwargs: Additional objective-specific parameters
        """
        super().__init__(**kwargs)
        self.num_classes = num_classes
        self._validate_num_classes()
    
    def _validate_num_classes(self):
        """Validate number of classes."""
        if self.num_classes <= 0:
            raise ValueError(f"num_classes must be positive, got {self.num_classes}")
    
    def get_config(self) -> Dict[str, Any]:
        """Get the configuration of the classification objective."""
        config = super().get_config()
        config.update({
            "num_classes": self.num_classes
        })
        return config

class BinaryCrossEntropyLoss(BaseClassificationObjective):
    """Binary cross-entropy loss"""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    
    def compute_loss(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return nn.functional.binary_cross_entropy_with_logits(predictions, targets)
    

if __name__ == "__main__":
    from ..schema.outputs import BatchAnnotationOutput
    from ..schema.inputs import BatchProteinInput
    from ..prediction_heads.classifier import FunctionPredictionHead
    from ..encoders.sequence.esm import ESMProteinEncoder
    from ..architectures.pooling.base import MeanPooling
    
    encoder = ESMProteinEncoder(path="~/.cache/profuse/esm", model="ESM-2-8M")
    protein_input = BatchProteinInput(
        sequences=["MALWMRLLPLLALLALWGPDPAAA", "MALWMRLLPLLALLALWGPDPAAA"]
    )
    residue_embeddings = encoder(protein_input)
    print(residue_embeddings.embeddings.shape)
    pooling = MeanPooling()
    protein_embeddings = pooling(residue_embeddings)
    print(protein_embeddings.embeddings.shape)
    head = FunctionPredictionHead(input_dim=protein_embeddings.embeddings.shape[-1], output_dim=10, hidden_dims=[100, 100])
    annotations = head(protein_embeddings)
    print(annotations.scores.shape)
    print(annotations.scores)
    loss = BinaryCrossEntropyLoss(num_classes=10)
    print(loss.compute_loss(annotations.scores, torch.randn(2, 10)))
    print(loss.get_config())

    # run python -m profuse.models.losses.classification
    