from .base import BaseObjective
from collections.abc import Mapping
from typing import Dict, Any, Optional
import logging
import torch
import torch.nn as nn

from .weighting import compute_pos_weight_from_records


logger = logging.getLogger(__name__)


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


class BCEWithLogitsPerClassPosWeightLoss(BaseClassificationObjective):
    def __init__(self, pos_weight: Optional[Any] = None, **kwargs):
        super().__init__(**kwargs)
        self.register_buffer("pos_weight", self._normalise_pos_weight(pos_weight))

    def _normalise_pos_weight(self, pos_weight: Optional[Any]) -> Optional[torch.Tensor]:
        if pos_weight is None:
            return None

        if isinstance(pos_weight, Mapping):
            pos_weight = [
                weight
                for _, weight in sorted(
                    pos_weight.items(),
                    key=lambda item: int(item[0]),
                )
            ]

        pos_weight = torch.as_tensor(pos_weight, dtype=torch.float32)
        if pos_weight.ndim != 1 or pos_weight.numel() != self.num_classes:
            raise ValueError(
                "pos_weight must be 1D with length=num_classes, "
                f"got shape={tuple(pos_weight.shape)} for num_classes={self.num_classes}"
        )
        return pos_weight.detach().clone()

    def set_pos_weight(self, pos_weight: Any) -> None:
        self.register_buffer("pos_weight", self._normalise_pos_weight(pos_weight))

    def initialize_from_training_records(self, records) -> bool:
        if self.pos_weight is not None:
            return False
        pos_weight = compute_pos_weight_from_records(records)
        if pos_weight is None:
            logger.warning(
                "Could not derive pos_weight from train labels; falling back to "
                "batch-local weights."
            )
            return False
        self.set_pos_weight(pos_weight)
        logger.info("Initialized %s.pos_weight from train labels.", type(self).__name__)
        return True

    def compute_loss(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if predictions.ndim != 2 or targets.ndim != 2 or predictions.shape != targets.shape:
            raise ValueError("predictions and targets must be [B, C] with equal shapes")

        targets = targets.to(dtype=predictions.dtype, device=predictions.device)

        if self.pos_weight is None:
            num_pos = targets.sum(dim=0)
            num_neg = (1.0 - targets).sum(dim=0)
            ratio = (num_neg.clamp_min(1.0) / num_pos.clamp_min(1.0)).clamp(max=50.0)
            pos_weight = torch.log(ratio + 1e-8).detach()
        else:
            pos_weight = self.pos_weight.to(predictions.device)

        return torch.nn.functional.binary_cross_entropy_with_logits(
            predictions,
            targets,
            pos_weight=pos_weight
        )
    
class AsymmetricLoss(BaseClassificationObjective):
    """Asymmetric loss for multi-label classification.

    This loss keeps the positive term close to BCE while aggressively
    down-weighting easy negatives, which is useful when each sample has many
    more negative labels than positive labels.
    """

    def __init__(
        self,
        gamma_pos: float = 0.0,
        gamma_neg: float = 1.0,
        clip: float = 0.00,
        eps: float = 1.0e-8,
        disable_torch_grad_focal_loss: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if gamma_pos < 0 or gamma_neg < 0:
            raise ValueError("gamma_pos and gamma_neg must be non-negative")
        if clip < 0 or clip >= 1:
            raise ValueError("clip must be in [0, 1)")
        self.gamma_pos = float(gamma_pos)
        self.gamma_neg = float(gamma_neg)
        self.clip = float(clip)
        self.eps = float(eps)
        self.disable_torch_grad_focal_loss = bool(disable_torch_grad_focal_loss)

    def compute_loss(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if predictions.ndim != 2 or targets.ndim != 2 or predictions.shape != targets.shape:
            raise ValueError("predictions and targets must be [B, C] with equal shapes")

        targets = targets.to(dtype=predictions.dtype, device=predictions.device)

        xs_pos = torch.sigmoid(predictions)
        xs_neg = 1.0 - xs_pos

        if self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1.0)

        log_pos = torch.log(xs_pos.clamp(min=self.eps))
        log_neg = torch.log(xs_neg.clamp(min=self.eps))

        pos_loss = targets * log_pos
        neg_loss = (1.0 - targets) * log_neg
        loss = pos_loss + neg_loss

        if self.gamma_pos > 0 or self.gamma_neg > 0:
            pt = xs_pos * targets + xs_neg * (1.0 - targets)
            gamma = self.gamma_pos * targets + self.gamma_neg * (1.0 - targets)

            if self.disable_torch_grad_focal_loss:
                with torch.no_grad():
                    focal_weight = torch.pow(1.0 - pt, gamma)
            else:
                focal_weight = torch.pow(1.0 - pt, gamma)

            loss = loss * focal_weight

        return -loss.mean()

    def get_config(self) -> Dict[str, Any]:
        cfg = super().get_config()
        cfg.update({
            "gamma_pos": self.gamma_pos,
            "gamma_neg": self.gamma_neg,
            "clip": self.clip,
            "eps": self.eps,
            "disable_torch_grad_focal_loss": self.disable_torch_grad_focal_loss,
        })
        return cfg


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
