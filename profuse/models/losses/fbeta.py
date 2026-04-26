from typing import Any, Dict, Literal, Optional, Tuple

import torch

from profuse.models.losses.classification import BaseClassificationObjective


class SoftFBetaLoss(BaseClassificationObjective):
    r"""
    Differentiable F-beta surrogate returning a loss of 1 - F-beta.

    mode:
      - "protein": compute F-beta per sample across labels, then reduce over batch
      - "go": compute F-beta per label across batch, then reduce over labels
    """

    def __init__(
        self,
        num_classes: int,
        mode: Literal["protein", "go"] = "protein",
        beta: float = 1.0,
        reduction: Literal["mean", "sum"] = "mean",
        eps: float = 1e-8,
        **kwargs,
    ):
        super().__init__(num_classes=num_classes, **kwargs)
        if mode not in ("protein", "go"):
            raise ValueError("mode must be 'protein' or 'go'")
        if reduction not in ("mean", "sum"):
            raise ValueError("reduction must be 'mean' or 'sum'")
        self.mode = mode
        self.beta = float(beta)
        self.reduction = reduction
        self.eps = float(eps)

    @staticmethod
    def _apply_mask(x: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        if mask is None:
            return x
        return x * mask.to(dtype=x.dtype, device=x.device)

    def _reduce_scalar(self, x: torch.Tensor) -> torch.Tensor:
        return x.sum() if self.reduction == "sum" else x.mean()

    def compute_loss(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        *,
        probs_from_logits: bool = True,
        class_weight: Optional[torch.Tensor] = None,
        sample_weight: Optional[torch.Tensor] = None,
        label_mask: Optional[torch.Tensor] = None,
        return_components: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if predictions.ndim != 2 or targets.ndim != 2 or predictions.shape != targets.shape:
            raise ValueError("predictions and targets must be [B, C] with equal shapes")

        p = torch.sigmoid(predictions) if probs_from_logits else predictions.clamp(0, 1)
        t = targets.to(p)

        if class_weight is not None and class_weight.ndim == 1:
            class_weight = class_weight.view(1, -1)
        if sample_weight is not None and sample_weight.ndim == 1:
            sample_weight = sample_weight.view(-1, 1)
        if label_mask is not None and label_mask.ndim == 1:
            label_mask = label_mask.view(1, -1)

        if label_mask is not None:
            p = self._apply_mask(p, label_mask)
            t = self._apply_mask(t, label_mask)
        if class_weight is not None:
            p = p * class_weight.to(p)
            t = t * class_weight.to(t)
        if sample_weight is not None:
            p = p * sample_weight.to(p)
            t = t * sample_weight.to(t)

        axis = 1 if self.mode == "protein" else 0
        tp = (p * t).sum(dim=axis)
        fp = (p * (1.0 - t)).sum(dim=axis)
        fn = ((1.0 - p) * t).sum(dim=axis)

        beta2 = self.beta * self.beta
        num = (1.0 + beta2) * tp
        den = (1.0 + beta2) * tp + beta2 * fn + fp + self.eps
        fbeta = num / den
        fbeta = torch.nan_to_num(fbeta, 0.0, 0.0, 0.0)

        loss_vec = 1.0 - fbeta
        loss = self._reduce_scalar(loss_vec)

        if not return_components:
            return loss
        comps = {
            "fbeta": fbeta.mean().detach(),
            "loss_fbeta": loss.detach(),
        }
        return loss, comps

    def get_config(self) -> Dict[str, Any]:
        cfg = super().get_config()
        cfg.update({
            "mode": self.mode,
            "beta": self.beta,
            "reduction": self.reduction,
            "eps": self.eps,
        })
        return cfg
