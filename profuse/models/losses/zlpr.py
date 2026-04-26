from typing import Any, Dict, Literal, Optional, Tuple

import torch
import torch.nn.functional as F

from profuse.models.losses.classification import BaseClassificationObjective


class ZLPRLoss(BaseClassificationObjective):
    r"""
    Zero-bounded LogSumExp + Pairwise Rank loss.

    Per-sample:
      L_zb = log(1 + sum_pos exp(-s_i / T)) + log(1 + sum_neg exp(s_j / T))
      L_pr = log(1 + sum_pos sum_neg exp(-(s_i - s_j - margin) / T))
      L = L_zb + L_pr
    """

    def __init__(
        self,
        num_classes: int,
        temperature: float = 1.0,
        margin: float = 0.0,
        reduction: Literal["mean", "sum"] = "mean",
        **kwargs,
    ):
        super().__init__(num_classes=num_classes, **kwargs)
        if temperature <= 0:
            raise ValueError("temperature must be > 0")
        if reduction not in ("mean", "sum"):
            raise ValueError("reduction must be 'mean' or 'sum'")
        self.temperature = float(temperature)
        self.margin = float(margin)
        self.reduction = reduction

    @staticmethod
    def _broadcast_optional(
        x: Optional[torch.Tensor],
        predictions: torch.Tensor,
        *,
        name: str,
    ) -> Optional[torch.Tensor]:
        if x is None:
            return None
        x = x.to(dtype=predictions.dtype, device=predictions.device)
        if x.ndim == 1:
            if x.numel() == predictions.shape[1]:
                x = x.view(1, -1)
            elif x.numel() == predictions.shape[0]:
                x = x.view(-1, 1)
            else:
                raise ValueError(f"{name} must have length B or C when 1D")
        if (
            x.shape != predictions.shape
            and x.shape != (1, predictions.shape[1])
            and x.shape != (predictions.shape[0], 1)
        ):
            raise ValueError(f"{name} must be broadcastable to predictions")
        return x

    def compute_loss(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        *,
        label_mask: Optional[torch.Tensor] = None,
        class_weight: Optional[torch.Tensor] = None,
        sample_weight: Optional[torch.Tensor] = None,
        return_components: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if predictions.ndim != 2 or targets.ndim != 2 or predictions.shape != targets.shape:
            raise ValueError("predictions and targets must be [B, C] with equal shapes")

        T = self.temperature
        s = predictions / T
        y = (targets > 0.5).to(s.dtype)

        m = self._broadcast_optional(label_mask, predictions, name="label_mask")
        cw = self._broadcast_optional(class_weight, predictions, name="class_weight")
        sw = self._broadcast_optional(sample_weight, predictions, name="sample_weight")

        active = torch.ones_like(s, dtype=torch.bool)
        if m is not None:
            active = active & (m > 0)

        log_weight = torch.zeros_like(s)
        if cw is not None:
            active = active & (cw > 0)
            log_weight = log_weight + torch.log(cw.clamp(min=torch.finfo(s.dtype).tiny))

        neg_terms = (s + log_weight).masked_fill((y > 0) | ~active, -1e16)
        pos_terms = (-s + log_weight).masked_fill((y <= 0) | ~active, -1e16)

        zeros = torch.zeros_like(s[..., :1])
        neg_loss = torch.logsumexp(torch.cat([neg_terms, zeros], dim=-1), dim=-1)
        pos_loss = torch.logsumexp(torch.cat([pos_terms, zeros], dim=-1), dim=-1)

        L_zb = neg_loss + pos_loss
        pos_lse = torch.logsumexp(pos_terms, dim=-1)
        neg_lse = torch.logsumexp(neg_terms, dim=-1)
        L_pr = F.softplus(pos_lse + neg_lse + (self.margin / T))
        L = L_zb + L_pr

        if sw is not None:
            if sw.shape[-1] == predictions.shape[1]:
                sample_scale = sw.mean(dim=-1)
            else:
                sample_scale = sw.view(-1)
            L = L * sample_scale

        loss = L.sum() if self.reduction == "sum" else L.mean()
        if not return_components:
            return loss

        comps = {
            "zlpr_total": loss.detach(),
            "zlpr_zb": L_zb.mean().detach(),
            "zlpr_pr": L_pr.mean().detach(),
        }
        return loss, comps

    def get_config(self) -> Dict[str, Any]:
        cfg = super().get_config()
        cfg.update({
            "temperature": self.temperature,
            "margin": self.margin,
            "reduction": self.reduction,
        })
        return cfg
