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

    where:
        - s_i are the predicted scores for positive labels
        - s_j are the predicted scores for negative labels
        - T is a temperature hyperparameter controlling the softness of the loss.
           As T increases, scores get larger → sharper → more extreme
           As T decreases, scores get smaller → softer → less extreme
        - margin is a margin hyperparameter for the pairwise term
        L_zb = classification-like (push positives up, negatives down)
        L_pr = ranking (positives > negatives)

    """

    def __init__(
        self,
        num_classes: int,
        temperature: float = 2.0,
        margin: float = 0.0,
        pairwise_weight: float = 0.1,
        reduction: Literal["mean", "sum"] = "mean",
        **kwargs,
    ):
        super().__init__(num_classes=num_classes, **kwargs)

        if temperature <= 0:
            raise ValueError("temperature must be > 0")
        if pairwise_weight < 0:
            raise ValueError("pairwise_weight must be >= 0")
        if reduction not in ("mean", "sum"):
            raise ValueError("reduction must be 'mean' or 'sum'")

        self.temperature = float(temperature)
        self.margin = float(margin)
        self.pairwise_weight = float(pairwise_weight)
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

    def _debug_checks(
        self,
        *,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        active: torch.Tensor,
        class_weight: Optional[torch.Tensor],
        L_zb: torch.Tensor,
        L_pr: torch.Tensor,
        L: torch.Tensor,
    ) -> None:

        with torch.no_grad():
            y = targets > 0.5
            n_pos = (y & active).sum(dim=-1)
            n_neg = ((~y) & active).sum(dim=-1)

            print("=== ZLPR debug ===")
            print("predictions:", predictions.shape, predictions.dtype, predictions.device)
            print("targets:", targets.shape, targets.dtype, targets.device)
            print("active labels per sample:", active.sum(dim=-1).float().mean().item())
            print("pos/sample min mean max:", n_pos.min().item(), n_pos.float().mean().item(), n_pos.max().item())
            print("neg/sample min mean max:", n_neg.min().item(), n_neg.float().mean().item(), n_neg.max().item())

            print("pred min mean max:",
                  predictions.min().item(),
                  predictions.mean().item(),
                  predictions.max().item())

            if class_weight is not None:
                cw_full = class_weight.expand_as(predictions)
                print("class_weight min median max:",
                      cw_full.min().item(),
                      cw_full.median().item(),
                      cw_full.max().item())

            print("L_zb min mean max:", L_zb.min().item(), L_zb.mean().item(), L_zb.max().item())
            print("L_pr min mean max:", L_pr.min().item(), L_pr.mean().item(), L_pr.max().item())
            print("L total min mean max:", L.min().item(), L.mean().item(), L.max().item())

            if not torch.isfinite(L).all():
                bad = ~torch.isfinite(L)
                raise FloatingPointError(
                    f"ZLPR produced non-finite per-sample losses: {bad.sum().item()} bad samples"
                )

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

        if predictions.ndim != 2 or targets.ndim != 2:
            raise ValueError(
                f"predictions and targets must be 2D [B, C], got "
                f"{tuple(predictions.shape)} and {tuple(targets.shape)}"
            )
        if predictions.shape != targets.shape:
            raise ValueError(
                f"predictions and targets must have equal shape, got "
                f"{tuple(predictions.shape)} and {tuple(targets.shape)}"
            )

        if predictions.shape[1] != self.num_classes:
            raise ValueError(
                f"Expected C={self.num_classes}, got predictions.shape[1]={predictions.shape[1]}"
            )

        if not torch.isfinite(predictions).all():
            raise FloatingPointError("predictions contain NaN/Inf")

        T = self.temperature
        s = predictions / T
        y = targets > 0.5

        label_mask = self._broadcast_optional(label_mask, predictions, name="label_mask")
        class_weight = self._broadcast_optional(class_weight, predictions, name="class_weight")
        sample_weight = self._broadcast_optional(sample_weight, predictions, name="sample_weight")

        active = torch.ones_like(y, dtype=torch.bool)

        if label_mask is not None:
            active = active & (label_mask > 0)

        if class_weight is not None:
            active = active & (class_weight > 0)

        neg_mask = (~y) & active
        pos_mask = y & active

        very_neg = torch.finfo(s.dtype).min / 4.0

        # Negative term:
        # penalizes high scores for negatives.
        # Do NOT apply class_weight here; otherwise rare labels dominate as negatives.
        neg_terms = s.masked_fill(~neg_mask, very_neg)

        # Positive term:
        # penalizes low scores for positives.
        # Apply class_weight only here.
        pos_log_weight = torch.zeros_like(s)
        if class_weight is not None:
            pos_log_weight = torch.log(
                class_weight.clamp(min=torch.finfo(s.dtype).tiny)
            )

        pos_terms = (-s + pos_log_weight).masked_fill(~pos_mask, very_neg)

        zeros = torch.zeros_like(s[:, :1])

        neg_loss = torch.logsumexp(torch.cat([neg_terms, zeros], dim=-1), dim=-1)
        pos_loss = torch.logsumexp(torch.cat([pos_terms, zeros], dim=-1), dim=-1)

        L_zb = neg_loss + pos_loss

        pos_lse = torch.logsumexp(pos_terms, dim=-1)
        neg_lse = torch.logsumexp(neg_terms, dim=-1)

        has_pos = pos_mask.any(dim=-1)
        has_neg = neg_mask.any(dim=-1)
        has_pair = has_pos & has_neg

        # Equivalent compact form of:
        # log(1 + sum_pos sum_neg exp(-(s_pos - s_neg - margin)))
        L_pr_raw = F.softplus(pos_lse + neg_lse + (self.margin / T))
        L_pr = torch.where(has_pair, L_pr_raw, torch.zeros_like(L_pr_raw))

        L = L_zb + self.pairwise_weight * L_pr

        if sample_weight is not None:
            if sample_weight.shape[-1] == predictions.shape[1]:
                sample_scale = sample_weight.mean(dim=-1)
            else:
                sample_scale = sample_weight.view(-1)
            L = L * sample_scale

        self._debug_checks(
            predictions=predictions,
            targets=targets,
            active=active,
            class_weight=class_weight,
            L_zb=L_zb,
            L_pr=L_pr,
            L=L,
        )

        loss = L.sum() if self.reduction == "sum" else L.mean()

        if not torch.isfinite(loss):
            raise FloatingPointError(f"ZLPR final loss is non-finite: {loss}")

        if not return_components:
            return loss

        comps = {
            "zlpr_total": loss.detach(),
            "zlpr_zb": L_zb.mean().detach(),
            "zlpr_pr": L_pr.mean().detach(),
            "zlpr_pairwise_weight": torch.tensor(
                self.pairwise_weight,
                device=predictions.device,
                dtype=predictions.dtype,
            ),
            "zlpr_temperature": torch.tensor(
                self.temperature,
                device=predictions.device,
                dtype=predictions.dtype,
            ),
            "zlpr_margin": torch.tensor(
                self.margin,
                device=predictions.device,
                dtype=predictions.dtype,
            ),
        }
        return loss, comps

    def get_config(self) -> Dict[str, Any]:
        cfg = super().get_config()
        cfg.update(
            {
                "temperature": self.temperature,
                "margin": self.margin,
                "pairwise_weight": self.pairwise_weight,
                "reduction": self.reduction,
            }
        )
        return cfg