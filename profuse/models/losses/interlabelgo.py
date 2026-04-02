import json
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, Literal
import torch
import torch.nn.functional as F

from profuse.models.losses.classification import BaseClassificationObjective


def _load_label2id(label2id: Optional[Dict[str, int] | str]) -> Optional[Dict[str, int]]:
    if label2id is None:
        return None
    if isinstance(label2id, dict):
        return {str(term): int(idx) for term, idx in label2id.items()}
    with open(label2id, "r") as f:
        loaded = json.load(f)
    return {str(term): int(idx) for term, idx in loaded.items()}


def _load_ia_map(ia_file: str | Path) -> Dict[str, float]:
    ia_map: Dict[str, float] = {}
    with open(ia_file, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            ia_map[str(parts[0])] = float(parts[1])
    return ia_map


def _build_class_weight_from_ia(
    *,
    num_classes: int,
    label2id: Dict[str, int],
    ia_file: str | Path,
    ia_floor: float,
) -> torch.Tensor:
    ia_map = _load_ia_map(ia_file)
    weights = torch.full((num_classes,), float(ia_floor), dtype=torch.float32)
    for go_term, idx in label2id.items():
        if idx < 0 or idx >= num_classes:
            raise ValueError(f"label2id index out of bounds for {go_term}: {idx}")
        weights[idx] = float(ia_map.get(go_term, 0.0)) + float(ia_floor)
    return weights


class ZLPRLoss(BaseClassificationObjective):
    r"""
    Zero-bounded LogSumExp + Pairwise Rank loss (Su et al., 2022 style).

    Per-sample:
      L_zb = log(1 + Σ_pos exp(-(s_i)/T)) + log(1 + Σ_neg exp( (s_j)/T))
      L_pr = log(1 + Σ_{i∈pos} Σ_{j∈neg} exp(-(s_i - s_j - margin)/T))
      L    = L_zb + L_pr

    Args:
      temperature: softening temperature T (>0)
      margin: optional additive margin on (s_i - s_j)
      reduction: "mean" or "sum" across batch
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
    def _apply_mask(x: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        if mask is None:
            return x
        return x * mask.to(dtype=x.dtype, device=x.device)

    def compute_loss(
        self,
        predictions: torch.Tensor,  # logits [B, C]
        targets: torch.Tensor,      # {0,1} [B, C]
        *,
        label_mask: Optional[torch.Tensor] = None,  # [C] or [B,C]
        return_components: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if predictions.ndim != 2 or targets.ndim != 2 or predictions.shape != targets.shape:
            raise ValueError("predictions and targets must be [B, C] with equal shapes")

        B, C = predictions.shape
        T = self.temperature
        s = predictions / T
        y = (targets > 0.5).to(s.dtype)

        # Broadcast mask
        m = None
        if label_mask is not None:
            m = label_mask.to(dtype=s.dtype, device=s.device)
            if m.ndim == 1:
                m = m.view(1, -1)

        pos = y
        neg = 1.0 - y
        if m is not None:
            pos = pos * m
            neg = neg * m

        # # Zero-bounded terms wrt s0=0
        # L_zb_pos = torch.log1p(torch.sum(torch.exp(-s) * pos, dim=1))  # [B]
        # L_zb_neg = torch.log1p(torch.sum(torch.exp( s) * neg, dim=1))  # [B]
        # L_zb = L_zb_pos + L_zb_neg


        # sum over positives: Σ_pos exp(-s)
        pos_sum = pos.sum(dim=1)
        neg_sum = neg.sum(dim=1)

        # mask out non-selected entries with -inf before logsumexp
        pos_term = torch.where(pos > 0, -s, torch.full_like(s, -float("inf")))
        neg_term = torch.where(neg > 0,  s, torch.full_like(s, -float("inf")))

        # log Σ exp(...)
        lse_pos = torch.logsumexp(pos_term, dim=1)  # = log Σ_pos exp(-s)
        lse_neg = torch.logsumexp(neg_term, dim=1)  # = log Σ_neg exp( s)

        # log(1 + Σ exp(...)) = softplus(lse)
        L_zb_pos = torch.where(
            pos_sum > 0,
            F.softplus(lse_pos),
            torch.zeros_like(lse_pos),
        )
        L_zb_neg = torch.where(
            neg_sum > 0,
            F.softplus(lse_neg),
            torch.zeros_like(lse_neg),
        )

        L_zb = L_zb_pos + L_zb_neg

        # Pairwise ranking term
        L_pr_list = []
        adj_margin = self.margin / T
        for b in range(B):
            sb = s[b]
            pb = pos[b].bool()
            nb = neg[b].bool()
            if pb.sum() == 0 or nb.sum() == 0:
                L_pr_list.append(sb.new_zeros(()))
                continue
            s_pos = sb[pb]   # [P]
            s_neg = sb[nb]   # [N]
            diff = s_pos.unsqueeze(1) - s_neg.unsqueeze(0) - adj_margin  # [P,N]
            # L_pr_list.append(torch.log1p(torch.exp(-diff)).sum())
            # diff = diff.clamp(min=-50.0, max=50.0)
            # log(1 + exp(-diff)) in a stable way
            L_pr_list.append(F.softplus(-diff).sum())

        L_pr = torch.stack(L_pr_list, dim=0)  # [B]

        L = L_zb + L_pr  # [B]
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


class SoftFBetaLoss(BaseClassificationObjective):
    r"""
    Differentiable Fβ surrogate (returns a **loss** = 1 - Fβ).

    mode:
      - "protein": protein-centric (micro): compute Fβ per-sample across labels, then mean over batch
      - "go":      GO-centric (macro):     compute Fβ per-label across batch, then mean over labels

    You can pass logits and set probs_from_logits=True, or pass probabilities.
    Optional weights/masks are broadcast consistently.

    Returns:
      scalar loss = 1 - Fβ_mode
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
        predictions: torch.Tensor,          # [B, C] logits or probs
        targets: torch.Tensor,              # [B, C]
        *,
        probs_from_logits: bool = True,
        class_weight: Optional[torch.Tensor] = None,    # [C] or [B,C]
        sample_weight: Optional[torch.Tensor] = None,   # [B] or [B,C]
        label_mask: Optional[torch.Tensor] = None,      # [C] or [B,C]
        return_components: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if predictions.ndim != 2 or targets.ndim != 2 or predictions.shape != targets.shape:
            raise ValueError("predictions and targets must be [B, C] with equal shapes")

        p = torch.sigmoid(predictions) if probs_from_logits else predictions.clamp(0, 1)
        t = targets.to(p)

        # broadcast weights
        if class_weight is not None and class_weight.ndim == 1:
            class_weight = class_weight.view(1, -1)
        if sample_weight is not None and sample_weight.ndim == 1:
            sample_weight = sample_weight.view(-1, 1)
        if label_mask is not None and label_mask.ndim == 1:
            label_mask = label_mask.view(1, -1)

        # apply mask/weights to both p and t symmetrically
        if label_mask is not None:
            p = self._apply_mask(p, label_mask)
            t = self._apply_mask(t, label_mask)
        if class_weight is not None:
            p = p * class_weight.to(p)
            t = t * class_weight.to(t)
        if sample_weight is not None:
            p = p * sample_weight.to(p)
            t = t * sample_weight.to(t)

        # reduce axis by mode
        axis = 1 if self.mode == "protein" else 0
        tp = (p * t).sum(dim=axis)
        fp = (p * (1.0 - t)).sum(dim=axis)
        fn = ((1.0 - p) * t).sum(dim=axis)

        beta2 = self.beta * self.beta
        num = (1.0 + beta2) * tp
        den = (1.0 + beta2) * tp + beta2 * fn + fp + self.eps
        fbeta = num / den
        fbeta = torch.nan_to_num(fbeta, 0.0, 0.0, 0.0)

        # turn into loss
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


class InterLabelCompositeLoss(BaseClassificationObjective):
    """
    Compose a primary loss ('bce' or 'zlpr') with optional soft-Fβ regularizers.

    If you want ZLPR or soft-Fβ standalone, use ZLPRLoss / SoftFBetaLoss directly.

    Args:
      primary: 'bce' or 'zlpr'
      composite: 'add' (recommended) or 'mul' (paper style)
      lambda_*: weights for components
      bce options: label smoothing, pos_weight
      zlpr options: temperature, margin
      fbeta_beta: shared beta for both soft-Fβ regularizers

    References:
    InterLabelGO+: unraveling label correlations in protein function prediction 
    https://academic.oup.com/bioinformatics/article/40/11/btae655/7876260?login=false
    """
    def __init__(
        self,
        num_classes: int,
        primary: Literal["bce", "zlpr"] = "bce",
        composite: Literal["add", "mul"] = "add",
        # weights
        lambda_ce: float = 1.0,
        lambda_zlpr: float = 1.0,
        lambda_fbeta_protein: float = 0.25,
        lambda_fbeta_go: float = 0.25,
        # soft-Fβ
        fbeta_beta: float = 1.0,
        # BCE
        bce_label_smoothing: float = 0.0,
        pos_weight: Optional[torch.Tensor] = None,   # [C]
        # Optional paper-style IA weighting for the soft-Fbeta terms
        label2id: Optional[Dict[str, int] | str] = None,
        ia_file: Optional[str] = None,
        class_weight: Optional[torch.Tensor | list[float]] = None,
        ia_floor: float = 1e-16,
        # ZLPR
        zlpr_temperature: float = 1.0,
        zlpr_margin: float = 0.0,
        eps: float = 1e-8,
        **kwargs,
    ):
        super().__init__(num_classes=num_classes, **kwargs)
        if composite not in ("add", "mul"):
            raise ValueError("composite must be 'add' or 'mul'")
        self.primary = primary
        self.composite = composite
        self.lambda_ce = float(lambda_ce)
        self.lambda_zlpr = float(lambda_zlpr)
        self.lambda_fbeta_protein = float(lambda_fbeta_protein)
        self.lambda_fbeta_go = float(lambda_fbeta_go)
        self.fbeta_beta = float(fbeta_beta)
        self.bce_label_smoothing = float(bce_label_smoothing)
        self.ia_file = str(ia_file) if ia_file is not None else None
        self.ia_floor = float(ia_floor)
        self.eps = float(eps)

        # submodules
        self.zlpr = ZLPRLoss(
            num_classes=num_classes,
            temperature=zlpr_temperature,
            margin=zlpr_margin,
        )
        self.fbeta_protein = SoftFBetaLoss(num_classes=num_classes, mode="protein", beta=fbeta_beta)
        self.fbeta_go = SoftFBetaLoss(num_classes=num_classes, mode="go", beta=fbeta_beta)

        # BCE pos_weight buffer (kept here so users can still pass pos_weight once)
        self.register_buffer("pos_weight_buf", None, persistent=False)
        self.register_buffer("class_weight_buf", None, persistent=False)
        if pos_weight is not None:
            self.set_pos_weight(pos_weight)
        if class_weight is not None:
            if isinstance(class_weight, list):
                class_weight = torch.tensor(class_weight, dtype=torch.float32)
            self.set_class_weight(class_weight)
        elif ia_file is not None and label2id is not None:
            resolved_label2id = _load_label2id(label2id)
            if resolved_label2id is None:
                raise ValueError("label2id could not be resolved for IA-weighted InterLabelGO loss")
            ia_weight = _build_class_weight_from_ia(
                num_classes=num_classes,
                label2id=resolved_label2id,
                ia_file=ia_file,
                ia_floor=self.ia_floor,
            )
            self.set_class_weight(ia_weight)

    def set_pos_weight(self, pos_weight: torch.Tensor) -> None:
        if pos_weight.ndim != 1 or pos_weight.numel() != self.num_classes:
            raise ValueError("pos_weight must be 1D with length=num_classes")
        self.register_buffer("pos_weight_buf", pos_weight.detach().clone())

    def set_class_weight(self, class_weight: torch.Tensor) -> None:
        if class_weight.ndim != 1 or class_weight.numel() != self.num_classes:
            raise ValueError("class_weight must be 1D with length=num_classes")
        self.register_buffer("class_weight_buf", class_weight.detach().clone().float())

    # BCE term (logits)
    def _bce(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        *,
        class_weight: Optional[torch.Tensor],
        sample_weight: Optional[torch.Tensor],
        label_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        logits = predictions
        y = targets
        if self.bce_label_smoothing > 0.0:
            s = self.bce_label_smoothing
            y = y * (1 - s) + 0.5 * s

        bce = F.binary_cross_entropy_with_logits(
            logits, y, reduction="none", pos_weight=self.pos_weight_buf
        )  # [B, C]

        # broadcast
        if class_weight is not None and class_weight.ndim == 1:
            class_weight = class_weight.view(1, -1)
        if sample_weight is not None and sample_weight.ndim == 1:
            sample_weight = sample_weight.view(-1, 1)
        if label_mask is not None and label_mask.ndim == 1:
            label_mask = label_mask.view(1, -1)

        if class_weight is not None:
            bce = bce * class_weight.to(bce)
        if sample_weight is not None:
            bce = bce * sample_weight.to(bce)
        if label_mask is not None:
            bce = bce * label_mask.to(bce)

        denom = (label_mask.to(bce.dtype) if label_mask is not None else torch.ones_like(bce)).sum()
        denom = torch.clamp(denom, min=1.0)
        return bce.sum() / denom

    def compute_loss(
        self,
        predictions: torch.Tensor,         # logits [B, C]
        targets: torch.Tensor,             # {0,1} [B, C]
        *,
        class_weight: Optional[torch.Tensor] = None,    # [C] or [B,C]
        sample_weight: Optional[torch.Tensor] = None,   # [B] or [B,C]
        label_mask: Optional[torch.Tensor] = None,      # [C] or [B,C]
        return_components: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, torch.Tensor]]:

        if predictions.ndim != 2 or targets.ndim != 2 or predictions.shape != targets.shape:
            raise ValueError("predictions and targets must be [B, C] with equal shapes")

        comps: Dict[str, torch.Tensor] = {}
        effective_class_weight = class_weight if class_weight is not None else self.class_weight_buf

        # Primary
        if self.primary == "bce":
            primary_val = self._bce(predictions, targets,
                                    class_weight=effective_class_weight,
                                    sample_weight=sample_weight,
                                    label_mask=label_mask)
            primary_val = self.lambda_ce * primary_val
            comps["loss_ce"] = primary_val.detach()
        elif self.primary == "zlpr":
            zlpr_val = self.zlpr.compute_loss(predictions, targets, label_mask=label_mask)
            primary_val = self.lambda_zlpr * zlpr_val
            comps["loss_zlpr"] = primary_val.detach()
        else:
            raise ValueError("primary must be 'bce' or 'zlpr'")

        # soft-Fβ (use same weights/masks)
        l_f_prot = self.lambda_fbeta_protein * self.fbeta_protein.compute_loss(
            predictions, targets,
            probs_from_logits=True,
            class_weight=effective_class_weight, sample_weight=sample_weight,
            label_mask=label_mask
        )
        l_f_go = self.lambda_fbeta_go * self.fbeta_go.compute_loss(
            predictions, targets,
            probs_from_logits=True,
            class_weight=effective_class_weight, sample_weight=sample_weight,
            label_mask=label_mask
        )
        comps["loss_fbeta_protein"] = l_f_prot.detach()
        comps["loss_fbeta_go"] = l_f_go.detach()

        # compose
        if self.composite == "add":
            loss = primary_val + l_f_prot + l_f_go
        else:  # multiplicative (paper)
            # light stabilization to avoid collapse
            loss = primary_val * torch.clamp(l_f_prot, min=1e-6) * torch.clamp(l_f_go, min=1e-6)

        if not return_components:
            return loss
        comps["loss_total"] = loss.detach()
        return loss, comps

    def get_config(self) -> Dict[str, Any]:
        cfg = super().get_config()
        cfg.update({
            "primary": self.primary,
            "composite": self.composite,
            "lambda_ce": self.lambda_ce,
            "lambda_zlpr": self.lambda_zlpr,
            "lambda_fbeta_protein": self.lambda_fbeta_protein,
            "lambda_fbeta_go": self.lambda_fbeta_go,
            "fbeta_beta": self.fbeta_beta,
            "bce_label_smoothing": self.bce_label_smoothing,
            "has_pos_weight": self.pos_weight_buf is not None,
            "has_class_weight": self.class_weight_buf is not None,
            "ia_file": self.ia_file,
            "ia_floor": self.ia_floor,
            "zlpr_temperature": self.zlpr.temperature,
            "zlpr_margin": self.zlpr.margin,
            "eps": self.eps,
        })
        return cfg
