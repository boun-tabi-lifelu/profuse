import torch
from torch import Tensor
from torchmetrics import Metric
from torchmetrics.classification import MultilabelAveragePrecision


class MultilabelFmax(Metric):
    """
    Computes Fmax over a grid of thresholds for multi-label prediction.

    y_pred: logits or probabilities, shape [N, C]
    y_true: binary labels, shape [N, C]
    """

    full_state_update = False

    def __init__(
        self,
        num_labels: int,
        thresholds: Tensor | None = None,
        from_logits: bool = True,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.num_labels = num_labels
        self.from_logits = from_logits
        self.eps = eps

        if thresholds is None:
            thresholds = torch.linspace(0.01, 0.99, 99)

        self.register_buffer("thresholds", thresholds)

        self.add_state(
            "preds",
            default=[],
            dist_reduce_fx="cat",
        )
        self.add_state(
            "targets",
            default=[],
            dist_reduce_fx="cat",
        )

    def update(self, preds: Tensor, targets: Tensor) -> None:
        if self.from_logits:
            preds = torch.sigmoid(preds)

        targets = targets.int()

        self.preds.append(preds.detach())
        self.targets.append(targets.detach())

    def compute(self) -> Tensor:
        preds = torch.cat(self.preds, dim=0)
        targets = torch.cat(self.targets, dim=0)

        best_f = preds.new_tensor(0.0)

        for threshold in self.thresholds.to(preds.device):
            pred_bin = preds >= threshold

            tp = (pred_bin & targets.bool()).sum(dim=1).float()
            fp = (pred_bin & ~targets.bool()).sum(dim=1).float()
            fn = (~pred_bin & targets.bool()).sum(dim=1).float()

            precision = tp / (tp + fp + self.eps)
            recall = tp / (tp + fn + self.eps)

            f1 = 2 * precision * recall / (precision + recall + self.eps)

            f_mean = f1.mean()

            best_f = torch.maximum(best_f, f_mean)

        return best_f