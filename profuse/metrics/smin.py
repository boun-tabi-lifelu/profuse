import torch
from torch import Tensor
from torchmetrics import Metric


class MultilabelSmin(Metric):
    """
    Computes Smin over thresholds.

    If IC is provided:
        RU = sum(IC * FN)
        MI = sum(IC * FP)

    If IC is None:
        RU = count(FN)
        MI = count(FP)

    S = sqrt(RU^2 + MI^2)
    """

    full_state_update = False

    def __init__(
        self,
        num_labels: int,
        ic: Tensor | None = None,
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

        if ic is not None:
            assert ic.shape[0] == num_labels, "IC must match num_labels"
            self.register_buffer("ic", ic.float())
        else:
            self.ic = None

        self.add_state("preds", default=[], dist_reduce_fx="cat")
        self.add_state("targets", default=[], dist_reduce_fx="cat")

    def update(self, preds: Tensor, targets: Tensor) -> None:
        if self.from_logits:
            preds = torch.sigmoid(preds)

        self.preds.append(preds.detach())
        self.targets.append(targets.int().detach())

    def compute(self) -> Tensor:
        preds = torch.cat(self.preds, dim=0)
        targets = torch.cat(self.targets, dim=0).bool()

        if self.ic is not None:
            ic = self.ic.to(preds.device)

        best_s = preds.new_tensor(float("inf"))

        for threshold in self.thresholds.to(preds.device):
            pred_bin = preds >= threshold

            fn = targets & ~pred_bin
            fp = ~targets & pred_bin

            if self.ic is not None:
                ru = (fn.float() * ic).sum(dim=1).mean()
                mi = (fp.float() * ic).sum(dim=1).mean()
            else:
                ru = fn.float().sum(dim=1).mean()
                mi = fp.float().sum(dim=1).mean()

            s = torch.sqrt(ru.pow(2) + mi.pow(2) + self.eps)

            best_s = torch.minimum(best_s, s)

        return best_s