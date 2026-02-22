"""Tests for loss / objective functions."""

import pytest
import torch

from profuse.models.losses.base import BaseObjective
from profuse.models.losses.classification import (
    BaseClassificationObjective,
    BinaryCrossEntropyLoss,
)


class TestBaseObjective:

    def test_from_config(self):
        """from_config should instantiate via Hydra."""
        cfg = {
            "_target_": "profuse.models.losses.classification.BinaryCrossEntropyLoss",
            "num_classes": 10,
        }
        obj = BaseObjective.from_config(cfg)
        assert isinstance(obj, BinaryCrossEntropyLoss)

    def test_forward_delegates_to_compute_loss(self):
        loss = BinaryCrossEntropyLoss(num_classes=5)
        preds = torch.randn(4, 5)
        targets = torch.zeros(4, 5)
        via_forward = loss(preds, targets)
        via_compute = loss.compute_loss(preds, targets)
        torch.testing.assert_close(via_forward, via_compute)


class TestBaseClassificationObjective:

    def test_invalid_num_classes(self):
        with pytest.raises(ValueError, match="positive"):
            BinaryCrossEntropyLoss(num_classes=0)

    def test_get_config(self):
        loss = BinaryCrossEntropyLoss(num_classes=100)
        cfg = loss.get_config()
        assert cfg["num_classes"] == 100
        assert cfg["objective_type"] == "BinaryCrossEntropyLoss"


class TestBinaryCrossEntropyLoss:

    def test_computes_scalar(self):
        loss = BinaryCrossEntropyLoss(num_classes=10)
        preds = torch.randn(4, 10)
        targets = torch.zeros(4, 10)
        result = loss(preds, targets)
        assert result.dim() == 0  # scalar

    def test_perfect_prediction_low_loss(self):
        loss = BinaryCrossEntropyLoss(num_classes=3)
        targets = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        # large positive logit where target=1, large negative where target=0
        preds = torch.tensor([[10.0, -10.0, -10.0], [-10.0, 10.0, -10.0]])
        result = loss(preds, targets)
        assert result.item() < 0.01

    def test_gradient_flow(self):
        loss = BinaryCrossEntropyLoss(num_classes=5)
        preds = torch.randn(2, 5, requires_grad=True)
        targets = torch.zeros(2, 5)
        result = loss(preds, targets)
        result.backward()
        assert preds.grad is not None
