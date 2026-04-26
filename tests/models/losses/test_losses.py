"""Tests for loss / objective functions."""

import json

import pytest
import torch

from profuse.models.losses.base import BaseObjective
from profuse.models.losses.classification import (
    AsymmetricLoss,
    BaseClassificationObjective,
    BinaryCrossEntropyLoss,
)
from profuse.models.losses.interlabelgo import InterLabelCompositeLoss
from profuse.models.losses.zlpr import ZLPRLoss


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


class TestAsymmetricLoss:

    def test_computes_scalar(self):
        loss = AsymmetricLoss(num_classes=5)
        preds = torch.randn(3, 5)
        targets = torch.zeros(3, 5)
        result = loss(preds, targets)
        assert result.dim() == 0

    def test_perfect_prediction_low_loss(self):
        loss = AsymmetricLoss(num_classes=3)
        targets = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        preds = torch.tensor([[10.0, -10.0, -10.0], [-10.0, 10.0, -10.0]])
        result = loss(preds, targets)
        assert result.item() < 0.01

    def test_gradient_flow(self):
        loss = AsymmetricLoss(num_classes=5)
        preds = torch.randn(2, 5, requires_grad=True)
        targets = torch.zeros(2, 5)
        result = loss(preds, targets)
        result.backward()
        assert preds.grad is not None


class TestZLPRLoss:

    def test_pairwise_component_is_active(self):
        loss = ZLPRLoss(num_classes=3, margin=0.5)
        preds = torch.tensor([[0.2, -0.1, 0.4]])
        targets = torch.tensor([[1.0, 0.0, 1.0]])

        result, comps = loss(preds, targets, return_components=True)

        assert result.dim() == 0
        assert comps["zlpr_pr"].item() > 0.0

    def test_better_ranking_has_lower_loss(self):
        loss = ZLPRLoss(num_classes=4)
        targets = torch.tensor([[1.0, 0.0, 1.0, 0.0]])
        good = torch.tensor([[4.0, -2.0, 3.0, -3.0]])
        bad = torch.tensor([[-2.0, 4.0, -3.0, 3.0]])

        assert loss(good, targets) < loss(bad, targets)


class TestInterLabelCompositeLoss:

    def test_from_config(self):
        cfg = {
            "_target_": "profuse.models.losses.interlabelgo.InterLabelCompositeLoss",
            "num_classes": 4,
            "primary": "zlpr",
            "composite": "mul",
        }
        obj = BaseObjective.from_config(cfg)
        assert isinstance(obj, InterLabelCompositeLoss)

    def test_computes_scalar(self):
        loss = InterLabelCompositeLoss(num_classes=4, primary="zlpr", composite="mul")
        preds = torch.randn(3, 4)
        targets = torch.tensor(
            [[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]]
        )
        result = loss(preds, targets)
        assert result.dim() == 0

    def test_loads_class_weight_from_ia_file(self, tmp_path):
        label_map_path = tmp_path / "go_terms_to_ids.json"
        ia_path = tmp_path / "IA.txt"

        label_map_path.write_text(json.dumps({
            "GO:0000001": 0,
            "GO:0000002": 1,
            "GO:0000003": 2,
        }))
        ia_path.write_text("GO:0000001\t1.5\nGO:0000003\t0.25\n")

        loss = InterLabelCompositeLoss(
            num_classes=3,
            primary="zlpr",
            composite="mul",
            label2id=str(label_map_path),
            ia_file=str(ia_path),
        )

        assert loss.class_weight_buf is not None
        torch.testing.assert_close(
            loss.class_weight_buf,
            torch.tensor([1.5, 1.0e-16, 0.25], dtype=torch.float32),
            atol=1e-6,
            rtol=0.0,
        )
