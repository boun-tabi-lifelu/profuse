"""Tests for loss / objective functions."""

import json
from types import SimpleNamespace

import pytest
import torch

from profuse.models.losses.base import BaseObjective
from profuse.models.losses.classification import (
    BaseClassificationObjective,
    AsymmetricLoss,
    BCEWithLogitsPerClassPosWeightLoss,
    BinaryCrossEntropyLoss,
)
from profuse.models.losses.interlabelgo import InterLabelCompositeLoss
from profuse.models.losses.fbeta import SoftFBetaLoss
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


class TestSoftFBetaLoss:

    def test_standalone_fbeta_returns_components_through_module_call(self):
        loss = SoftFBetaLoss(num_classes=3, mode="protein", beta=1.0)
        preds = torch.tensor([[4.0, -4.0, 4.0]])
        targets = torch.tensor([[1.0, 0.0, 1.0]])

        result, components = loss(preds, targets, return_components=True)

        assert result.dim() == 0
        assert set(components) == {"fbeta", "loss_fbeta"}
        assert components["fbeta"] > 0.9

    def test_go_mode_computes_one_fbeta_per_class_before_reduction(self):
        loss = SoftFBetaLoss(num_classes=2, mode="go")
        preds = torch.tensor([[4.0, -4.0], [4.0, 4.0]])
        targets = torch.tensor([[1.0, 0.0], [1.0, 1.0]])

        result = loss(preds, targets)

        assert result.dim() == 0
        assert result < 0.1

class TestDatasetPosWeightInitialization:

    @staticmethod
    def records():
        return [
            SimpleNamespace(labels=[1, 0, 1]),
            SimpleNamespace(labels=[0, 0, 1]),
            SimpleNamespace(labels=[0, 1, 1]),
            SimpleNamespace(labels=[0, 0, 0]),
        ]

    def test_bce_initializes_registered_buffer_from_training_records(self):
        loss = BCEWithLogitsPerClassPosWeightLoss(num_classes=3)

        assert loss.initialize_from_training_records(self.records()) is True
        assert loss.pos_weight is not None
        assert loss.pos_weight.shape == (3,)
        assert "pos_weight" in dict(loss.named_buffers())

    def test_explicit_bce_weights_are_not_overwritten(self):
        explicit = torch.tensor([1.0, 2.0, 3.0])
        loss = BCEWithLogitsPerClassPosWeightLoss(
            num_classes=3,
            pos_weight=explicit,
        )

        assert loss.initialize_from_training_records(self.records()) is False
        torch.testing.assert_close(loss.pos_weight, explicit)

    def test_interlabel_bce_initializes_but_zlpr_does_not(self):
        bce = InterLabelCompositeLoss(num_classes=3, primary="bce")
        zlpr = InterLabelCompositeLoss(num_classes=3, primary="zlpr")

        assert bce.initialize_from_training_records(self.records()) is True
        assert bce.pos_weight_buf is not None
        assert zlpr.initialize_from_training_records(self.records()) is False
        assert zlpr.pos_weight_buf is None

    def test_missing_labels_preserves_fallback(self):
        loss = BCEWithLogitsPerClassPosWeightLoss(num_classes=3)

        assert loss.initialize_from_training_records(
            [SimpleNamespace(labels=None)]
        ) is False
        assert loss.pos_weight is None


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
