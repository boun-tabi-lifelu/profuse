"""
Tests for ensemble combiners and weight resolvers.
"""

import numpy as np
import pytest
import torch
from profuse.models.ensemble.base import (
    WeightedSumCombiner,
    AlphaWeightResolver,
    PrimaryFallbackWeightResolver,
    MetaLearnerCombiner,
)


# ============================================================
# WeightedSumCombiner Tests (preserved from original)
# ============================================================


class TestWeightedSumCombiner:
    """Test suite for WeightedSumCombiner class."""

    def test_single_member_identity(self):
        """Single member with weight=1.0 should return input unchanged."""
        combiner = WeightedSumCombiner(normalize_weights=True)

        scores = [torch.tensor([[0.1, 0.9, 0.5]])]  # [1 batch, 3 labels]
        weights = [1.0]

        result = combiner(scores, weights)

        torch.testing.assert_close(result, scores[0])

    def test_identical_members(self):
        """Two identical members with equal weights should produce identical output."""
        combiner = WeightedSumCombiner(normalize_weights=True)

        scores_a = torch.tensor([[0.1, 0.9, 0.5]])
        scores = [scores_a, scores_a.clone()]  # Two identical members
        weights = [1.0, 1.0]

        result = combiner(scores, weights)

        # Average of two identical tensors should be the same tensor
        torch.testing.assert_close(result, scores_a)

    def test_weighted_sum_correctness(self):
        """Verify correct weighted combination calculation."""
        combiner = WeightedSumCombiner(normalize_weights=True)

        scores = [
            torch.tensor([[1.0, 0.0]]),  # Member 1: strong on label 0
            torch.tensor([[0.0, 1.0]]),  # Member 2: strong on label 1
        ]
        weights = [0.7, 0.3]  # 70% member1, 30% member2

        result = combiner(scores, weights)

        expected = torch.tensor([[0.7, 0.3]])
        torch.testing.assert_close(result, expected)

    def test_weighted_sum_no_normalization(self):
        """Verify weights are not normalized when normalize_weights=False."""
        combiner = WeightedSumCombiner(normalize_weights=False)

        scores = [
            torch.tensor([[1.0, 0.0]]),
            torch.tensor([[0.0, 1.0]]),
        ]
        weights = [2.0, 1.0]  # Non-normalized weights

        result = combiner(scores, weights)

        # With normalize_weights=False: result = 2*[1,0] + 1*[0,1] = [2,1]
        expected = torch.tensor([[2.0, 1.0]])
        torch.testing.assert_close(result, expected)

    def test_three_members_weighted_combination(self):
        """Test weighted combination with three members."""
        combiner = WeightedSumCombiner(normalize_weights=True)

        scores = [
            torch.tensor([[0.9, 0.1, 0.0]]),  # Strong on label 0
            torch.tensor([[0.0, 0.9, 0.1]]),  # Strong on label 1
            torch.tensor([[0.1, 0.0, 0.9]]),  # Strong on label 2
        ]
        weights = [0.5, 0.3, 0.2]  # Different weights

        result = combiner(scores, weights)

        # Manual calculation:
        # Label 0: 0.5*0.9 + 0.3*0.0 + 0.2*0.1 = 0.45 + 0 + 0.02 = 0.47
        # Label 1: 0.5*0.1 + 0.3*0.9 + 0.2*0.0 = 0.05 + 0.27 + 0 = 0.32
        # Label 2: 0.5*0.0 + 0.3*0.1 + 0.2*0.9 = 0 + 0.03 + 0.18 = 0.21
        expected = torch.tensor([[0.47, 0.32, 0.21]])
        torch.testing.assert_close(result, expected, atol=1e-6, rtol=1e-5)

    def test_batch_size_preservation(self):
        """Verify batch size is preserved in output."""
        combiner = WeightedSumCombiner()

        batch_size = 5
        num_labels = 10
        scores = [torch.rand(batch_size, num_labels) for _ in range(3)]
        weights = [1.0, 1.0, 1.0]

        result = combiner(scores, weights)

        assert result.shape == (batch_size, num_labels)

    def test_output_dtype(self):
        """Verify output dtype is float32."""
        combiner = WeightedSumCombiner()

        scores = [torch.rand(2, 5) for _ in range(2)]
        weights = [1.0, 1.0]

        result = combiner(scores, weights)

        assert result.dtype == torch.float32

    def test_nan_safety_zero_scores(self):
        """Verify no NaN in output even with all-zero scores."""
        combiner = WeightedSumCombiner()

        scores = [torch.zeros(1, 5) for _ in range(2)]
        weights = [1.0, 1.0]

        result = combiner(scores, weights)

        assert not torch.isnan(result).any()
        torch.testing.assert_close(result, torch.zeros(1, 5))

    def test_equal_weights_averaging(self):
        """Verify equal weights produce averaging behavior."""
        combiner = WeightedSumCombiner(normalize_weights=True)

        scores = [
            torch.tensor([[0.8, 0.2]]),
            torch.tensor([[0.4, 0.6]]),
        ]
        weights = [1.0, 1.0]  # Equal weights

        result = combiner(scores, weights)

        # Should be average: (0.8+0.4)/2=0.6, (0.2+0.6)/2=0.4
        expected = torch.tensor([[0.6, 0.4]])
        torch.testing.assert_close(result, expected)

    def test_zero_weight_member_ignored(self):
        """Verify members with zero weight are effectively ignored."""
        combiner = WeightedSumCombiner(normalize_weights=True)

        scores = [
            torch.tensor([[1.0, 0.0]]),
            torch.tensor([[0.0, 1.0]]),  # This should be ignored
        ]
        weights = [1.0, 0.0]  # Second member has zero weight

        result = combiner(scores, weights)

        # Should only use first member
        torch.testing.assert_close(result, scores[0])

    def test_mismatched_shapes_error(self):
        """Verify error when score tensors have mismatched shapes."""
        combiner = WeightedSumCombiner()

        scores = [
            torch.tensor([[0.1, 0.9]]),      # 2 labels
            torch.tensor([[0.5, 0.3, 0.2]]),  # 3 labels - mismatch!
        ]
        weights = [1.0, 1.0]

        with pytest.raises(RuntimeError):  # PyTorch will raise RuntimeError for size mismatch
            combiner(scores, weights)

    def test_missing_score_counts_as_zero(self):
        """A label a member did not score contributes 0 to the mean (DeepGOPlus semantics)."""
        combiner = WeightedSumCombiner(normalize_weights=True)
        scores = [
            torch.tensor([[0.8, 0.0]]),  # Model A: no score for label 1
            torch.tensor([[0.0, 0.9]]),  # Model B: no score for label 0
        ]

        result = combiner(scores, [1.0, 1.0])

        torch.testing.assert_close(result, torch.tensor([[0.4, 0.45]]))

    def test_device_consistency(self):
        """Verify output is on same device as input."""
        combiner = WeightedSumCombiner()

        device = torch.device("cpu")
        scores = [torch.rand(1, 3, device=device) for _ in range(2)]
        weights = [1.0, 1.0]

        result = combiner(scores, weights)

        assert result.device == device

    def test_large_batch_performance(self):
        """Verify combiner works with large batches."""
        combiner = WeightedSumCombiner()

        batch_size = 1000
        num_labels = 500
        scores = [torch.rand(batch_size, num_labels) for _ in range(5)]
        weights = [0.2, 0.2, 0.2, 0.2, 0.2]

        result = combiner(scores, weights)

        assert result.shape == (batch_size, num_labels)
        assert not torch.isnan(result).any()


# ============================================================
# AlphaWeightResolver Tests
# ============================================================


class TestAlphaWeightResolver:
    """Test suite for AlphaWeightResolver."""

    def test_alpha_lookup(self):
        """Weights are looked up by member name."""
        resolver = AlphaWeightResolver(alpha_map={"diamond": 0.6, "cnn": 0.4})
        scores = [torch.rand(2, 3) for _ in range(2)]
        w = resolver.resolve(["diamond", "cnn"], [1.0, 1.0], scores)
        torch.testing.assert_close(w, torch.tensor([0.6, 0.4]))

    def test_fallback_to_base_weight(self):
        """Members not in alpha_map fall back to their base weight."""
        resolver = AlphaWeightResolver(alpha_map={"diamond": 0.6})
        scores = [torch.rand(2, 3) for _ in range(2)]
        w = resolver.resolve(["diamond", "unknown_model"], [1.0, 0.5], scores)
        torch.testing.assert_close(w, torch.tensor([0.6, 0.5]))

    def test_empty_alpha_map_raises(self):
        """Empty alpha_map should raise ValueError."""
        with pytest.raises(ValueError, match="alpha_map must be a non-empty dict"):
            AlphaWeightResolver(alpha_map={})

    def test_with_weighted_sum_combiner(self):
        """End-to-end: AlphaWeightResolver + WeightedSumCombiner."""
        resolver = AlphaWeightResolver(alpha_map={"diamond": 0.6, "protein_cnn": 0.4})
        combiner = WeightedSumCombiner(
            normalize_weights=False,
            weight_resolver=resolver,
        )

        scores = [
            torch.tensor([[1.0, 0.0]]),  # diamond
            torch.tensor([[0.0, 1.0]]),  # protein_cnn
        ]
        weights = [1.0, 1.0]  # base weights (overridden by alpha_map)
        names = ["diamond", "protein_cnn"]

        result = combiner(scores, weights, member_names=names)
        expected = torch.tensor([[0.6, 0.4]])
        torch.testing.assert_close(result, expected)


# ============================================================
# PrimaryFallbackWeightResolver Tests
# ============================================================


class TestPrimaryFallbackWeightResolver:
    """Test suite for PrimaryFallbackWeightResolver."""

    def test_primary_present_silences_secondaries(self):
        resolver = PrimaryFallbackWeightResolver(primary_name="diamond", presence_eps=0.01)
        scores = [
            torch.tensor([[0.2, 0.0], [0.0, 0.0]]),  # diamond: present for protein 0
            torch.tensor([[0.9, 0.9], [0.9, 0.9]]),  # cnn
        ]
        weights = [1.0, 1.0]
        names = ["diamond", "cnn"]

        w = resolver.resolve(names, weights, scores)  # [M,B,1]
        # protein 0: secondary weight should be 0
        assert w[1, 0, 0].item() == 0.0
        # protein 1: primary absent, secondary weight stays
        assert w[1, 1, 0].item() == 1.0

    def test_silences_every_secondary_for_every_active_protein(self):
        # Two secondaries, primary active on proteins 0 and 2: all four
        # (secondary, protein) cells must be zeroed, not two paired ones.
        resolver = PrimaryFallbackWeightResolver(primary_name="diamond", presence_eps=0.01)
        diamond = torch.tensor([[0.9, 0.0], [0.0, 0.0], [0.5, 0.0]])
        cnn_a = torch.full((3, 2), 0.3)
        cnn_b = torch.full((3, 2), 0.6)

        w = resolver.resolve(["cnn_a", "diamond", "cnn_b"], [1.0, 2.0, 3.0], [cnn_a, diamond, cnn_b])

        torch.testing.assert_close(
            w[:, :, 0],
            torch.tensor([[0.0, 1.0, 0.0], [2.0, 2.0, 2.0], [0.0, 3.0, 0.0]]),
        )

    def test_secondaries_and_active_proteins_of_different_counts(self):
        resolver = PrimaryFallbackWeightResolver(primary_name="diamond", presence_eps=0.01)
        diamond = torch.tensor([[0.9], [0.8], [0.7]])  # active on all three proteins
        others = [torch.ones(3, 1), torch.ones(3, 1)]

        w = resolver.resolve(["diamond", "a", "b"], [1.0, 1.0, 1.0], [diamond, *others])

        torch.testing.assert_close(w[:, :, 0], torch.tensor([[1.0] * 3, [0.0] * 3, [0.0] * 3]))

    def test_missing_primary_raises(self):
        resolver = PrimaryFallbackWeightResolver(primary_name="diamond")
        scores = [torch.zeros(1, 2)]
        with pytest.raises(ValueError, match="primary 'diamond' not in members"):
            resolver.resolve(["cnn"], [1.0], scores)


# ============================================================
# Labelwise Resolver Weight Tests
# ============================================================


class _LabelwiseResolver:
    def __init__(self, weights):
        self.weights = weights

    def resolve(self, member_names, base_weights, member_scores):
        return self.weights


class TestLabelwiseResolverWeights:
    """Test labelwise resolver weights support in WeightedSumCombiner."""

    def test_labelwise_weights_broadcast(self):
        weights = torch.tensor([
            [0.8, 0.2],
            [0.2, 0.8],
        ])
        resolver = _LabelwiseResolver(weights)
        combiner = WeightedSumCombiner(normalize_weights=False, weight_resolver=resolver)

        scores = [
            torch.tensor([[1.0, 0.0]]),
            torch.tensor([[0.0, 1.0]]),
        ]
        result = combiner(scores, [1.0, 1.0], member_names=["m1", "m2"])

        expected = torch.tensor([[0.8, 0.8]])
        torch.testing.assert_close(result, expected)

    def test_labelwise_weights_invalid_shape(self):
        weights = torch.ones(2, 3)  # L mismatch
        resolver = _LabelwiseResolver(weights)
        combiner = WeightedSumCombiner(normalize_weights=False, weight_resolver=resolver)
        scores = [
            torch.tensor([[1.0, 0.0]]),
            torch.tensor([[0.0, 1.0]]),
        ]
        with pytest.raises(ValueError, match="labelwise weights"):
            combiner(scores, [1.0, 1.0], member_names=["m1", "m2"])


# ============================================================
# Scenario Tests
# ============================================================


class TestScenarios:
    """Test the recommended scenario configurations from the docs."""

    def test_expert_voting_weighted_sum(self):
        """Expert Voting: WeightedSumCombiner with normalize_weights=True."""
        combiner = WeightedSumCombiner(normalize_weights=True)
        # 3 versions of same model
        scores = [
            torch.tensor([[0.7, 0.3]]),
            torch.tensor([[0.8, 0.2]]),
            torch.tensor([[0.6, 0.4]]),
        ]
        weights = [1.0, 1.0, 1.0]

        result = combiner(scores, weights)
        # Should be average
        expected = torch.tensor([[(0.7 + 0.8 + 0.6) / 3, (0.3 + 0.2 + 0.4) / 3]])
        torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-5)

    def test_alpha_weighting_protein_cnn(self):
        """Alpha-Weighting: AlphaWeightResolver for protein-CNN trade-off."""
        resolver = AlphaWeightResolver(alpha_map={"diamond": 0.6, "cnn": 0.4})
        combiner = WeightedSumCombiner(
            normalize_weights=False,
            weight_resolver=resolver,
        )

        scores = [
            torch.tensor([[0.8, 0.2]]),  # diamond
            torch.tensor([[0.3, 0.9]]),  # cnn
        ]
        weights = [1.0, 1.0]
        names = ["diamond", "cnn"]

        result = combiner(scores, weights, member_names=names)
        # 0.6*[0.8,0.2] + 0.4*[0.3,0.9] = [0.48+0.12, 0.12+0.36] = [0.6, 0.48]
        expected = torch.tensor([[0.6, 0.48]])
        torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-5)


class _TensorResolver:
    def __init__(self, weights):
        self.weights = weights

    def resolve(self, member_names, base_weights, member_scores):
        return self.weights


class _RecordingEstimator:
    def fit(self, x, y):
        self.fit_x = x
        self.fit_y = y
        return self

    def predict_proba(self, x):
        self.predict_x = x
        return np.array([[0.25, 0.75], [0.80, 0.20]])


class _ListProbaEstimator:
    classes_ = [np.array([0, 1]), np.array([0, 1])]

    def predict_proba(self, x):
        return [
            np.array([[0.9, 0.1], [0.2, 0.8]]),
            np.array([[0.4, 0.6], [0.7, 0.3]]),
        ]


class _SingleClassListProbaEstimator:
    classes_ = [np.array([0]), np.array([1])]

    def predict_proba(self, x):
        return [
            np.ones((2, 1)),
            np.ones((2, 1)),
        ]


class _PredictOnlyEstimator:
    def predict(self, x):
        return np.array([[0.0, 1.0], [1.0, 0.0]])


class TestAdditionalCombinerRobustness:
    def test_primary_fallback_with_several_primaries(self):
        # Proteins 1 and 2 have a hit from one of the two primaries: the other members
        # are silenced there; protein 0 keeps every member.
        resolver = PrimaryFallbackWeightResolver(["diamond", "mmseqs"], presence_eps=0.01)
        diamond = torch.tensor([[0.0], [0.9], [0.0]])
        mmseqs = torch.tensor([[0.0], [0.0], [0.8]])
        a, b = torch.ones(3, 1), torch.ones(3, 1)

        w = resolver.resolve(["a", "diamond", "b", "mmseqs"], [1.0, 1.0, 1.0, 1.0], [a, diamond, b, mmseqs])

        torch.testing.assert_close(
            w[:, :, 0],
            torch.tensor([[1.0, 0.0, 0.0], [1.0, 1.0, 1.0], [1.0, 0.0, 0.0], [1.0, 1.0, 1.0]]),
        )

    def test_primary_fallback_gates_weighted_mean(self):
        combiner = WeightedSumCombiner(
            normalize_weights=True,
            weight_resolver=PrimaryFallbackWeightResolver("diamond", presence_eps=0.01),
        )
        diamond = torch.tensor([[0.2, 0.0], [0.0, 0.0]])
        neural = torch.tensor([[0.9, 0.9], [0.4, 0.6]])

        result = combiner([diamond, neural], [1.0, 1.0], member_names=["diamond", "neural"])

        # protein 0: diamond alone; protein 1: mean of both (diamond scores are 0)
        torch.testing.assert_close(result, torch.tensor([[0.2, 0.0], [0.2, 0.3]]))

    def test_member_batch_label_weight_tensor_is_applied_elementwise(self):
        weights = torch.tensor([
            [[1.0, 0.1], [2.0, 0.2]],
            [[0.5, 2.0], [1.5, 3.0]],
        ])
        combiner = WeightedSumCombiner(
            normalize_weights=False,
            weight_resolver=_TensorResolver(weights),
        )
        scores = [
            torch.tensor([[1.0, 1.0], [2.0, 2.0]]),
            torch.tensor([[4.0, 4.0], [8.0, 8.0]]),
        ]

        result = combiner(scores, [1.0, 1.0], member_names=["m1", "m2"])

        expected = torch.tensor([[3.0, 8.1], [16.0, 24.4]])
        torch.testing.assert_close(result, expected)


class TestMetaLearnerCombiner:
    def test_fit_concatenates_member_scores_and_returns_self(self):
        estimator = _RecordingEstimator()
        combiner = MetaLearnerCombiner(meta_estimator=estimator)
        member_scores = [
            torch.tensor([[0.1, 0.2], [0.3, 0.4]]),
            torch.tensor([[0.5, 0.6], [0.7, 0.8]]),
        ]
        labels = torch.tensor([[0, 1], [1, 0]])

        returned = combiner.fit(member_scores, labels)

        assert returned is combiner
        np.testing.assert_allclose(
            estimator.fit_x,
            np.array([[0.1, 0.2, 0.5, 0.6], [0.3, 0.4, 0.7, 0.8]], dtype=np.float32),
        )
        np.testing.assert_array_equal(estimator.fit_y, np.array([[0, 1], [1, 0]]))

    def test_forward_handles_binary_predict_proba_for_single_label(self):
        estimator = _RecordingEstimator()
        combiner = MetaLearnerCombiner(meta_estimator=estimator)
        member_scores = [torch.tensor([[0.1], [0.3]]), torch.tensor([[0.5], [0.7]])]

        result = combiner(member_scores, [1.0, 1.0])

        torch.testing.assert_close(result, torch.tensor([[0.75], [0.20]]))
        np.testing.assert_allclose(estimator.predict_x, np.array([[0.1, 0.5], [0.3, 0.7]], dtype=np.float32))

    def test_forward_handles_multilabel_predict_proba_list(self):
        combiner = MetaLearnerCombiner(meta_estimator=_ListProbaEstimator())
        member_scores = [torch.zeros(2, 2), torch.ones(2, 2)]

        result = combiner(member_scores, [1.0, 1.0])

        torch.testing.assert_close(result, torch.tensor([[0.1, 0.6], [0.8, 0.3]]))

    def test_forward_handles_single_class_multilabel_outputs(self):
        combiner = MetaLearnerCombiner(meta_estimator=_SingleClassListProbaEstimator())
        member_scores = [torch.zeros(2, 2), torch.ones(2, 2)]

        result = combiner(member_scores, [1.0, 1.0])

        torch.testing.assert_close(result, torch.tensor([[0.0, 1.0], [0.0, 1.0]]))

    def test_forward_falls_back_to_predict_when_predict_proba_missing(self):
        combiner = MetaLearnerCombiner(meta_estimator=_PredictOnlyEstimator())
        member_scores = [torch.zeros(2, 2), torch.ones(2, 2)]

        result = combiner(member_scores, [1.0, 1.0])

        torch.testing.assert_close(result, torch.tensor([[0.0, 1.0], [1.0, 0.0]]))

    def test_fit_requires_estimator(self):
        combiner = MetaLearnerCombiner()

        with pytest.raises(ValueError, match="requires a meta_estimator"):
            combiner.fit([torch.zeros(1, 1)], torch.zeros(1, 1))

    def test_forward_rejects_mismatched_member_score_shapes(self):
        combiner = MetaLearnerCombiner(meta_estimator=_PredictOnlyEstimator())

        with pytest.raises(ValueError, match="member_scores\[1\] shape"):
            combiner([torch.zeros(1, 2), torch.zeros(1, 3)], [1.0, 1.0])


# ============================================================
# AlphaWeightResolver: per-aspect weights
# ============================================================


class TestAlphaWeightResolverPerAspect:
    ALPHAS = {"diamond": {"MFO": 0.55, "BPO": 0.59, "CCO": 0.46},
              "cnn": {"MFO": 0.45, "BPO": 0.41, "CCO": 0.54}}
    ASPECTS = {"GO:F": "MFO", "GO:P": "BPO", "GO:C": "CCO"}

    def _scores(self, L):
        return [torch.zeros(2, L), torch.zeros(2, L), torch.zeros(2, L)]

    def test_labelwise_weights_follow_each_label_aspect(self):
        resolver = AlphaWeightResolver(self.ALPHAS, label_aspects=self.ASPECTS)
        w = resolver.resolve(["diamond", "cnn", "other"], [1.0, 1.0, 0.3], self._scores(3),
                             label_ids=["GO:C", "GO:F", "GO:P"])
        torch.testing.assert_close(w, torch.tensor([
            [0.46, 0.55, 0.59],
            [0.54, 0.45, 0.41],
            [0.3, 0.3, 0.3],        # member not in alpha_map keeps its base weight
        ]))

    def test_unknown_label_uses_default_aspect_else_base_weight(self):
        with_default = AlphaWeightResolver(self.ALPHAS, label_aspects=self.ASPECTS, default_aspect="BPO")
        w = with_default.resolve(["diamond", "cnn"], [1.0, 1.0], self._scores(2)[:2],
                                 label_ids=["GO:F", "GO:unknown"])
        torch.testing.assert_close(w, torch.tensor([[0.55, 0.59], [0.45, 0.41]]))

        no_default = AlphaWeightResolver(self.ALPHAS, label_aspects=self.ASPECTS)
        w = no_default.resolve(["diamond", "cnn"], [1.0, 2.0], self._scores(1)[:2],
                               label_ids=["GO:unknown"])
        torch.testing.assert_close(w, torch.tensor([[1.0], [2.0]]))

    def test_without_label_ids_uses_default_aspect_scalars(self):
        resolver = AlphaWeightResolver(self.ALPHAS, default_aspect="CCO")
        w = resolver.resolve(["diamond", "cnn"], [1.0, 1.0], self._scores(4)[:2])
        torch.testing.assert_close(w, torch.tensor([0.46, 0.54]))

    def test_scalar_alpha_map_ignores_label_ids(self):
        resolver = AlphaWeightResolver({"diamond": 0.6, "cnn": 0.4})
        w = resolver.resolve(["diamond", "cnn"], [1.0, 1.0], self._scores(2)[:2], label_ids=["GO:F", "GO:P"])
        torch.testing.assert_close(w, torch.tensor([0.6, 0.4]))

    def test_aspects_from_go_obo(self, tmp_path):
        obo = tmp_path / "mini.obo"
        obo.write_text(
            "format-version: 1.2\n\n"
            "[Term]\nid: GO:0003674\nname: molecular_function\nnamespace: molecular_function\n\n"
            "[Term]\nid: GO:0008150\nname: biological_process\nnamespace: biological_process\n\n"
            "[Term]\nid: GO:0005575\nname: cellular_component\nnamespace: cellular_component\n\n"
            "[Term]\nid: GO:0000001\nname: child\nnamespace: biological_process\n"
            "alt_id: GO:0000009\nis_a: GO:0008150 ! biological_process\n"
        )
        resolver = AlphaWeightResolver(self.ALPHAS, go_obo=str(obo))
        w = resolver.resolve(["diamond", "cnn"], [1.0, 1.0], self._scores(4)[:2],
                             label_ids=["GO:0003674", "GO:0000001", "GO:0000009", "GO:0005575"])
        torch.testing.assert_close(w[0], torch.tensor([0.55, 0.59, 0.59, 0.46]))

    def test_weighted_sum_applies_labelwise_alphas(self):
        combiner = WeightedSumCombiner(
            normalize_weights=False,
            weight_resolver=AlphaWeightResolver(self.ALPHAS, label_aspects=self.ASPECTS),
        )
        diamond = torch.tensor([[1.0, 0.0]])
        cnn = torch.tensor([[0.0, 1.0]])
        out = combiner([diamond, cnn], [1.0, 1.0], member_names=["diamond", "cnn"],
                       label_ids=["GO:F", "GO:C"])
        torch.testing.assert_close(out, torch.tensor([[0.55, 0.54]]))


def test_old_three_argument_resolver_still_works_with_label_ids():
    class OldResolver:
        def resolve(self, member_names, base_weights, member_scores):
            return torch.tensor([0.25, 0.75])

    combiner = WeightedSumCombiner(normalize_weights=False, weight_resolver=OldResolver())
    out = combiner([torch.ones(1, 2), torch.zeros(1, 2)], [1.0, 1.0],
                   member_names=["a", "b"], label_ids=["GO:1", "GO:2"])
    torch.testing.assert_close(out, torch.full((1, 2), 0.25))
