"""
Unit tests for evaluation schema dataclasses.

Tests the schema definitions in profuse.evaluation.schema:
- Prediction
- GroundTruth  
- ThresholdMetrics
- NamespaceEvaluation
- EvaluationResults
"""

import pytest
import numpy as np
from dataclasses import fields

from profuse.evaluation.schema import (
    Prediction, 
    GroundTruth, 
    ThresholdMetrics, 
    NamespaceEvaluation, 
    EvaluationResults
)


class TestPrediction:
    """Test Prediction dataclass."""
    
    def test_prediction_basic_creation(self):
        """Test basic Prediction creation with required fields."""
        ids = {"P12345": 0, "P67890": 1}
        matrix = np.array([[0.95, 0.3], [0.2, 0.87]], dtype=float)
        
        pred = Prediction(ids=ids, matrix=matrix)
        
        assert pred.ids == ids
        assert np.array_equal(pred.matrix, matrix)
        assert pred.propagated_matrix is None
        assert pred.namespace is None
        assert pred.idx_topo == {}

    def test_prediction_with_all_fields(self):
        """Test Prediction creation with all fields provided."""
        ids = {"P12345": 0, "P67890": 1}
        matrix = np.array([[0.95, 0.3], [0.2, 0.87]], dtype=float)
        propagated_matrix = np.array([[0.95, 0.3], [0.2, 0.87]], dtype=float)
        namespace = "MFO"
        idx_topo = {"GO:0003674": 0, "GO:0008150": 1}
        
        pred = Prediction(
            ids=ids,
            matrix=matrix, 
            propagated_matrix=propagated_matrix,
            namespace=namespace,
            idx_topo=idx_topo
        )
        
        assert pred.ids == ids
        assert np.array_equal(pred.matrix, matrix)
        assert np.array_equal(pred.propagated_matrix, propagated_matrix)
        assert pred.namespace == namespace
        assert pred.idx_topo == idx_topo

    def test_prediction_matrix_shapes(self):
        """Test Prediction with different matrix shapes."""
        # Single protein, single term
        ids = {"P12345": 0}
        matrix = np.array([[0.95]], dtype=float)
        
        pred = Prediction(ids=ids, matrix=matrix)
        assert pred.matrix.shape == (1, 1)
        
        # Multiple proteins, multiple terms
        ids = {"P12345": 0, "P67890": 1, "P99999": 2}
        matrix = np.array([[0.95, 0.3, 0.1], [0.2, 0.87, 0.5], [0.6, 0.4, 0.9]], dtype=float)
        
        pred = Prediction(ids=ids, matrix=matrix)
        assert pred.matrix.shape == (3, 3)

    def test_prediction_dataclass_properties(self):
        """Test that Prediction has correct dataclass properties."""
        pred_fields = {f.name: f for f in fields(Prediction)}
        
        assert "ids" in pred_fields
        assert "matrix" in pred_fields  
        assert "propagated_matrix" in pred_fields
        assert "namespace" in pred_fields
        assert "idx_topo" in pred_fields
        
        # Check defaults
        assert pred_fields["propagated_matrix"].default is None
        assert pred_fields["namespace"].default is None
        assert pred_fields["idx_topo"].default_factory is not None


class TestGroundTruth:
    """Test GroundTruth dataclass."""
    
    def test_ground_truth_basic_creation(self):
        """Test basic GroundTruth creation with required fields."""
        ids = {"P12345": 0, "P67890": 1}
        matrix = np.array([[True, False], [False, True]], dtype=bool)
        
        gt = GroundTruth(ids=ids, matrix=matrix)
        
        assert gt.ids == ids
        assert np.array_equal(gt.matrix, matrix)
        assert gt.propagated_matrix is None
        assert gt.namespace is None
        assert gt.idx_topo == {}

    def test_ground_truth_with_all_fields(self):
        """Test GroundTruth creation with all fields provided."""
        ids = {"P12345": 0, "P67890": 1}
        matrix = np.array([[True, False], [False, True]], dtype=bool)
        propagated_matrix = np.array([[True, True], [False, True]], dtype=bool)
        namespace = "BPO"
        idx_topo = {"GO:0008150": 0, "GO:0006810": 1}
        
        gt = GroundTruth(
            ids=ids,
            matrix=matrix,
            propagated_matrix=propagated_matrix,
            namespace=namespace,
            idx_topo=idx_topo
        )
        
        assert gt.ids == ids
        assert np.array_equal(gt.matrix, matrix)
        assert np.array_equal(gt.propagated_matrix, propagated_matrix)
        assert gt.namespace == namespace
        assert gt.idx_topo == idx_topo

    def test_ground_truth_boolean_matrix(self):
        """Test that GroundTruth correctly handles boolean matrices."""
        ids = {"P12345": 0}
        matrix = np.array([[True, False, True]], dtype=bool)
        
        gt = GroundTruth(ids=ids, matrix=matrix)
        
        assert gt.matrix.dtype == bool
        assert gt.matrix[0, 0] == True
        assert gt.matrix[0, 1] == False
        assert gt.matrix[0, 2] == True

    def test_ground_truth_dataclass_properties(self):
        """Test that GroundTruth has correct dataclass properties."""
        gt_fields = {f.name: f for f in fields(GroundTruth)}
        
        assert "ids" in gt_fields
        assert "matrix" in gt_fields
        assert "propagated_matrix" in gt_fields
        assert "namespace" in gt_fields
        assert "idx_topo" in gt_fields


class TestThresholdMetrics:
    """Test ThresholdMetrics dataclass."""
    
    def test_threshold_metrics_basic_creation(self):
        """Test basic ThresholdMetrics creation with only tau."""
        tau = 0.5
        
        metrics = ThresholdMetrics(tau=tau)
        
        assert metrics.tau == tau
        assert metrics.pr is None
        assert metrics.rc is None
        assert metrics.f is None
        assert metrics.s is None

    def test_threshold_metrics_with_all_values(self):
        """Test ThresholdMetrics with all metric values."""
        tau = 0.3
        pr = 0.85
        rc = 0.92
        f = 0.88
        s = 0.15
        ru = 0.08
        mi = 0.05
        
        metrics = ThresholdMetrics(
            tau=tau,
            pr=pr,
            rc=rc,
            f=f,
            s=s,
            ru=ru,
            mi=mi
        )
        
        assert metrics.tau == tau
        assert metrics.pr == pr
        assert metrics.rc == rc
        assert metrics.f == f
        assert metrics.s == s
        assert metrics.ru == ru
        assert metrics.mi == mi

    def test_threshold_metrics_with_weighted_values(self):
        """Test ThresholdMetrics with weighted metric values."""
        tau = 0.7
        pr_w = 0.90
        rc_w = 0.85
        f_w = 0.87
        
        metrics = ThresholdMetrics(
            tau=tau,
            pr_w=pr_w,
            rc_w=rc_w,
            f_w=f_w
        )
        
        assert metrics.tau == tau
        assert metrics.pr_w == pr_w
        assert metrics.rc_w == rc_w
        assert metrics.f_w == f_w
        # Non-weighted should still be None
        assert metrics.pr is None
        assert metrics.rc is None
        assert metrics.f is None

    def test_threshold_metrics_dataclass_fields(self):
        """Test that ThresholdMetrics has all expected fields."""
        tm_fields = {f.name for f in fields(ThresholdMetrics)}
        
        expected_fields = {
            "tau", "pr", "rc", "f", "s", "ru", "mi", 
            "pr_micro", "rc_micro", "f_micro", "cov",
            "pr_w", "rc_w", "f_w", "s_w", "ru_w", "mi_w",
            "pr_micro_w", "rc_micro_w", "f_micro_w", "cov_w"
        }
        
        assert tm_fields == expected_fields

    def test_threshold_metrics_tau_required(self):
        """Test that tau is required for ThresholdMetrics."""
        # This should work
        metrics = ThresholdMetrics(tau=0.5)
        assert metrics.tau == 0.5
        
        # This should fail (tau is required)
        with pytest.raises(TypeError):
            ThresholdMetrics()


class TestNamespaceEvaluation:
    """Test NamespaceEvaluation dataclass."""
    
    def test_namespace_evaluation_basic_creation(self):
        """Test basic NamespaceEvaluation creation."""
        filename = "model1.csv"
        ns = "MFO"
        
        ns_eval = NamespaceEvaluation(filename=filename, ns=ns)
        
        assert ns_eval.filename == filename
        assert ns_eval.ns == ns
        assert ns_eval.curves == []
        assert ns_eval.best_scores == {}
        assert ns_eval.best_taus == {}
        assert ns_eval.cov_max == {}

    def test_namespace_evaluation_with_curves(self):
        """Test NamespaceEvaluation with threshold metrics curves."""
        filename = "model2.tsv"
        ns = "BPO"
        
        # Create some threshold metrics
        metrics1 = ThresholdMetrics(tau=0.3, pr=0.85, rc=0.92, f=0.88)
        metrics2 = ThresholdMetrics(tau=0.5, pr=0.90, rc=0.87, f=0.89)
        curves = [metrics1, metrics2]
        
        ns_eval = NamespaceEvaluation(filename=filename, ns=ns, curves=curves)
        
        assert ns_eval.filename == filename
        assert ns_eval.ns == ns
        assert len(ns_eval.curves) == 2
        assert ns_eval.curves[0].tau == 0.3
        assert ns_eval.curves[1].tau == 0.5

    def test_namespace_evaluation_with_best_scores(self):
        """Test NamespaceEvaluation with best scores and taus."""
        filename = "model3.csv"
        ns = "CCO"
        best_scores = {"f": 0.89, "s": 0.12}
        best_taus = {"f": 0.4, "s": 0.6}
        cov_max = {"f": 1.0, "s": 0.95}
        
        ns_eval = NamespaceEvaluation(
            filename=filename,
            ns=ns,
            best_scores=best_scores,
            best_taus=best_taus, 
            cov_max=cov_max
        )
        
        assert ns_eval.filename == filename
        assert ns_eval.ns == ns
        assert ns_eval.best_scores == best_scores
        assert ns_eval.best_taus == best_taus
        assert ns_eval.cov_max == cov_max

    def test_namespace_evaluation_required_fields(self):
        """Test that NamespaceEvaluation requires filename and ns."""
        # This should work
        ns_eval = NamespaceEvaluation(filename="test.csv", ns="MFO")
        assert ns_eval.filename == "test.csv"
        assert ns_eval.ns == "MFO"
        
        # These should fail (missing required arguments)
        with pytest.raises(TypeError):
            NamespaceEvaluation(filename="test.csv")  # Missing ns
            
        with pytest.raises(TypeError):
            NamespaceEvaluation(ns="MFO")  # Missing filename


class TestEvaluationResults:
    """Test EvaluationResults dataclass."""
    
    def test_evaluation_results_empty_creation(self):
        """Test EvaluationResults creation with no items."""
        results = EvaluationResults()
        
        assert results.items == []

    def test_evaluation_results_with_items(self):
        """Test EvaluationResults with NamespaceEvaluation items."""
        ns_eval1 = NamespaceEvaluation(filename="model1.csv", ns="MFO")
        ns_eval2 = NamespaceEvaluation(filename="model1.csv", ns="BPO")
        items = [ns_eval1, ns_eval2]
        
        results = EvaluationResults(items=items)
        
        assert len(results.items) == 2
        assert results.items[0].ns == "MFO"
        assert results.items[1].ns == "BPO"
        assert all(item.filename == "model1.csv" for item in results.items)

    def test_evaluation_results_append_items(self):
        """Test adding items to EvaluationResults after creation."""
        results = EvaluationResults()
        
        ns_eval = NamespaceEvaluation(filename="model2.tsv", ns="CCO")
        results.items.append(ns_eval)
        
        assert len(results.items) == 1
        assert results.items[0].ns == "CCO"
        assert results.items[0].filename == "model2.tsv"

    def test_evaluation_results_dataclass_properties(self):
        """Test EvaluationResults dataclass properties."""
        er_fields = {f.name: f for f in fields(EvaluationResults)}
        
        assert "items" in er_fields
        assert er_fields["items"].default_factory is not None


class TestSchemaIntegration:
    """Test integration between schema classes."""
    
    def test_complete_evaluation_workflow(self):
        """Test creating a complete evaluation result structure."""
        # Create threshold metrics
        metrics1 = ThresholdMetrics(tau=0.3, pr=0.85, rc=0.92, f=0.88)
        metrics2 = ThresholdMetrics(tau=0.5, pr=0.90, rc=0.87, f=0.89) 
        
        # Create namespace evaluations
        mfo_eval = NamespaceEvaluation(
            filename="model_test.csv",
            ns="MFO",
            curves=[metrics1, metrics2],
            best_scores={"f": 0.89, "s": 0.12},
            best_taus={"f": 0.5, "s": 0.3}
        )
        
        bpo_eval = NamespaceEvaluation(
            filename="model_test.csv", 
            ns="BPO",
            curves=[metrics1],
            best_scores={"f": 0.85},
            best_taus={"f": 0.3}
        )
        
        # Create full results
        results = EvaluationResults(items=[mfo_eval, bpo_eval])
        
        # Verify complete structure
        assert len(results.items) == 2
        
        # Check MFO evaluation
        mfo = results.items[0] 
        assert mfo.ns == "MFO"
        assert len(mfo.curves) == 2
        assert mfo.best_scores["f"] == 0.89
        
        # Check BPO evaluation 
        bpo = results.items[1]
        assert bpo.ns == "BPO" 
        assert len(bpo.curves) == 1
        assert bpo.best_scores["f"] == 0.85

    def test_prediction_ground_truth_alignment(self):
        """Test that Prediction and GroundTruth can be properly aligned."""
        ids = {"P12345": 0, "P67890": 1}
        idx_topo = {"GO:0003674": 0, "GO:0008150": 1}
        
        # Create aligned prediction and ground truth
        pred_matrix = np.array([[0.95, 0.3], [0.2, 0.87]], dtype=float)
        gt_matrix = np.array([[True, False], [False, True]], dtype=bool)
        
        prediction = Prediction(
            ids=ids,
            matrix=pred_matrix,
            namespace="MFO",
            idx_topo=idx_topo
        )
        
        ground_truth = GroundTruth(
            ids=ids,
            matrix=gt_matrix,
            namespace="MFO",
            idx_topo=idx_topo
        )
        
        # Verify alignment
        assert prediction.ids == ground_truth.ids
        assert prediction.namespace == ground_truth.namespace
        assert prediction.idx_topo == ground_truth.idx_topo
        assert prediction.matrix.shape == ground_truth.matrix.shape

    def test_empty_collections_default_behavior(self):
        """Test default factory behavior for empty collections."""
        # Test that default factories create independent instances
        pred1 = Prediction(ids={}, matrix=np.array([]))
        pred2 = Prediction(ids={}, matrix=np.array([]))
        
        # Modify one instance
        pred1.idx_topo["GO:0003674"] = 0
        
        # Other instance should be unaffected
        assert pred2.idx_topo == {}
        
        # Same test for NamespaceEvaluation
        ns_eval1 = NamespaceEvaluation(filename="test1.csv", ns="MFO")
        ns_eval2 = NamespaceEvaluation(filename="test2.csv", ns="BPO")
        
        ns_eval1.best_scores["f"] = 0.85
        
        assert ns_eval2.best_scores == {}