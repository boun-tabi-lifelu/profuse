"""
Comprehensive tests for GlobalFixedLabelSpace and label space policies.
"""

import pytest
import torch
from profuse.models.ensemble.base import GlobalFixedLabelSpace, MemberPrediction


class TestGlobalFixedLabelSpace:
    """Test suite for GlobalFixedLabelSpace class."""
    
    def test_label_indexing_deterministic(self):
        """Verify label → index mapping is stable and correct."""
        label_map = {"GO:0001": 0, "GO:0002": 1, "GO:0003": 2}
        ls = GlobalFixedLabelSpace(label_map)
        
        assert ls.label_map["GO:0001"] == 0
        assert ls.label_map["GO:0002"] == 1
        assert ls.label_map["GO:0003"] == 2
        assert ls.num_labels == 3
        assert ls.idx_to_go[0] == "GO:0001"
        assert ls.idx_to_go[1] == "GO:0002"
        assert ls.idx_to_go[2] == "GO:0003"
    
    def test_triples_to_tensor_basic(self):
        """Test basic conversion from triples to tensor."""
        label_map = {"GO:0001": 0, "GO:0002": 1}
        ls = GlobalFixedLabelSpace(label_map, unknown_label_policy="error")
        
        triples = [
            MemberPrediction("P1", "GO:0001", 0.9),
            MemberPrediction("P1", "GO:0002", 0.5),
            MemberPrediction("P2", "GO:0001", 0.7),
        ]
        batch_ids = ["P1", "P2"]
        
        tensor = ls.map_triples_to_tensor(triples, batch_ids, torch.device("cpu"))
        
        assert tensor.shape == (2, 2)  # [2 proteins, 2 labels]
        assert tensor[0, 0].item() == pytest.approx(0.9)  # P1, GO:0001
        assert tensor[0, 1].item() == pytest.approx(0.5)  # P1, GO:0002
        assert tensor[1, 0].item() == pytest.approx(0.7)  # P2, GO:0001
        assert tensor[1, 1].item() == pytest.approx(0.0)  # P2, GO:0002 (missing)
    
    def test_tensor_to_triples_basic(self):
        """Test basic conversion from tensor to triples."""
        label_map = {"GO:0001": 0, "GO:0002": 1}
        ls = GlobalFixedLabelSpace(label_map)
        
        tensor = torch.tensor([[0.9, 0.5], [0.7, 0.0]])
        batch_ids = ["P1", "P2"]
        
        triples = ls.tensor_to_triples(tensor, batch_ids)
        
        # Convert to dict for easier comparison
        triple_dict = {(t.protein_id, t.go_term_id): t.score for t in triples}
        
        assert len(triples) == 4  # All combinations including zeros
        assert triple_dict[("P1", "GO:0001")] == pytest.approx(0.9)
        assert triple_dict[("P1", "GO:0002")] == pytest.approx(0.5)
        assert triple_dict[("P2", "GO:0001")] == pytest.approx(0.7)
        assert triple_dict[("P2", "GO:0002")] == pytest.approx(0.0)
    
    def test_triples_to_tensor_to_triples_roundtrip(self):
        """Verify round-trip correctness preserves scores."""
        label_map = {"GO:0001": 0, "GO:0002": 1, "GO:0003": 2}
        ls = GlobalFixedLabelSpace(label_map, unknown_label_policy="error")
        
        # Start with partial predictions (not all proteins have all labels)
        triples_in = [
            MemberPrediction("P1", "GO:0001", 0.9),
            MemberPrediction("P1", "GO:0002", 0.5),
            MemberPrediction("P2", "GO:0001", 0.7),
            MemberPrediction("P2", "GO:0003", 0.3),
        ]
        batch_ids = ["P1", "P2"]
        
        # Convert to tensor
        tensor = ls.map_triples_to_tensor(triples_in, batch_ids, torch.device("cpu"))
        
        # Convert back to triples
        triples_out = ls.tensor_to_triples(tensor, batch_ids)
        
        # Build dicts for comparison
        in_dict = {(t.protein_id, t.go_term_id): t.score for t in triples_in}
        out_dict = {(t.protein_id, t.go_term_id): t.score for t in triples_out}
        
        # Check original scores are preserved
        for key, score in in_dict.items():
            assert out_dict[key] == pytest.approx(score), f"Mismatch for {key}"
        
        # Check missing scores are zero
        assert out_dict[("P1", "GO:0003")] == pytest.approx(0.0)
        assert out_dict[("P2", "GO:0002")] == pytest.approx(0.0)
    
    def test_unknown_label_policy_error(self):
        """Verify 'error' policy raises ValueError on unknown labels."""
        label_map = {"GO:0001": 0}
        ls = GlobalFixedLabelSpace(label_map, unknown_label_policy="error")
        
        triples = [MemberPrediction("P1", "GO:9999", 0.5)]  # Unknown label
        batch_ids = ["P1"]
        
        with pytest.raises(ValueError, match="Unknown label.*GO:9999"):
            ls.map_triples_to_tensor(triples, batch_ids, torch.device("cpu"))
    
    def test_unknown_label_policy_drop(self):
        """Verify 'drop' policy silently ignores unknown labels."""
        label_map = {"GO:0001": 0}
        ls = GlobalFixedLabelSpace(label_map, unknown_label_policy="drop")
        
        triples = [
            MemberPrediction("P1", "GO:0001", 0.9),
            MemberPrediction("P1", "GO:9999", 0.5),  # Unknown, should be dropped
        ]
        batch_ids = ["P1"]
        
        tensor = ls.map_triples_to_tensor(triples, batch_ids, torch.device("cpu"))
        
        assert tensor.shape == (1, 1)  # [1 protein, 1 label]
        assert tensor[0, 0].item() == pytest.approx(0.9)  # Only GO:0001 present
    
    def test_unknown_label_policy_warn(self, caplog):
        """Verify 'warn' policy logs warning but continues."""
        label_map = {"GO:0001": 0}
        ls = GlobalFixedLabelSpace(label_map, unknown_label_policy="warn")
        
        triples = [
            MemberPrediction("P1", "GO:0001", 0.9),
            MemberPrediction("P1", "GO:9999", 0.5),  # Unknown
        ]
        batch_ids = ["P1"]
        
        tensor = ls.map_triples_to_tensor(triples, batch_ids, torch.device("cpu"))
        
        assert tensor.shape == (1, 1)
        assert tensor[0, 0].item() == pytest.approx(0.9)
        # Check that a warning was logged (check log records)
        assert any("Unknown label" in record.message for record in caplog.records)
    
    def test_batching_correctness_order(self):
        """Verify correct protein ID → batch index mapping regardless of triple order."""
        label_map = {"GO:0001": 0, "GO:0002": 1}
        ls = GlobalFixedLabelSpace(label_map)
        
        # Triples in different order than batch_ids
        triples = [
            MemberPrediction("P2", "GO:0001", 0.7),  # P2 first in triples
            MemberPrediction("P1", "GO:0002", 0.9),  # P1 second in triples
        ]
        batch_ids = ["P1", "P2"]  # But P1 first in batch
        
        tensor = ls.map_triples_to_tensor(triples, batch_ids, torch.device("cpu"))
        
        # Verify correct batch indexing
        assert tensor[0, 1].item() == pytest.approx(0.9)  # P1 (batch idx 0) has GO:0002
        assert tensor[1, 0].item() == pytest.approx(0.7)  # P2 (batch idx 1) has GO:0001
        assert tensor[0, 0].item() == pytest.approx(0.0)  # P1 missing GO:0001
        assert tensor[1, 1].item() == pytest.approx(0.0)  # P2 missing GO:0002
    
    def test_duplicate_predictions_max_pooling(self):
        """Verify duplicate (protein, go_term) pairs are max-pooled."""
        label_map = {"GO:0001": 0}
        ls = GlobalFixedLabelSpace(label_map)
        
        triples = [
            MemberPrediction("P1", "GO:0001", 0.5),
            MemberPrediction("P1", "GO:0001", 0.9),  # Duplicate with higher score
            MemberPrediction("P1", "GO:0001", 0.3),  # Another duplicate
        ]
        batch_ids = ["P1"]
        
        tensor = ls.map_triples_to_tensor(triples, batch_ids, torch.device("cpu"))
        
        # Should take max score
        assert tensor[0, 0].item() == pytest.approx(0.9)
    
    def test_empty_triples(self):
        """Verify handling of empty triple list."""
        label_map = {"GO:0001": 0, "GO:0002": 1}
        ls = GlobalFixedLabelSpace(label_map)
        
        triples = []
        batch_ids = ["P1", "P2"]
        
        tensor = ls.map_triples_to_tensor(triples, batch_ids, torch.device("cpu"))
        
        assert tensor.shape == (2, 2)
        assert torch.all(tensor == 0.0)
    
    def test_protein_not_in_batch(self):
        """Verify predictions for proteins not in batch are ignored."""
        label_map = {"GO:0001": 0}
        ls = GlobalFixedLabelSpace(label_map)
        
        triples = [
            MemberPrediction("P1", "GO:0001", 0.9),
            MemberPrediction("P_UNKNOWN", "GO:0001", 0.5),  # Not in batch
        ]
        batch_ids = ["P1"]
        
        tensor = ls.map_triples_to_tensor(triples, batch_ids, torch.device("cpu"))
        
        assert tensor.shape == (1, 1)
        assert tensor[0, 0].item() == pytest.approx(0.9)  # Only P1's prediction
