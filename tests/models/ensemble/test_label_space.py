"""
Comprehensive tests for GlobalFixedLabelSpace and label space policies.
"""

import json

import pytest
import torch
from profuse.models.ensemble.base import (
    BatchLocalLabelSpace,
    GlobalDynamicLabelSpace,
    GlobalFixedLabelSpace,
    MemberPrediction,
)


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

    def test_negative_predictions_are_preserved_and_max_pooled(self):
        """Observed negative logits should not be confused with missing zero scores."""
        label_map = {"GO:0001": 0}
        ls = GlobalFixedLabelSpace(label_map)

        triples = [
            MemberPrediction("P1", "GO:0001", -2.0),
            MemberPrediction("P1", "GO:0001", -1.0),
        ]
        tensor = ls.map_triples_to_tensor(triples, ["P1", "P2"], torch.device("cpu"))

        torch.testing.assert_close(tensor, torch.tensor([[-1.0], [0.0]]))
    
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


class TestAdditionalLabelSpacePolicies:
    def test_fixed_label_space_loads_json_path_and_string_indices(self, tmp_path):
        label_map_path = tmp_path / "label_map.json"
        label_map_path.write_text(json.dumps({"GO:0002": "1", "GO:0001": "0"}))

        ls = GlobalFixedLabelSpace(label_map_path, unknown_label_policy="error")

        assert ls.label_map == {"GO:0002": 1, "GO:0001": 0}
        assert ls.idx_to_go == ["GO:0001", "GO:0002"]

    def test_fixed_label_space_rejects_duplicate_indices(self):
        with pytest.raises(ValueError, match="Duplicate label index"):
            GlobalFixedLabelSpace({"GO:0001": 0, "GO:0002": 0})

    def test_fixed_label_space_rejects_non_contiguous_indices(self):
        with pytest.raises(ValueError, match="contiguous"):
            GlobalFixedLabelSpace({"GO:0001": 1})

    def test_invalid_unknown_label_policy_raises(self):
        with pytest.raises(ValueError, match="unknown_label_policy"):
            GlobalFixedLabelSpace({"GO:0001": 0}, unknown_label_policy="ignore")

    def test_global_dynamic_label_space_grows_without_reordering(self):
        ls = GlobalDynamicLabelSpace()
        first = [
            MemberPrediction("P1", "GO:0002", 0.4),
            MemberPrediction("P1", "GO:0001", 0.8),
        ]
        ls.build_label_space(first)
        assert ls.label_map == {"GO:0002": 0, "GO:0001": 1}

        second = [MemberPrediction("P2", "GO:0003", 0.7)]
        ls.build_label_space(second)
        assert ls.label_map == {"GO:0002": 0, "GO:0001": 1, "GO:0003": 2}

        tensor = ls.map_triples_to_tensor(second, ["P2"], torch.device("cpu"))
        torch.testing.assert_close(tensor, torch.tensor([[0.0, 0.0, 0.7]]))

    def test_batch_local_label_space_resets_each_batch(self):
        ls = BatchLocalLabelSpace()
        ls.build_label_space([
            MemberPrediction("P1", "GO:0001", 0.5),
            MemberPrediction("P1", "GO:0002", 0.6),
        ])
        assert ls.label_map == {"GO:0001": 0, "GO:0002": 1}

        ls.build_label_space([MemberPrediction("P2", "GO:9999", 0.9)])

        assert ls.label_map == {"GO:9999": 0}
        tensor = ls.map_triples_to_tensor(
            [MemberPrediction("P2", "GO:9999", 0.9)],
            ["P2"],
            torch.device("cpu"),
        )
        torch.testing.assert_close(tensor, torch.tensor([[0.9]]))

    def test_tensor_to_triples_honors_min_score_and_topk(self):
        ls = GlobalFixedLabelSpace({"GO:0001": 0, "GO:0002": 1, "GO:0003": 2})
        triples = ls.tensor_to_triples(
            torch.tensor([[0.1, 0.9, 0.3]]),
            ["P1"],
            min_score=0.2,
            topk=2,
        )

        assert [(t.protein_id, t.go_term_id, pytest.approx(t.score)) for t in triples] == [
            ("P1", "GO:0002", pytest.approx(0.9)),
            ("P1", "GO:0003", pytest.approx(0.3)),
        ]


def test_duplicate_triples_keep_max_and_negative_scores_survive():
    ls = GlobalFixedLabelSpace({"GO:1": 0, "GO:2": 1}, unknown_label_policy="drop")
    triples = [
        MemberPrediction("P1", "GO:1", 0.2),
        MemberPrediction("P1", "GO:1", 0.7),
        MemberPrediction("P1", "GO:1", 0.4),
        MemberPrediction("P2", "GO:2", -1.5),  # a lone logit below the zero fill
        MemberPrediction("P3", "GO:1", 0.9),   # protein not in the batch
        MemberPrediction("P2", "GO:9", 0.9),   # unknown label
    ]
    out = ls.map_triples_to_tensor(triples, ["P1", "P2"], torch.device("cpu"))
    torch.testing.assert_close(out, torch.tensor([[0.7, 0.0], [0.0, -1.5]]))


def test_empty_triples_give_zero_tensor():
    ls = GlobalFixedLabelSpace({"GO:1": 0})
    out = ls.map_triples_to_tensor([], ["P1", "P2"], torch.device("cpu"))
    torch.testing.assert_close(out, torch.zeros(2, 1))


@pytest.mark.parametrize("topk", [None, 2, 10])
def test_tensor_to_triples_matches_row_scan(topk):
    torch.manual_seed(0)
    ls = GlobalFixedLabelSpace({f"GO:{i}": i for i in range(5)})
    tensor = torch.rand(3, 5)
    tensor[1, 2] = float("nan")
    ids = ["P1", "P2", "P3"]

    got = [(t.protein_id, t.go_term_id, t.score) for t in ls.tensor_to_triples(tensor, ids, min_score=0.3, topk=topk)]

    expected = []
    for b, pid in enumerate(ids):
        row = tensor[b]
        if topk is None:
            cols = range(5)
        else:
            cols = torch.topk(row, k=min(topk, 5)).indices.tolist()
        for l in cols:
            s = float(row[l])
            if s >= 0.3:
                expected.append((pid, f"GO:{l}", s))
    assert got == expected
