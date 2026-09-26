"""
End-to-end integration tests for the ensemble system.
"""

import pytest
import torch
from profuse.models.ensemble.base import (
    AlphaWeightResolver,
    EnsembleModel,
    FilePredictionEnsembleMember,
    GlobalFixedLabelSpace,
    WeightedSumCombiner,
)
from profuse.models.schema.inputs import BatchProteinInput


class TestEnsembleIntegration:
    """Integration tests for complete ensemble workflows."""
    
    def test_file_baseline_with_fixed_label_space(self, tmp_path):
        """
        End-to-end test: file-based baseline with fixed label space.
        Verifies predictions load correctly and label space mapping works.
        """
        # Setup label space
        label_map = {"GO:0001": 0, "GO:0002": 1, "GO:0003": 2}
        
        # Create baseline predictions file
        baseline_csv = tmp_path / "baseline.csv"
        baseline_csv.write_text(
            "protein_id,go_term_id,score\n"
            "P1,GO:0001,0.95\n"
            "P1,GO:0002,0.50\n"
            "P2,GO:0003,0.80\n"
        )
        
        # Create ensemble with single file member
        file_member = FilePredictionEnsembleMember("baseline", str(baseline_csv))
        label_space = GlobalFixedLabelSpace(label_map, unknown_label_policy="error")
        combiner = WeightedSumCombiner(normalize_weights=True)
        
        ensemble = EnsembleModel(
            members=[file_member],
            label_space=label_space,
            combiner=combiner,
        )
        
        # Create input batch
        protein_input = BatchProteinInput(
            protein_ids=["P1", "P2"],
            sequences=["AAA", "CCC"],
        )
        
        # Run prediction
        output = ensemble.forward(protein_input, go_input=None)
        
        # Verify output shape
        assert output.shape == (2, 3)  # [2 proteins, 3 labels]
        
        # Verify specific scores
        # P1 should have high score for GO:0001 (index 0) and medium for GO:0002 (index 1)
        assert output[0, 0].item() == pytest.approx(0.95, abs=1e-5)
        assert output[0, 1].item() == pytest.approx(0.50, abs=1e-5)
        assert output[0, 2].item() == pytest.approx(0.0, abs=1e-5)
        
        # P2 should have high score for GO:0003 (index 2)
        assert output[1, 0].item() == pytest.approx(0.0, abs=1e-5)
        assert output[1, 1].item() == pytest.approx(0.0, abs=1e-5)
        assert output[1, 2].item() == pytest.approx(0.80, abs=1e-5)
    
    def test_two_file_members_weighted_combination(self, tmp_path):
        """
        Test ensemble combining two file-based members with different weights.
        """
        label_map = {"GO:0001": 0, "GO:0002": 1}
        
        # Create first baseline
        baseline1_csv = tmp_path / "baseline1.csv"
        baseline1_csv.write_text(
            "protein_id,go_term_id,score\n"
            "P1,GO:0001,1.0\n"
            "P1,GO:0002,0.0\n"
        )
        
        # Create second baseline
        baseline2_csv = tmp_path / "baseline2.csv"
        baseline2_csv.write_text(
            "protein_id,go_term_id,score\n"
            "P1,GO:0001,0.0\n"
            "P1,GO:0002,1.0\n"
        )
        
        # Create ensemble with both members
        member1 = FilePredictionEnsembleMember("baseline1", str(baseline1_csv), weight=0.7)
        member2 = FilePredictionEnsembleMember("baseline2", str(baseline2_csv), weight=0.3)
        
        label_space = GlobalFixedLabelSpace(label_map)
        combiner = WeightedSumCombiner(normalize_weights=True)
        
        ensemble = EnsembleModel(
            members=[member1, member2],
            label_space=label_space,
            combiner=combiner,
        )
        
        protein_input = BatchProteinInput(
            protein_ids=["P1"],
            sequences=["AAA"],
        )
        
        output = ensemble.forward(protein_input, go_input=None)
        
        # Verify weighted combination: 0.7*[1,0] + 0.3*[0,1] = [0.7, 0.3]
        assert output[0, 0].item() == pytest.approx(0.7, abs=1e-5)
        assert output[0, 1].item() == pytest.approx(0.3, abs=1e-5)
    
    def test_ensemble_with_unknown_labels_error_policy(self, tmp_path):
        """
        Verify ensemble fails loudly when file contains unknown labels with error policy.
        """
        label_map = {"GO:0001": 0}  # Only one known label
        
        baseline_csv = tmp_path / "baseline.csv"
        baseline_csv.write_text(
            "protein_id,go_term_id,score\n"
            "P1,GO:0001,0.9\n"
            "P1,GO:9999,0.5\n"  # Unknown label
        )
        
        member = FilePredictionEnsembleMember("baseline", str(baseline_csv))
        label_space = GlobalFixedLabelSpace(label_map, unknown_label_policy="error")
        combiner = WeightedSumCombiner()
        
        ensemble = EnsembleModel(
            members=[member],
            label_space=label_space,
            combiner=combiner,
        )
        
        protein_input = BatchProteinInput(
            protein_ids=["P1"],
            sequences=["AAA"],
        )
        
        # Should raise error due to unknown label
        with pytest.raises(ValueError, match="Unknown label.*GO:9999"):
            ensemble.predict(protein_input, go_input=None)
    
    def test_ensemble_with_unknown_labels_drop_policy(self, tmp_path):
        """
        Verify ensemble silently drops unknown labels with drop policy.
        """
        label_map = {"GO:0001": 0}
        
        baseline_csv = tmp_path / "baseline.csv"
        baseline_csv.write_text(
            "protein_id,go_term_id,score\n"
            "P1,GO:0001,0.9\n"
            "P1,GO:9999,0.5\n"  # Unknown, should be dropped
        )
        
        member = FilePredictionEnsembleMember("baseline", str(baseline_csv))
        label_space = GlobalFixedLabelSpace(label_map, unknown_label_policy="drop")
        combiner = WeightedSumCombiner()
        
        ensemble = EnsembleModel(
            members=[member],
            label_space=label_space,
            combiner=combiner,
        )
        
        protein_input = BatchProteinInput(
            protein_ids=["P1"],
            sequences=["AAA"],
        )
        
        output = ensemble.forward(protein_input, go_input=None)
        
        # Should only have GO:0001 prediction
        assert output[0, 0].item() == pytest.approx(0.9)
    
    def test_ensemble_empty_predictions(self, tmp_path):
        """
        Verify ensemble handles case where file has no matching proteins.
        """
        label_map = {"GO:0001": 0}
        
        baseline_csv = tmp_path / "baseline.csv"
        baseline_csv.write_text(
            "protein_id,go_term_id,score\n"
            "P_OTHER,GO:0001,0.9\n"  # Different protein
        )
        
        member = FilePredictionEnsembleMember("baseline", str(baseline_csv))
        label_space = GlobalFixedLabelSpace(label_map)
        combiner = WeightedSumCombiner()
        
        ensemble = EnsembleModel(
            members=[member],
            label_space=label_space,
            combiner=combiner,
        )
        
        protein_input = BatchProteinInput(
            protein_ids=["P1"],  # Protein not in baseline file
            sequences=["AAA"],
        )
        
        output = ensemble.forward(protein_input, go_input=None)
        
        # Should return all zeros for P1
        assert torch.all(output == 0.0)
    
    def test_ensemble_protein_order_independence(self, tmp_path):
        """
        Verify predictions are correct regardless of protein order in batch.
        """
        label_map = {"GO:0001": 0, "GO:0002": 1}
        
        baseline_csv = tmp_path / "baseline.csv"
        baseline_csv.write_text(
            "protein_id,go_term_id,score\n"
            "P1,GO:0001,0.9\n"
            "P2,GO:0002,0.8\n"
        )
        
        member = FilePredictionEnsembleMember("baseline", str(baseline_csv))
        label_space = GlobalFixedLabelSpace(label_map)
        combiner = WeightedSumCombiner()
        
        ensemble = EnsembleModel(
            members=[member],
            label_space=label_space,
            combiner=combiner,
        )
        
        # Test with P1, P2 order
        protein_input_12 = BatchProteinInput(
            protein_ids=["P1", "P2"],
            sequences=["AAA", "CCC"],
        )
        output_12 = ensemble.forward(protein_input_12, go_input=None)
        
        # Test with P2, P1 order
        protein_input_21 = BatchProteinInput(
            protein_ids=["P2", "P1"],
            sequences=["CCC", "AAA"],
        )
        output_21 = ensemble.forward(protein_input_21, go_input=None)
        
        # Verify P1 predictions are same (but at different indices)
        torch.testing.assert_close(output_12[0], output_21[1])
        
        # Verify P2 predictions are same
        torch.testing.assert_close(output_12[1], output_21[0])


class TestEnsembleModelRobustness:
    def test_apply_sigmoid_converts_combined_logits_to_probabilities(self, tmp_path):
        label_map = {"GO:0001": 0, "GO:0002": 1}
        csv_file = tmp_path / "logits.csv"
        csv_file.write_text(
            "protein_id,go_term_id,score\n"
            "P1,GO:0001,-2.0\n"
            "P1,GO:0002,2.0\n"
        )
        ensemble = EnsembleModel(
            members=[FilePredictionEnsembleMember("logits", str(csv_file))],
            label_space=GlobalFixedLabelSpace(label_map, unknown_label_policy="error"),
            combiner=WeightedSumCombiner(normalize_weights=True),
            apply_sigmoid=True,
        )

        output = ensemble.forward(BatchProteinInput(protein_ids=["P1"], sequences=["AAA"]))

        torch.testing.assert_close(output, torch.sigmoid(torch.tensor([[-2.0, 2.0]])))

    def test_to_config_roundtrip_for_file_member_fixed_label_space(self, tmp_path):
        label_map = {"GO:0001": 0, "GO:0002": 1}
        csv_file = tmp_path / "preds.csv"
        csv_file.write_text(
            "protein_id,go_term_id,score\n"
            "P1,GO:0001,0.8\n"
            "P1,GO:0002,0.2\n"
        )
        original = EnsembleModel(
            members=[FilePredictionEnsembleMember("baseline", str(csv_file), weight=0.5)],
            label_space=GlobalFixedLabelSpace(label_map, unknown_label_policy="error"),
            combiner=WeightedSumCombiner(normalize_weights=True),
            confidence_thresholds=[0.1],
        )

        restored = EnsembleModel.from_config(original.to_config())
        batch = BatchProteinInput(protein_ids=["P1"], sequences=["AAA"])

        torch.testing.assert_close(restored.forward(batch), original.forward(batch))
        assert restored.label_space.label_map == label_map
        assert restored.members[0].name == "baseline"


class TestDeepGOPlusCombination:
    """alpha * diamond + (1 - alpha) * cnn over the union of terms, missing = 0."""

    def _members(self, tmp_path):
        diamond_csv = tmp_path / "diamond.csv"
        diamond_csv.write_text(
            "protein_id,go_term_id,score\n"
            "P1,GO:A,1.0\n"
            "P1,GO:D,0.4\n"   # DIAMOND-only term (outside the CNN vocabulary)
        )
        cnn_csv = tmp_path / "cnn.csv"
        cnn_csv.write_text(
            "protein_id,go_term_id,score\n"
            "P1,GO:A,0.2\nP1,GO:B,0.6\n"
            "P2,GO:A,0.3\nP2,GO:B,0.1\n"   # P2 has no DIAMOND hit
        )
        return [
            FilePredictionEnsembleMember("cnn", str(cnn_csv)),
            FilePredictionEnsembleMember("diamond", str(diamond_csv)),
        ]

    def test_matches_deepgoplus_formula(self, tmp_path):
        alpha = 0.55
        ensemble = EnsembleModel(
            members=self._members(tmp_path),
            combiner=WeightedSumCombiner(
                normalize_weights=False,
                ignore_missing=False,
                weight_resolver=AlphaWeightResolver({"diamond": alpha, "cnn": 1 - alpha}),
            ),
        )
        batch = BatchProteinInput(protein_ids=["P1", "P2"], sequences=["M", "M"])

        got = {(t.protein_id, t.go_term_id): t.score for t in ensemble.predict(batch, min_score=1e-9)}

        expected = {
            ("P1", "GO:A"): alpha * 1.0 + (1 - alpha) * 0.2,
            ("P1", "GO:B"): (1 - alpha) * 0.6,
            ("P1", "GO:D"): alpha * 0.4,
            ("P2", "GO:A"): (1 - alpha) * 0.3,
            ("P2", "GO:B"): (1 - alpha) * 0.1,
        }
        assert got.keys() == expected.keys()
        for key, value in expected.items():
            assert got[key] == pytest.approx(value, abs=1e-6)

    def test_deepgoplus_config_resolves_alpha_per_aspect(self):
        from pathlib import Path

        from hydra.utils import instantiate
        from omegaconf import OmegaConf

        import profuse

        conf = Path(profuse.__file__).parent / "conf" / "ensemble_combiner" / "deepgoplus.yaml"
        for aspect, alpha in {"MFO": 0.55, "BPO": 0.59, "CCO": 0.46}.items():
            cfg = OmegaConf.create(
                {"ensemble_combiner": OmegaConf.load(conf), "dataset": {"aspect": aspect}}
            )
            combiner = instantiate(cfg.ensemble_combiner.combiner)
            alpha_map = combiner.weight_resolver.alpha_map
            assert alpha_map["diamond"] == pytest.approx(alpha)
            assert alpha_map["diamond"] + alpha_map["cnn"] == pytest.approx(1.0)
            assert combiner.normalize_weights is False and combiner.ignore_missing is False


def test_collect_scores_requires_fixed_label_space(tmp_path):
    csv = tmp_path / "m.csv"
    csv.write_text("protein_id,go_term_id,score\nP1,GO:1,0.5\n")
    ensemble = EnsembleModel(
        members=[FilePredictionEnsembleMember("m", str(csv))],
        combiner=WeightedSumCombiner(),
    )
    batch = BatchProteinInput(protein_ids=["P1"], sequences=["M"], labels=[[1]])
    with pytest.raises(ValueError, match="GlobalFixedLabelSpace"):
        ensemble.collect_scores_([batch])
