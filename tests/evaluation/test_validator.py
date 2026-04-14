"""
Unit tests for EvaluationValidator class.
Tests all validation methods for evaluation command parameters.
"""
import pytest
from pathlib import Path
import click
from profuse.evaluation.validator import EvaluationValidator


class TestValidateGroundTruthFile:
    """Tests for validate_ground_truth_file method."""
    
    def test_valid_tsv_file(self, tmp_path):
        """Test validation passes for existing TSV file."""
        test_file = tmp_path / "ground_truth.tsv"
        test_file.write_text("protein1\tGO:0008150\n")
        
        # Should not raise
        EvaluationValidator.validate_ground_truth_file(str(test_file))
    
    def test_valid_csv_file(self, tmp_path):
        """Test validation passes for existing CSV file."""
        test_file = tmp_path / "ground_truth.csv"
        test_file.write_text("protein1,GO:0008150\n")
        
        # Should not raise
        EvaluationValidator.validate_ground_truth_file(str(test_file))
    
    def test_valid_path_object(self, tmp_path):
        """Test validation passes for Path object."""
        test_dir = tmp_path / "dataset"
        test_dir.mkdir()

        # Should not raise
        EvaluationValidator.validate_ground_truth_file(test_dir)

    def test_dataset_name_string_is_allowed(self):
        """Registered benchmark or dataset names should pass validation."""
        EvaluationValidator.validate_ground_truth_file("cafa5")

    def test_nonexistent_tsv_file(self):
        """Test validation fails for non-existent TSV file."""
        with pytest.raises(click.BadParameter, match="does not exist"):
            EvaluationValidator.validate_ground_truth_file("/nonexistent/file.tsv")
    
    def test_nonexistent_path(self):
        """Test validation fails for non-existent path."""
        with pytest.raises(click.BadParameter, match="does not exist"):
            EvaluationValidator.validate_ground_truth_file("/nonexistent/dataset")
    
    def test_invalid_type(self):
        """Test validation fails for invalid input type."""
        with pytest.raises(click.BadParameter, match="must be a file path"):
            EvaluationValidator.validate_ground_truth_file(123)  # type: ignore


class TestValidateIAFile:
    """Tests for validate_ia_file method."""
    
    def test_valid_ia_file(self, tmp_path):
        """Test validation passes for existing IA file."""
        test_file = tmp_path / "ia.txt"
        test_file.write_text("GO:0008150\t0.5\n")
        
        # Should not raise
        EvaluationValidator.validate_ia_file(str(test_file))
    
    def test_valid_ia_file_path_object(self, tmp_path):
        """Test validation passes for Path object."""
        test_file = tmp_path / "ia.txt"
        test_file.write_text("GO:0008150\t0.5\n")
        
        # Should not raise
        EvaluationValidator.validate_ia_file(test_file)
    
    def test_nonexistent_ia_file(self):
        """Test validation fails for non-existent IA file."""
        with pytest.raises(click.BadParameter, match="does not exist"):
            EvaluationValidator.validate_ia_file("/nonexistent/ia.txt")


class TestValidateRelations:
    """Tests for validate_relations method."""
    
    def test_valid_single_relation(self):
        """Test validation passes for single valid relation."""
        result = EvaluationValidator.validate_relations("is_a")
        assert result == ["is_a"]
    
    def test_valid_multiple_relations(self):
        """Test validation passes for multiple valid relations."""
        result = EvaluationValidator.validate_relations("is_a,part_of")
        assert result == ["is_a", "part_of"]
    
    def test_valid_relations_with_spaces(self):
        """Test validation handles whitespace correctly."""
        result = EvaluationValidator.validate_relations("is_a , part_of ")
        assert result == ["is_a", "part_of"]
    
    def test_invalid_relation(self):
        """Test validation fails for invalid relation."""
        with pytest.raises(click.BadParameter, match="Invalid relation: invalid_rel"):
            EvaluationValidator.validate_relations("invalid_rel")
    
    def test_mixed_valid_invalid_relations(self):
        """Test validation fails if any relation is invalid."""
        with pytest.raises(click.BadParameter, match="Invalid relation"):
            EvaluationValidator.validate_relations("is_a,invalid_rel")


class TestValidatePropagateMode:
    """Tests for validate_propagate_mode method."""
    
    def test_valid_max_mode(self):
        """Test validation passes for 'max' mode."""
        # Should not raise
        EvaluationValidator.validate_propagate_mode("max")
    
    def test_valid_fill_mode(self):
        """Test validation passes for 'fill' mode."""
        # Should not raise
        EvaluationValidator.validate_propagate_mode("fill")
    
    def test_invalid_mode(self):
        """Test validation fails for invalid propagation mode."""
        with pytest.raises(click.BadParameter, match="Invalid propagation mode: invalid"):
            EvaluationValidator.validate_propagate_mode("invalid")


class TestValidateNorm:
    """Tests for validate_norm method."""
    
    def test_valid_cafa_norm(self):
        """Test validation passes for 'cafa' normalization."""
        # Should not raise
        EvaluationValidator.validate_norm("cafa")
    
    def test_valid_pred_norm(self):
        """Test validation passes for 'pred' normalization."""
        # Should not raise
        EvaluationValidator.validate_norm("pred")
    
    def test_invalid_norm(self):
        """Test validation fails for invalid normalization method."""
        with pytest.raises(click.BadParameter, match="Invalid normalization method: invalid"):
            EvaluationValidator.validate_norm("invalid")


class TestValidateGoOboVersion:
    """Tests for validate_go_obo_version method."""
    
    def test_valid_version_format(self):
        """Test validation passes for valid date format."""
        # Should not raise
        EvaluationValidator.validate_go_obo_version("2023-07-01")
        EvaluationValidator.validate_go_obo_version("2024-01-15")
        EvaluationValidator.validate_go_obo_version("2025-12-31")
    
    def test_invalid_version_format(self):
        """Test validation fails for invalid date format."""
        with pytest.raises(click.BadParameter, match="Invalid GO OBO version"):
            EvaluationValidator.validate_go_obo_version("2023/07/01")
    
    def test_invalid_version_partial(self):
        """Test validation fails for partial date."""
        with pytest.raises(click.BadParameter, match="Invalid GO OBO version"):
            EvaluationValidator.validate_go_obo_version("2023-07")
    
    def test_invalid_version_text(self):
        """Test validation fails for text version."""
        with pytest.raises(click.BadParameter, match="Invalid GO OBO version"):
            EvaluationValidator.validate_go_obo_version("latest")
    
    def test_empty_version(self):
        """Test validation fails for empty version."""
        with pytest.raises(click.BadParameter, match="Invalid GO OBO version"):
            EvaluationValidator.validate_go_obo_version("")


class TestValidateGoOboFile:
    """Tests for validate_go_obo_file method."""
    
    def test_valid_obo_file(self, tmp_path):
        """Test validation passes for existing OBO file."""
        test_file = tmp_path / "go.obo"
        test_file.write_text("[Term]\nid: GO:0008150\n")
        
        # Should not raise
        EvaluationValidator.validate_go_obo_file(str(test_file))
    
    def test_valid_obo_file_path_object(self, tmp_path):
        """Test validation passes for Path object."""
        test_file = tmp_path / "go.obo"
        test_file.write_text("[Term]\nid: GO:0008150\n")
        
        # Should not raise
        EvaluationValidator.validate_go_obo_file(test_file)
    
    def test_nonexistent_obo_file(self):
        """Test validation fails for non-existent OBO file."""
        with pytest.raises(click.BadParameter, match="does not exist"):
            EvaluationValidator.validate_go_obo_file("/nonexistent/go.obo")


class TestCommonValidations:
    """Tests for common_validations method."""
    
    def test_valid_all_parameters(self, tmp_path):
        """Test validation passes when all parameters are valid."""
        ia_file = tmp_path / "ia.txt"
        ia_file.write_text("GO:0008150\t0.5\n")
        
        go_obo = tmp_path / "go.obo"
        go_obo.write_text("[Term]\nid: GO:0008150\n")
        
        output_file = tmp_path / "output.tsv"
        
        # Should not raise
        EvaluationValidator.common_validations(
            ia_file=str(ia_file),
            go_obo=str(go_obo),
            go_obo_version=None,
            valid_rel="is_a,part_of",
            propagate_mode="max",
            norm="cafa",
            output_file=str(output_file)
        )
    
    def test_valid_with_go_version_instead_of_file(self, tmp_path):
        """Test validation passes with go_obo_version instead of go_obo."""
        ia_file = tmp_path / "ia.txt"
        ia_file.write_text("GO:0008150\t0.5\n")
        
        output_file = tmp_path / "output.tsv"
        
        # Should not raise
        EvaluationValidator.common_validations(
            ia_file=str(ia_file),
            go_obo=None,
            go_obo_version="2023-07-01",
            valid_rel="is_a",
            propagate_mode="fill",
            norm="pred",
            output_file=str(output_file)
        )
    
    def test_missing_both_go_obo_and_version_for_evaluate(self, tmp_path):
        """Test validation fails for evaluate command when neither go_obo nor go_obo_version provided."""
        ground_truth_file = tmp_path / "ground_truth.tsv"
        ground_truth_file.write_text("T1\tGO:0008150\n")
        ia_file = tmp_path / "ia.txt"
        ia_file.write_text("GO:0008150\t0.5\n")
        
        # For evaluate command, should raise when both are None
        with pytest.raises(click.BadParameter, match="Either --go-obo or --go-obo-version must be provided"):
            EvaluationValidator.validate_evaluate_param(
                ground_truth=str(ground_truth_file),
                ia_file=str(ia_file),
                go_obo=None,
                go_obo_version=None,
                valid_rel="is_a",
                propagate_mode="max",
                norm="cafa",
                output_file="output.tsv"
            )
    
    def test_missing_both_go_obo_and_version_for_benchmark(self, tmp_path):
        """Test validation passes for benchmark when neither go_obo nor go_obo_version provided (uses bundled files)."""
        ia_file = tmp_path / "ia.txt"
        ia_file.write_text("GO:0008150\t0.5\n")
        
        # For benchmark command (common_validations only), should pass when both are None
        EvaluationValidator.common_validations(
            ia_file=str(ia_file),
            go_obo=None,
            go_obo_version=None,
            valid_rel="is_a",
            propagate_mode="max",
            norm="cafa",
            output_file="output.tsv"
        )
    
    def test_invalid_relation_in_common(self, tmp_path):
        """Test validation fails for invalid relation."""
        ia_file = tmp_path / "ia.txt"
        ia_file.write_text("GO:0008150\t0.5\n")
        
        with pytest.raises(click.BadParameter, match="Invalid relation"):
            EvaluationValidator.common_validations(
                ia_file=str(ia_file),
                go_obo=None,
                go_obo_version="2023-07-01",
                valid_rel="invalid_rel",
                propagate_mode="max",
                norm="cafa",
                output_file="output.tsv"
            )
    
    def test_nonexistent_ia_file_in_common(self):
        """Test validation fails for non-existent IA file."""
        with pytest.raises(click.BadParameter, match="does not exist"):
            EvaluationValidator.common_validations(
                ia_file="/nonexistent/ia.txt",
                go_obo=None,
                go_obo_version="2023-07-01",
                valid_rel="is_a",
                propagate_mode="max",
                norm="cafa",
                output_file="output.tsv"
            )


class TestValidateEvaluateParam:
    """Tests for validate_evaluate_param method."""
    
    def test_valid_evaluate_params(self, tmp_path):
        """Test validation passes for valid evaluate parameters."""
        ground_truth = tmp_path / "ground_truth.tsv"
        ground_truth.write_text("protein1\tGO:0008150\n")
        
        ia_file = tmp_path / "ia.txt"
        ia_file.write_text("GO:0008150\t0.5\n")
        
        go_obo = tmp_path / "go.obo"
        go_obo.write_text("[Term]\nid: GO:0008150\n")
        
        # Should not raise
        EvaluationValidator.validate_evaluate_param(
            ground_truth=str(ground_truth),
            ia_file=str(ia_file),
            go_obo=str(go_obo),
            go_obo_version=None,
            valid_rel="is_a",
            propagate_mode="max",
            norm="cafa",
            output_file="output.tsv"
        )
    
    def test_invalid_ground_truth_in_evaluate(self):
        """Test validation fails for invalid ground truth in evaluate."""
        with pytest.raises(click.BadParameter, match="does not exist"):
            EvaluationValidator.validate_evaluate_param(
                ground_truth="/nonexistent/ground_truth.tsv",
                ia_file=None,
                go_obo=None,
                go_obo_version="2023-07-01",
                valid_rel="is_a",
                propagate_mode="max",
                norm="cafa",
                output_file="output.tsv"
            )


class TestValidateBenchmarkParam:
    """Tests for validate_benchmark_param method."""
    
    def test_valid_benchmark_params(self, tmp_path):
        """Test validation passes for valid benchmark parameters."""
        ia_file = tmp_path / "ia.txt"
        ia_file.write_text("GO:0008150\t0.5\n")
        
        # Should not raise
        EvaluationValidator.validate_benchmark_param(
            ia_file=str(ia_file),
            go_obo=None,
            go_obo_version="2023-07-01",
            valid_rel="is_a,part_of",
            propagate_mode="fill",
            norm="pred",
            output_file="output.tsv"
        )
    
    def test_invalid_propagate_mode_in_benchmark(self, tmp_path):
        """Test validation fails for invalid propagate mode in benchmark."""
        ia_file = tmp_path / "ia.txt"
        ia_file.write_text("GO:0008150\t0.5\n")
        
        with pytest.raises(click.BadParameter, match="Invalid propagation mode"):
            EvaluationValidator.validate_benchmark_param(
                ia_file=str(ia_file),
                go_obo=None,
                go_obo_version="2023-07-01",
                valid_rel="is_a",
                propagate_mode="invalid",
                norm="cafa",
                output_file="output.tsv"
            )
