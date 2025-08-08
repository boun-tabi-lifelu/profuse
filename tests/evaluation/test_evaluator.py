from os import path

import cafaeval
import pytest
import pandas as pd
import tempfile
import json
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
from profuse.evaluation.data import BenchmarkDataset

from profuse.evaluation.evaluator import Evaluator
from profuse.evaluation.cafa_configs import CAFA_DEFAULTS, CafaConfigs


class TestEvaluator:
    """Test the Evaluator class functionality."""

    def test_cafa(self, sample_predictions, temp_ground_truth_file):
        evaluator = Evaluator(
            predictions_dir="aaa",
            ground_truth_file="/Users/Lenovo/Desktop/lab/profuse/data/cafa5/ground_truth.tsv",
            cafa_kwargs={"th_step": 0.01, "norm": "cafa", "prop": "max", "ia": CAFA_DEFAULTS.IA_PATH}
        )
        pa = Path("/Users/Lenovo/Desktop/lab/profuse/data/cafa5/predictions.tsv")
        df = evaluator._load_file_with_extension(pa)
        evaluator._evaluate_with_cafa(df, evaluator.ground_truth,metrics=['Fmax', 'AUPR', 'FTau'])



    @pytest.fixture
    def sample_predictions(self):
        """Sample prediction data."""
        return pd.DataFrame({
            'protein_id': ['P00533', 'P00533', 'A0A009IHW8', 'A0A009IHW8'],
            'go_term_id': ['GO:0003674', 'GO:0008150', 'GO:0005622', 'GO:0008152'],
            'probability': [0.95, 0.87, 0.92, 0.78]
        })
    
    @pytest.fixture
    def temp_predictions_dir(self, tmp_path, sample_predictions):
        """Create a temporary predictions directory with sample data."""
        pred_dir = tmp_path / "predictions"
        pred_dir.mkdir()
        
        # Create CSV prediction file
        csv_file = pred_dir / "model1.csv"
        sample_predictions.to_csv(csv_file, index=False)
        
        # Create TSV prediction file
        tsv_file = pred_dir / "model2.tsv"
        sample_predictions.to_csv(tsv_file, sep='\t', index=False)
        
        return pred_dir
    
    def test_evaluator_init_with_ground_truth_file(self, temp_predictions_dir, temp_ground_truth_file):
        """Test Evaluator initialization with ground truth file."""
        evaluator = Evaluator(
            predictions_dir=str(temp_predictions_dir),
            ground_truth_file=str(temp_ground_truth_file)
        )
        
        assert evaluator.predictions_dir == temp_predictions_dir
        assert evaluator.ground_truth is not None
        assert len(evaluator.ground_truth) == 3
        assert evaluator.go_obo == CAFA_DEFAULTS.GO_OBO_PATH
        assert evaluator.cafa_kwargs == {}
    
    def test_evaluator_init_with_dataset(self, temp_predictions_dir):
        """Test Evaluator initialization with dataset name."""
        with patch('profuse.evaluation.data.BenchmarkDataset.__init__', return_value=None):
            # Create the instance and set ground_truth manually
            mock_gt = pd.DataFrame({
                'protein_id': ['P00533'],
                'go_term_id': ['GO:0003674']
            })
            # Patch Evaluator to use our instance
            with patch('profuse.evaluation.evaluator.BenchmarkDataset', autospec=True) as mock_cls:
                instance = BenchmarkDataset('pdbch')
                instance.ground_truth = mock_gt
                mock_cls.return_value = instance
                evaluator = Evaluator(
                    predictions_dir=str(temp_predictions_dir),
                    ground_truth_dataset="pdbch"
                )
                assert evaluator.predictions_dir == temp_predictions_dir
                assert evaluator.ground_truth is not None
                assert len(evaluator.ground_truth) == 1
                assert evaluator.go_obo == CAFA_DEFAULTS.GO_OBO_PATH
                assert evaluator.cafa_kwargs == {}

    def test_evaluator_init_missing_ground_truth(self, temp_predictions_dir):
        """Test Evaluator initialization without ground truth raises error."""
        with pytest.raises(ValueError, match="Either ground_truth_file or ground_truth_dataset must be provided"):
            Evaluator(predictions_dir=str(temp_predictions_dir))
    
    def test_evaluator_init_with_custom_go_obo(self, temp_predictions_dir, temp_ground_truth_file):
        """Test Evaluator initialization with custom GO OBO file."""
        custom_obo = Path("/path/to/custom.obo")
        evaluator = Evaluator(
            predictions_dir=str(temp_predictions_dir),
            ground_truth_file=str(temp_ground_truth_file),
            go_obo=custom_obo
        )
        
        assert evaluator.go_obo == custom_obo

    def test_evaluator_init_with_cafa_kwargs(self, temp_predictions_dir, temp_ground_truth_file):
        """Test Evaluator initialization with CAFA kwargs."""
        cafa_kwargs = {"th_step": 0.01, "norm": "cafa"}
        evaluator = Evaluator(
            predictions_dir=str(temp_predictions_dir),
            ground_truth_file=str(temp_ground_truth_file),
            cafa_kwargs=cafa_kwargs
        )
        
        assert evaluator.cafa_kwargs == cafa_kwargs
    
    def test_load_file_with_extension_csv(self, tmp_path):
        """Test loading CSV file."""
        csv_file = tmp_path / "test.csv"
        df = pd.DataFrame({'col1': [1, 2], 'col2': ['a', 'b']})
        df.to_csv(csv_file, index=False)
        
        loaded_df = Evaluator._load_file_with_extension(csv_file)
        assert isinstance(loaded_df, pd.DataFrame)
        assert len(loaded_df) == 2
    
    def test_load_file_with_extension_tsv(self, tmp_path):
        """Test loading TSV file."""
        tsv_file = tmp_path / "test.tsv"
        df = pd.DataFrame({'col1': [1, 2], 'col2': ['a', 'b']})
        df.to_csv(tsv_file, sep='\t', index=False)
        
        loaded_df = Evaluator._load_file_with_extension(tsv_file)
        assert isinstance(loaded_df, pd.DataFrame)
        assert len(loaded_df) == 2
    
    def test_load_file_with_extension_unsupported(self, tmp_path):
        """Test loading unsupported file format raises error."""
        txt_file = tmp_path / "test.txt"
        txt_file.write_text("test")
        
        with pytest.raises(ValueError, match="Unsupported file extension"):
            Evaluator._load_file_with_extension(txt_file)
    
    def test_write_pred_to_cafa_valid(self, tmp_path, sample_predictions):
        """Test writing predictions to CAFA format with valid data."""
        output_file = tmp_path / "predictions.tsv"
        
        Evaluator._write_pred_to_cafa(sample_predictions, output_file)
        
        assert output_file.exists()
        # Check that file was written without header
        content = output_file.read_text()
        lines = content.strip().split('\n')
        assert len(lines) == 4  # 4 data rows
        assert not lines[0].startswith('protein_id')  # No header
    
    def test_write_pred_to_cafa_invalid_columns(self, tmp_path):
        """Test writing predictions with invalid column count."""
        invalid_df = pd.DataFrame({
            'protein_id': ['P00533'],
            'go_term_id': ['GO:0003674']
            # Missing probability column
        })
        output_file = tmp_path / "predictions.tsv"
        
        with pytest.raises(AssertionError, match="Prediction DataFrame must have 3 columns"):
            Evaluator._write_pred_to_cafa(invalid_df, output_file)
    
    def test_write_pred_to_cafa_empty(self, tmp_path):
        """Test writing predictions with empty DataFrame."""
        empty_df = pd.DataFrame(columns=['protein_id', 'go_term_id', 'probability'])
        output_file = tmp_path / "predictions.tsv"
        
        with pytest.raises(AssertionError, match="Prediction DataFrame must have at least one row"):
            Evaluator._write_pred_to_cafa(empty_df, output_file)
    
    def test_write_pred_to_cafa_missing_values(self, tmp_path):
        """Test writing predictions with missing values."""
        df_with_nulls = pd.DataFrame({
            'protein_id': ['P00533', None],
            'go_term_id': ['GO:0003674', 'GO:0008150'],
            'probability': [0.95, 0.87]
        })
        output_file = tmp_path / "predictions.tsv"
        
        with pytest.raises(AssertionError, match="Prediction DataFrame must not have any missing values"):
            Evaluator._write_pred_to_cafa(df_with_nulls, output_file)
    
    def test_write_gt_to_cafa_valid(self, tmp_path, sample_ground_truth):
        """Test writing ground truth to CAFA format with valid data."""
        output_file = tmp_path / "ground_truth.tsv"
        gt_df = pd.read_csv(sample_ground_truth, sep='\t')
        Evaluator._write_gt_to_cafa(gt_df, output_file)
        assert output_file.exists()
        # Check that file was written without header and duplicates removed
        content = output_file.read_text()
        lines = content.strip().split('\n')
        assert len(lines) == 2  # 2 unique data rows
        assert not lines[0].startswith('protein_id')  # No header
    
    def test_write_gt_to_cafa_invalid_columns(self, tmp_path):
        """Test writing ground truth with invalid column count."""
        invalid_df = pd.DataFrame({
            'protein_id': ['P00533'],
            'go_term_id': ['GO:0003674'],
            'extra_col': ['extra']  # Extra column
        })
        output_file = tmp_path / "ground_truth.tsv"
        
        with pytest.raises(AssertionError, match="Ground Truth DataFrame must have 2 columns"):
            Evaluator._write_gt_to_cafa(invalid_df, output_file)
    
    def test_write_gt_to_cafa_empty(self, tmp_path):
        """Test writing ground truth with empty DataFrame."""
        empty_df = pd.DataFrame(columns=['protein_id', 'go_term_id'])
        output_file = tmp_path / "ground_truth.tsv"
        
        with pytest.raises(AssertionError, match="Ground Truth DataFrame must have at least one row"):
            Evaluator._write_gt_to_cafa(empty_df, output_file)

    @patch('profuse.evaluation.evaluator.cafa_eval')
    def test_evaluate_with_cafa_success(self, mock_cafa_eval, temp_predictions_dir, temp_ground_truth_file, sample_predictions, sample_ground_truth):
        """Test CAFA evaluation with successful results."""

        mock_df_f = pd.DataFrame({
            'f': [0.5, 0.5, 0.5]
        })

        index = pd.MultiIndex.from_tuples([
            ('model.tsv', 'biological_process',0.01),
            ('model.tsv', 'cellular_component',0.01),
            ('model.tsv', 'molecular_function',0.01)
        ], names=['filename', 'ns','tau'])
        mock_df_f.index = index

        mock_df_s = pd.DataFrame({
            's': [0.0, 0.0, 0.0]
        })
        mock_df_s.index = index

        mock_best = {
            'f': mock_df_f,
            's': mock_df_s
        }
        mock_cafa_eval.return_value = (None, mock_best)

        evaluator = Evaluator(
            predictions_dir=str(temp_predictions_dir),
            ground_truth_file=str(temp_ground_truth_file)
        )
        gt_df = pd.read_csv(sample_ground_truth, sep='\t')
        result = evaluator._evaluate_with_cafa(sample_predictions, gt_df)

        assert 'Fmax' in result
        assert result['Fmax'] == {('biological_process', 0.01): 0.5, ('cellular_component', 0.01): 0.5,
                                  ('molecular_function', 0.01): 0.5}

        assert 'Smin' in result
        assert result['Smin'] == {('biological_process', 0.01): 0.0, ('cellular_component', 0.01): 0.0,
                                  ('molecular_function', 0.01): 0.0}
        mock_cafa_eval.assert_called_once()

    @patch('profuse.evaluation.evaluator.cafa_eval')
    def test_evaluate_with_cafa_custom_metrics(self, mock_cafa_eval, temp_predictions_dir, temp_ground_truth_file, sample_predictions, sample_ground_truth):
        """Test CAFA evaluation with custom metrics."""

        mock_df_w_f = pd.DataFrame({
            'f_w': [0.5, 1.0, 0.5]
        })

        index = pd.MultiIndex.from_tuples([
            ('model.tsv', 'biological_process', 0.01),
            ('model.tsv', 'cellular_component', 0.01),
            ('model.tsv', 'molecular_function', 0.01)
        ], names=['filename', 'ns', 'tau'])
        mock_df_w_f.index = index

        mock_df_w_s = pd.DataFrame({
            's_w': [0.08, 0.08, 0.04]
        })
        mock_df_w_s.index = index

        mock_best = {
            'f': mock_df_w_f,
            's': mock_df_w_s
        }
        mock_cafa_eval.return_value = (None, mock_best)
        evaluator = Evaluator(
            predictions_dir=str(temp_predictions_dir),
            ground_truth_file=str(temp_ground_truth_file), 
            cafa_kwargs={"th_step": 0.01, "norm": "cafa", "prop": "max", "ia": "../../data/cafa5/IA.txt"}
        )
        gt_df = pd.read_csv(sample_ground_truth, sep='\t')
        result = evaluator._evaluate_with_cafa(sample_predictions, gt_df, metrics=['wFmax', 'wSmin'])

        assert 'wFmax' in result
        assert result['wFmax'] == {('biological_process', 0.01): 0.5, ('cellular_component', 0.01): 1.0, ('molecular_function', 0.01): 0.5}
        assert 'wSmin' in result
        assert result['wSmin'] == {('biological_process', 0.01): 0.08, ('cellular_component', 0.01): 0.08, ('molecular_function', 0.01): 0.04}

    def test_evaluate_with_all_cafa_metrics_real(self, temp_predictions_dir, temp_ground_truth_file, sample_predictions, sample_ground_truth):
        """Test Evaluator with all CAFA metrics from CafaConfigs.CAFA_METRIC_CHOICES using the real function (no patch)."""
        all_metrics = list(CafaConfigs.CAFA_METRIC_CHOICES.keys())
        evaluator = Evaluator(
            predictions_dir=str(temp_predictions_dir),
            ground_truth_file=str(temp_ground_truth_file),
            cafa_kwargs={"th_step": 0.01, "norm": "cafa", "prop": "max", "ia": CAFA_DEFAULTS.IA_PATH}
        )
        gt_df = pd.read_csv(sample_ground_truth, sep='\t')
        # This will run the real CAFA evaluation function
        try:
            result = evaluator._evaluate_with_cafa(sample_predictions, gt_df, metrics=all_metrics)
        except Exception as e:
            pytest.fail(f"CAFA evaluation failed for one or more metrics: {e}")
        # Check that all metric keys are present in the result
        for metric in all_metrics:
            assert metric in result, f"Missing metric: {metric}"


    @patch('profuse.evaluation.evaluator.cafa_eval')
    def test_evaluate_with_cafa_custom_output_dir(self, mock_cafa_eval, tmp_path, temp_predictions_dir, temp_ground_truth_file, sample_predictions, sample_ground_truth):
        """Test CAFA evaluation with custom output directory."""
        # Mock CAFA evaluation results
        index = pd.MultiIndex.from_tuples([
            ('model.tsv', 'biological_process', 0.01),
            ('model.tsv', 'cellular_component', 0.01),
            ('model.tsv', 'molecular_function', 0.01)
        ], names=['filename', 'ns', 'tau'])
        mock_df_f = pd.DataFrame({'f': [0.85, 0.85, 0.85]}, index=index)
        mock_df_s = pd.DataFrame({'s': [0.0, 0.0, 0.0]}, index=index)
        mock_best = {'f': mock_df_f, 's': mock_df_s}
        mock_cafa_eval.return_value = (None, mock_best)
        custom_output_dir = tmp_path / "cafa_output"
        evaluator = Evaluator(
            predictions_dir=str(temp_predictions_dir),
            ground_truth_file=str(temp_ground_truth_file)
        )
        gt_df = pd.read_csv(sample_ground_truth, sep='\t')
        result = evaluator._evaluate_with_cafa(sample_predictions, gt_df, output_dir=str(custom_output_dir))
        assert custom_output_dir.exists()
        assert (custom_output_dir / "ground_truth.tsv").exists()
        assert (custom_output_dir / "preds" / "model.tsv").exists()
    
    @patch('profuse.evaluation.metrics.evaluate_predictions')
    @patch('profuse.evaluation.evaluator.cafa_eval')
    def test_evaluate_all_models_success(self, mock_cafa_eval, mock_profuse_eval, temp_predictions_dir, temp_ground_truth_file):
        """Test evaluating all models successfully."""
        # Mock Profuse evaluation results
        mock_profuse_eval.return_value = {
            'fmax': 0.85,
            'aupr': 0.78,
            'auc': 0.92
        }
        
        # Mock CAFA evaluation results
        index = pd.MultiIndex.from_tuples([
            ('model1.csv', 'biological_process', 0.01),
            ('model1.csv', 'cellular_component', 0.01),
            ('model1.csv', 'molecular_function', 0.01),
            ('model2.tsv', 'biological_process', 0.01),
            ('model2.tsv', 'cellular_component', 0.01),
            ('model2.tsv', 'molecular_function', 0.01)
        ], names=['filename', 'ns', 'tau'])
        mock_df_f = pd.DataFrame({'f': [0.87, 0.87, 0.87, 0.87, 0.87, 0.87]}, index=index)
        mock_df_s = pd.DataFrame({'s': [0.15, 0.15, 0.15, 0.15, 0.15, 0.15]}, index=index)
        mock_best = {'f': mock_df_f, 's': mock_df_s}
        mock_cafa_eval.return_value = (None, mock_best)
        
        evaluator = Evaluator(
            predictions_dir=str(temp_predictions_dir),
            ground_truth_file=str(temp_ground_truth_file)
        )
        
        results = evaluator.evaluate_all_models()
        
        assert 'model1' in results
        assert 'model2' in results
        
        # Check that both Profuse and CAFA metrics are included
        model1_results = results['model1']
        assert 'fmax' in model1_results  # Profuse metric
        assert 'Fmax' in model1_results  # CAFA metric
        assert 'Smin' in model1_results  # CAFA metric
    
    @patch('profuse.evaluation.metrics.evaluate_predictions')
    @patch('profuse.evaluation.evaluator.cafa_eval')
    def test_evaluate_all_models_custom_metrics(self, mock_cafa_eval, mock_profuse_eval, temp_predictions_dir, temp_ground_truth_file):
        """Test evaluating all models with custom CAFA metrics."""
        # Mock Profuse evaluation results
        mock_profuse_eval.return_value = {'fmax': 0.85}
        
        # Mock CAFA evaluation results
        index = pd.MultiIndex.from_tuples([
            ('model1.csv', 'biological_process', 0.01),
            ('model1.csv', 'cellular_component', 0.01),
            ('model1.csv', 'molecular_function', 0.01)
        ], names=['filename', 'ns', 'tau'])
        mock_df_w_f = pd.DataFrame({'f_w': [0.90, 0.90, 0.90]}, index=index)
        mock_df_w_s = pd.DataFrame({'s_w': [0.08, 0.08, 0.08]}, index=index)
        mock_best = {'f': mock_df_w_f, 's': mock_df_w_s}
        mock_cafa_eval.return_value = (None, mock_best)
        
        evaluator = Evaluator(
            predictions_dir=str(temp_predictions_dir),
            ground_truth_file=str(temp_ground_truth_file), 
            cafa_kwargs={"th_step": 0.01, "norm": "cafa", "prop": "max", "ia": CAFA_DEFAULTS.IA_PATH}
        )
        
        results = evaluator.evaluate_all_models(metrics=['wFmax', 'wSmin'])
        
        # Check that only requested CAFA metrics are included
        model1_results = results['model1']
        assert 'fmax' in model1_results  # Profuse metric
        assert 'wFmax' in model1_results  # CAFA metric
        assert 'wSmin' in model1_results  # CAFA metric
        assert 'Fmax' not in model1_results  # Not requested
        assert 'Smin' not in model1_results  # Not requested
    
    def test_evaluate_all_models_no_files(self, temp_predictions_dir, temp_ground_truth_file):
        """Test evaluating all models when no prediction files exist."""
        # Remove all prediction files
        for file in temp_predictions_dir.glob("*"):
            file.unlink()
        
        evaluator = Evaluator(
            predictions_dir=str(temp_predictions_dir),
            ground_truth_file=str(temp_ground_truth_file)
        )
        
        results = evaluator.evaluate_all_models()
        assert results == {}
    
    def test_print_results(self, capsys):
        """Test printing results."""
        results = {
            'model1': {'fmax': 0.85, 'Fmax': 0.87},
            'model2': {'fmax': 0.82, 'Fmax': 0.84}
        }
        
        Evaluator.print_results(results)
        
        captured = capsys.readouterr()
        assert 'model1:' in captured.out
        assert 'model2:' in captured.out
        assert 'fmax: 0.8500' in captured.out
        assert 'Fmax: 0.8700' in captured.out
    
    def test_save_results(self, tmp_path):
        """Test saving results to JSON file."""
        results = {
            'model1': {'fmax': 0.85, 'Fmax': 0.87},
            'model2': {'fmax': 0.82, 'Fmax': 0.84}
        }
        
        output_file = tmp_path / "results.json"
        
        Evaluator.save_results(results, output_file)
        
        assert output_file.exists()
        
        # Check JSON content
        with open(output_file, 'r') as f:
            saved_results = json.load(f)
        
        assert saved_results == results
    
    def test_save_results_creates_directory(self, tmp_path):
        """Test that save_results creates parent directories."""
        results = {'model1': {'fmax': 0.85}}
        
        output_file = tmp_path / "nested" / "dir" / "results.json"
        
        Evaluator.save_results(results, output_file)
        
        assert output_file.exists()
        assert output_file.parent.exists()


class TestEvaluatorEdgeCases:
    """Test edge cases and error conditions for Evaluator."""
    
    def test_evaluator_with_none_cafa_kwargs(self, tmp_path):
        """Test Evaluator initialization with None cafa_kwargs."""
        # Create minimal test files
        pred_dir = tmp_path / "predictions"
        pred_dir.mkdir()
        
        gt_file = tmp_path / "ground_truth.csv"
        pd.DataFrame({'protein_id': ['P00533'], 'go_term_id': ['GO:0003674']}).to_csv(gt_file, index=False)
        
        evaluator = Evaluator(
            predictions_dir=str(pred_dir),
            ground_truth_file=str(gt_file),
            cafa_kwargs=None
        )
        
        assert evaluator.cafa_kwargs == {}
    
    def test_evaluator_with_empty_predictions_dir(self, tmp_path):
        """Test Evaluator with empty predictions directory."""
        pred_dir = tmp_path / "predictions"
        pred_dir.mkdir()
        
        gt_file = tmp_path / "ground_truth.csv"
        pd.DataFrame({'protein_id': ['P00533'], 'go_term_id': ['GO:0003674']}).to_csv(gt_file, index=False)
        
        evaluator = Evaluator(
            predictions_dir=str(pred_dir),
            ground_truth_file=str(gt_file)
        )
        
        results = evaluator.evaluate_all_models()
        assert results == {}
    
    def test_evaluator_with_mixed_file_formats(self, tmp_path):
        """Test Evaluator with mixed CSV and TSV files."""
        pred_dir = tmp_path / "predictions"
        pred_dir.mkdir()
        
        # Create CSV file
        csv_file = pred_dir / "model1.csv"
        pd.DataFrame({
            'protein_id': ['P00533'],
            'go_term_id': ['GO:0003674'],
            'probability': [0.95]
        }).to_csv(csv_file, index=False)
        
        # Create TSV file
        tsv_file = pred_dir / "model2.tsv"
        pd.DataFrame({
            'protein_id': ['A0A009IHW8'],
            'go_term_id': ['GO:0005622'],
            'probability': [0.87]
        }).to_csv(tsv_file, sep='\t', index=False)
        
        gt_file = tmp_path / "ground_truth.csv"
        pd.DataFrame({
            'protein_id': ['P00533', 'A0A009IHW8'],
            'go_term_id': ['GO:0003674', 'GO:0005622']
        }).to_csv(gt_file, index=False)
        
        evaluator = Evaluator(
            predictions_dir=str(pred_dir),
            ground_truth_file=str(gt_file)
        )
        
        # Should process both files
        assert len(list(pred_dir.glob("*.csv"))) == 1
        assert len(list(pred_dir.glob("*.tsv"))) == 1
    
    def test_evaluator_with_duplicate_ground_truth(self, tmp_path):
        """Test Evaluator with duplicate entries in ground truth."""
        pred_dir = tmp_path / "predictions"
        pred_dir.mkdir()
        
        # Create ground truth with duplicates
        gt_file = tmp_path / "ground_truth.csv"
        gt_data = pd.DataFrame({
            'protein_id': ['P00533', 'P00533', 'A0A009IHW8'],
            'go_term_id': ['GO:0003674', 'GO:0003674', 'GO:0005622']  # Duplicate entry
        })
        gt_data.to_csv(gt_file, index=False)
        
        # Create prediction file
        pred_file = pred_dir / "model.csv"
        pd.DataFrame({
            'protein_id': ['P00533'],
            'go_term_id': ['GO:0003674'],
            'probability': [0.95]
        }).to_csv(pred_file, index=False)
        
        evaluator = Evaluator(
            predictions_dir=str(pred_dir),
            ground_truth_file=str(gt_file)
        )
        
        # Should handle duplicates gracefully
        assert len(evaluator.ground_truth) == 3  # Original data
        # The _write_gt_to_cafa method should remove duplicates
        out_tsv = tmp_path / "gt.tsv"
        Evaluator._write_gt_to_cafa(gt_data, out_tsv)
        with open(out_tsv) as f:
            content = f.read()
        lines = content.strip().split('\n')
        assert len(lines) == 2  # 2 unique data rows
        assert lines[0] == "P00533\tGO:0003674"
        assert lines[1] == "A0A009IHW8\tGO:0005622"


    def test_evaluate_with_cafa_empty_predictions(self, temp_ground_truth_file):
        """Test CAFA evaluation with empty predictions (should raise)."""
        evaluator = Evaluator(
            predictions_dir="/tmp",  # Not used
            ground_truth_file=str(temp_ground_truth_file)
        )
        empty_pred = pd.DataFrame(columns=['protein_id', 'go_term_id', 'probability'])
        gt = evaluator.ground_truth
        with pytest.raises(AssertionError, match="at least one row"):
            evaluator._write_pred_to_cafa(empty_pred, Path("/tmp/pred.tsv"))

    def test_evaluate_with_cafa_perfect_match(self, temp_ground_truth_file):
        """Test CAFA evaluation with perfect match predictions."""
        evaluator = Evaluator(
            predictions_dir="/tmp",  # Not used
            ground_truth_file=str(temp_ground_truth_file)
        )
        gt = evaluator.ground_truth
        # Create perfect predictions (all ground truth, probability=1)
        perfect_pred = gt.copy()
        perfect_pred['probability'] = 1.0
        # Patch cafa_eval to return perfect scores
        with patch('profuse.evaluation.evaluator.cafa_eval') as mock_cafa_eval:
            index = pd.MultiIndex.from_tuples([
                ('model.tsv', 'biological_process', 0.01),
                ('model.tsv', 'cellular_component', 0.01),
                ('model.tsv', 'molecular_function', 0.01)
            ], names=['filename', 'ns', 'tau'])
            f_df = pd.DataFrame({'f': [1.0, 1.0, 1.0]}, index=index)
            s_df = pd.DataFrame({'s': [0.0, 0.0, 0.0]}, index=index)
            mock_best = {'f': f_df, 's': s_df}
            mock_cafa_eval.return_value = (None, mock_best)
            result = evaluator._evaluate_with_cafa(perfect_pred, gt)
            assert all(v == 1.0 for v in result['Fmax'].values())
            assert all(v == 0.0 for v in result['Smin'].values())

    def test_evaluate_with_cafa_random_predictions(self, temp_ground_truth_file):
        """Test CAFA evaluation with random predictions."""
        evaluator = Evaluator(
            predictions_dir="/tmp",  # Not used
            ground_truth_file=str(temp_ground_truth_file)
        )
        gt = evaluator.ground_truth
        import numpy as np
        # Create random predictions
        random_pred = gt.copy()
        random_pred['probability'] = np.random.rand(len(gt))
        # Patch cafa_eval to return random scores
        with patch('profuse.evaluation.evaluator.cafa_eval') as mock_cafa_eval:
            index = pd.MultiIndex.from_tuples([
                ('model.tsv', 'biological_process', 0.01),
                ('model.tsv', 'cellular_component', 0.01),
                ('model.tsv', 'molecular_function', 0.01)
            ], names=['filename', 'ns', 'tau'])
            f_df = pd.DataFrame({'f': [0.5, 0.6, 0.4]}, index=index)
            s_df = pd.DataFrame({'s': [0.2, 0.3, 0.1]}, index=index)
            mock_best = {'f': f_df, 's': s_df}
            mock_cafa_eval.return_value = (None, mock_best)
            result = evaluator._evaluate_with_cafa(random_pred, gt)
            assert set(result['Fmax'].values()) == {0.5, 0.6, 0.4}
            assert set(result['Smin'].values()) == {0.2, 0.3, 0.1}
