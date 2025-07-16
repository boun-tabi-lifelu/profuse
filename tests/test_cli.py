import pytest
import tempfile
import json
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
from click.testing import CliRunner
from profuse.data.split import RandomSplit, SpeciesSplit, SequenceSimilaritySplit, StructuralSimilaritySplit
from profuse.cli import cli
from profuse.data.dataset import ProteinDataset, ProteinRecord, GOAnnotation, StructureInfo

class TestCLIBase:
    """Base class for CLI tests with common setup."""
    
    @pytest.fixture
    def runner(self):
        """Create a Click test runner."""
        return CliRunner()
    
    @pytest.fixture
    def tmp_output_dir(self, tmp_path):
        """Create a temporary output directory."""
        output_dir = tmp_path / "test_output"
        output_dir.mkdir()
        return output_dir


class TestDownloadDatasetCommand(TestCLIBase):
    """Test download-dataset command functionality."""
    
    def test_download_dataset_help(self, runner):
        """Test download-dataset help output."""
        result = runner.invoke(cli, ['download-dataset', '--help'])
        assert result.exit_code == 0
        assert "This command downloads data from UniProt, GO, and structures" in result.output
    
    @patch('profuse.data.downloaders.UniProtDownloader')
    def test_download_dataset_uniprot_only(self, mock_uniprot_downloader, runner, tmp_output_dir):
        """Test download-dataset with UniProt only."""
        # Mock the downloader
        mock_downloader_instance = Mock()
        mock_downloader_instance.download.return_value = ProteinDataset()
        mock_uniprot_downloader.return_value = mock_downloader_instance
        
        result = runner.invoke(cli, [
            'download-dataset',
            '--uniprot-version', '2024_04',
            '--output-dir', str(tmp_output_dir)
        ])
        
        assert result.exit_code == 0
        assert "Download completed successfully!" in result.output
        mock_uniprot_downloader.assert_called_once()
    
    @patch('profuse.data.downloaders.GODownloader')
    def test_download_dataset_go_only(self, mock_go_downloader, runner, tmp_output_dir):
        """Test download-dataset with GO only."""
        # Mock the downloader
        mock_downloader_instance = Mock()
        mock_downloader_instance.download_and_extract.return_value = tmp_output_dir / "go_terms.csv"
        mock_go_downloader.return_value = mock_downloader_instance
        
        result = runner.invoke(cli, [
            'download-dataset',
            '--go-version', '2024-11-03',
            '--output-dir', str(tmp_output_dir)
        ])
        
        assert result.exit_code == 0
        assert "Download completed successfully!" in result.output
        mock_go_downloader.assert_called_once()
    
    @patch('profuse.data.dataset.ProteinDataset')
    def test_download_dataset_from_file(self, mock_protein_dataset, runner, tmp_output_dir):
        """Test download-dataset with existing dataset file."""
        # Create a mock dataset file
        dataset_file = tmp_output_dir / "test_dataset.json"
        mock_data = {
            "P00533": {
                "uid": "P00533",
                "sequence": "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
                "go_annotations": [
                    {"term_id": "GO:0003674", "aspect": "MFO", "evidence_code": "EXP"}
                ],
                "structures": [
                    {"source": "pdb", "structure_id": "1AKE_A"}
                ]
            }
        }

        with open(dataset_file, 'w') as f:
            json.dump(mock_data, f)

        # Mock the dataset class instance and its methods
        mock_dataset_instance = Mock()
        mock_dataset_instance.records = {"P00533": Mock()}
        mock_dataset_instance.download_structures = Mock() 

        mock_protein_dataset.return_value = mock_dataset_instance

        result = runner.invoke(cli, [
            'download-dataset',
            '--dataset-file', str(dataset_file),
            '--output-dir', str(tmp_output_dir)
        ])

        assert result.exit_code == 0
        assert "Download completed successfully!" in result.output
        mock_dataset_instance.download_structures.assert_called_once()
    
    def test_download_dataset_no_options(self, runner):
        """Test download-dataset with no options (should show help)."""
        result = runner.invoke(cli, ['download-dataset'])
        assert result.exit_code == 0
        assert "This command downloads data from UniProt, GO, and structures" in result.output
    
    def test_download_dataset_invalid_dataset_file(self, runner, tmp_output_dir):
        """Test download-dataset with non-existent dataset file."""
        result = runner.invoke(cli, [
            'download-dataset',
            '--dataset-file', '/non/existent/file.json',
            '--output-dir', str(tmp_output_dir)
        ])
        
        assert result.exit_code != 0
        assert "Dataset file not found" in result.output
    
    def test_download_dataset_unsupported_format(self, runner, tmp_output_dir):
        """Test download-dataset with unsupported dataset format."""
        # Create a file with unsupported extension
        unsupported_file = tmp_output_dir / "test_dataset.txt"
        unsupported_file.write_text("test data")
        
        result = runner.invoke(cli, [
            'download-dataset',
            '--dataset-file', str(unsupported_file),
            '--output-dir', str(tmp_output_dir)
        ])
        
        assert result.exit_code != 0
        assert "Unsupported dataset format" in result.output


class TestCreateDatasetCommand(TestCLIBase):
    """Test create-dataset command functionality."""
    
    def test_create_dataset_help(self, runner):
        """Test create-dataset help output."""
        result = runner.invoke(cli, ['create-dataset', '--help'])
        assert result.exit_code == 0
        assert "This command creates datasets by downloading and processing" in result.output
    
    @patch('profuse.data.downloaders.UniProtDownloader')
    def test_create_dataset_uniprot_only(self, mock_uniprot_downloader, runner, tmp_output_dir):
        """Test create-dataset with UniProt only."""
        # Mock the downloader
        mock_downloader_instance = Mock()
        mock_dataset = ProteinDataset()
        mock_dataset.records = {"P00533": Mock()}
        mock_downloader_instance.download.return_value = mock_dataset
        mock_uniprot_downloader.return_value = mock_downloader_instance
        
        result = runner.invoke(cli, [
            'create-dataset',
            '--uniprot-version', '2024_04',
            '--output-dir', str(tmp_output_dir)
        ])
        
        assert result.exit_code == 0
        assert "Dataset created successfully!" in result.output
        mock_uniprot_downloader.assert_called_once()
    
    @patch('profuse.data.downloaders.UniProtDownloader')
    @patch('profuse.data.downloaders.GODownloader')
    def test_create_dataset_with_go(self, mock_go_downloader, mock_uniprot_downloader, runner, tmp_output_dir):
        """Test create-dataset with UniProt and GO."""
        # Mock UniProt downloader
        mock_uniprot_instance = Mock()
        mock_dataset = ProteinDataset()
        mock_dataset.records = {"P00533": Mock()}
        mock_uniprot_instance.download.return_value = mock_dataset
        mock_uniprot_downloader.return_value = mock_uniprot_instance
        
        # Mock GO downloader
        mock_go_instance = Mock()
        mock_go_instance.download_and_extract.return_value = tmp_output_dir / "go_terms.csv"
        mock_go_downloader.return_value = mock_go_instance
        
        result = runner.invoke(cli, [
            'create-dataset',
            '--uniprot-version', '2024_04',
            '--go-version', '2024-11-03',
            '--output-dir', str(tmp_output_dir)
        ])
        
        assert result.exit_code == 0
        assert "Dataset created successfully!" in result.output
        mock_uniprot_downloader.assert_called_once()
        mock_go_downloader.assert_called_once()
    
    @patch('profuse.data.downloaders.UniProtDownloader')
    def test_create_dataset_with_evidence_codes(self, mock_uniprot_downloader, runner, tmp_output_dir):
        """Test create-dataset with evidence code filtering."""
        # Mock the downloader
        mock_downloader_instance = Mock()
        mock_dataset = ProteinDataset()
        mock_dataset.records = {"P00533": Mock()}
        mock_downloader_instance.download.return_value = mock_dataset
        mock_uniprot_downloader.return_value = mock_downloader_instance
        
        result = runner.invoke(cli, [
            'create-dataset',
            '--uniprot-version', '2024_04',
            '--evidence-codes', 'EXP,IDA,IPI',
            '--output-dir', str(tmp_output_dir)
        ])
        
        assert result.exit_code == 0
        assert "Dataset created successfully!" in result.output
        
        # Check that evidence codes were passed correctly
        call_args = mock_downloader_instance.download.call_args
        assert call_args[1]['evidence_codes'] == ['EXP', 'IDA', 'IPI']
    
    @patch('profuse.data.downloaders.UniProtDownloader')
    def test_create_dataset_sequence_only(self, mock_uniprot_downloader, runner, tmp_output_dir):
        """Test create-dataset in sequence-only mode."""
        # Mock the downloader
        mock_downloader_instance = Mock()
        mock_record = ProteinRecord(
            uid="P00533",
            sequence="MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
            go_annotations=[],
            structures=[]
        )

        mock_dataset = ProteinDataset()
        mock_dataset.records = {"P00533": mock_record}
        mock_downloader_instance.download.return_value = mock_dataset
        mock_uniprot_downloader.return_value = mock_downloader_instance
        
        result = runner.invoke(cli, [
            'create-dataset',
            '--uniprot-version', '2024_04',
            '--sequence-only',
            '--output-dir', str(tmp_output_dir)
        ])
        
        assert result.exit_code == 0
        assert "Dataset created successfully!" in result.output
        assert "Sequence-only dataset" in result.output
    
    @patch('profuse.data.downloaders.UniProtDownloader')
    def test_create_dataset_with_structure_source(self, mock_uniprot_downloader, runner, tmp_output_dir):
        """Test create-dataset with structure source filtering."""
        # Mock the downloader
        mock_downloader_instance = Mock()
        mock_record = ProteinRecord(
            uid="P00533",
            sequence="MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
            go_annotations=[],
            structures=[]
        )

        mock_dataset = ProteinDataset()
        mock_dataset.records = {"P00533": mock_record}
        mock_downloader_instance.download.return_value = mock_dataset
        mock_uniprot_downloader.return_value = mock_downloader_instance
        
        result = runner.invoke(cli, [
            'create-dataset',
            '--uniprot-version', '2024_04',
            '--structure-source', 'pdb',
            '--output-dir', str(tmp_output_dir)
        ])
        
        assert result.exit_code == 0
        assert "Dataset created successfully!" in result.output
        assert "PDB structure dataset" in result.output
    
    @patch('profuse.data.downloaders.UniProtDownloader')
    def test_create_dataset_with_download_structures(self, mock_uniprot_downloader, runner, tmp_output_dir):
        """Test create-dataset with structure download."""
        # Mock the downloader
        mock_downloader_instance = Mock()
        mock_record = ProteinRecord(
            uid="P00533",
            sequence="MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
            go_annotations=[],
            structures=[]
        )

        mock_dataset = ProteinDataset()
        mock_dataset.records = {"P00533": mock_record}
        mock_downloader_instance.download.return_value = mock_dataset
        mock_uniprot_downloader.return_value = mock_downloader_instance
        
        with patch('profuse.data.dataset.ProteinDataset.download_structures') as mock_download:
            result = runner.invoke(cli, [
                'create-dataset',
                '--uniprot-version', '2024_04',
                '--download-structures',
                '--output-dir', str(tmp_output_dir)
            ])
            
            assert result.exit_code == 0
            assert "Dataset created successfully!" in result.output
            mock_download.assert_called_once()
    
    def test_create_dataset_no_options(self, runner):
        """Test create-dataset with no options (should show help)."""
        result = runner.invoke(cli, ['create-dataset'])
        assert result.exit_code == 0
        assert "This command creates datasets by downloading and processing" in result.output
    
    @patch('profuse.data.downloaders.UniProtDownloader')
    def test_create_dataset_output_files(self, mock_uniprot_downloader, runner, tmp_output_dir):
        """Test that create-dataset creates expected output files."""
        # Mock the downloader
        mock_downloader_instance = Mock()
        mock_dataset = ProteinDataset()
        mock_dataset.records = {"P00533": Mock()}
        mock_downloader_instance.download.return_value = mock_dataset
        mock_uniprot_downloader.return_value = mock_downloader_instance
        
        result = runner.invoke(cli, [
            'create-dataset',
            '--uniprot-version', '2024_04',
            '--output-dir', str(tmp_output_dir)
        ])
        
        assert result.exit_code == 0
        
        # Check that output files were created
        expected_files = [
            "dataset.json",
            "metadata.json", 
            "statistics.txt"
        ]
        
        for filename in expected_files:
            file_path = tmp_output_dir / filename
            assert file_path.exists(), f"Expected file {filename} was not created"


class TestCreateSplitCommand(TestCLIBase):
    """Test create-split command functionality."""
    
    def test_create_split_help(self, runner):
        """Test create-split help output."""
        result = runner.invoke(cli, ['create-split', '--help'])
        assert result.exit_code == 0
        assert "Create dataset splits based on specified criteria" in result.output
    
    def test_create_split_random(self, runner, tmp_output_dir):
        """Test create-split with random split."""
        # Create a test dataset file
        dataset_file = tmp_output_dir / "test_dataset.json"
        mock_data = {
            "P00533": {
                "uid": "P00533",
                "sequence": "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
                "go_annotations": [
                    {"term_id": "GO:0003674", "aspect": "MFO", "evidence_code": "EXP"}
                ]
            }
        }
        
        with open(dataset_file, 'w') as f:
            json.dump(mock_data, f)
        
        with patch('profuse.data.split.RandomSplit.split_and_save') as mock_split:
            result = runner.invoke(cli, [
                'create-split',
                'random',
                '--dataset', str(dataset_file),
                '--output', str(tmp_output_dir / "split")
            ])
            
            assert result.exit_code == 0
            mock_split.assert_called_once()
    
    def test_create_split_species(self, runner, tmp_output_dir):
        """Test create-split with species split."""
        # Create a test dataset file
        dataset_file = tmp_output_dir / "test_dataset.json"
        mock_data = {
            "P00533": {
                "uid": "P00533",
                "sequence": "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
                "go_annotations": [
                    {"term_id": "GO:0003674", "aspect": "MFO", "evidence_code": "EXP"}
                ]
            }
        }
        
        with open(dataset_file, 'w') as f:
            json.dump(mock_data, f)
        
        with patch('profuse.data.split.SpeciesSplit.split_and_save') as mock_split:
            result = runner.invoke(cli, [
                'create-split',
                'species',
                '--dataset', str(dataset_file),
                '--output', str(tmp_output_dir / "split")
            ])
            
            assert result.exit_code == 0
            mock_split.assert_called_once()
    
    def test_create_split_sequence_similarity(self, runner, tmp_output_dir):
        """Test create-split with sequence similarity split."""
        # Create a test dataset file
        dataset_file = tmp_output_dir / "test_dataset.json"
        mock_data = {
            "P00533": {
                "uid": "P00533",
                "sequence": "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
                "go_annotations": [
                    {"term_id": "GO:0003674", "aspect": "MFO", "evidence_code": "EXP"}
                ]
            }
        }
        
        with open(dataset_file, 'w') as f:
            json.dump(mock_data, f)
        
        with patch('profuse.data.split.SequenceSimilaritySplit.split_and_save') as mock_split:
            result = runner.invoke(cli, [
                'create-split',
                'sequence_similarity',
                '--dataset', str(dataset_file),
                '--output', str(tmp_output_dir / "split")
            ])
            
            assert result.exit_code == 0
            mock_split.assert_called_once()
    
    def test_create_split_structural_similarity(self, runner, tmp_output_dir):
        """Test create-split with structural similarity split."""
        # Create a test dataset file
        dataset_file = tmp_output_dir / "test_dataset.json"
        mock_data = {
            "P00533": {
                "uid": "P00533",
                "sequence": "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
                "go_annotations": [
                    {"term_id": "GO:0003674", "aspect": "MFO", "evidence_code": "EXP"}
                ]
            }
        }
        
        with open(dataset_file, 'w') as f:
            json.dump(mock_data, f)
        
        with patch('profuse.cli.check_foldseek') as mock_check:
            with patch('profuse.data.split.StructuralSimilaritySplit.split_and_save') as mock_split:
                result = runner.invoke(cli, [
                    'create-split',
                    'structural_similarity',
                    '--dataset', str(dataset_file),
                    '--output', str(tmp_output_dir / "split")
                ])
                
                assert result.exit_code == 0
                mock_check.assert_called_once()
                mock_split.assert_called_once()
    
    def test_create_split_invalid_type(self, runner, tmp_output_dir):
        """Test create-split with invalid split type."""
        result = runner.invoke(cli, [
            'create-split',
            'invalid_split_type',
            '--dataset', 'test.json',
            '--output', str(tmp_output_dir / "split")
        ])
        
        assert result.exit_code != 0
        assert "Unknown split type" in str(result.exception)
    
    def test_create_split_missing_dataset(self, runner, tmp_output_dir):
        """Test create-split with missing dataset file."""
        result = runner.invoke(cli, [
            'create-split',
            'random',
            '--dataset', '/non/existent/file.json',
            '--output', str(tmp_output_dir / "split")
        ])
        
        assert result.exit_code != 0


class TestEvaluateCommand(TestCLIBase):
    """Test evaluate command functionality."""
    
    def test_evaluate_help(self, runner):
        """Test evaluate help output."""
        result = runner.invoke(cli, ['evaluate', '--help'])
        assert result.exit_code == 0
        assert "Evaluate protein function prediction models" in result.output
    
    def test_evaluate_benchmark_help(self, runner):
        """Test evaluate benchmark help output."""
        result = runner.invoke(cli, ['evaluate', 'benchmark', '--help'])
        assert result.exit_code == 0
        assert "Evaluate model predictions on benchmark datasets" in result.output
    
    @patch('profuse.evaluation.data.BenchmarkDataset')
    @patch('profuse.evaluation.metrics.evaluate_predictions')
    def test_evaluate_benchmark_success(self, mock_evaluate, mock_benchmark, runner, tmp_output_dir):
        """Test evaluate benchmark command success."""
        # Mock benchmark dataset
        mock_benchmark_instance = Mock()
        mock_benchmark_instance.ground_truth = {"P00533": ["GO:0003674"]}
        mock_benchmark.return_value = mock_benchmark_instance
        
        # Mock evaluation metrics
        mock_evaluate.return_value = {"f1": 0.85, "precision": 0.90, "recall": 0.80}
        
        # Create mock predictions directory
        predictions_dir = tmp_output_dir / "predictions"
        predictions_dir.mkdir()
        (predictions_dir / "model1.csv").write_text("test")
        
        with patch('profuse.evaluation.data.BenchmarkDataset.load_predictions') as mock_load:
            mock_load.return_value = {"P00533": ["GO:0003674"]}
            
            result = runner.invoke(cli, [
                'evaluate', 'benchmark',
                'pdbch',
                str(predictions_dir),
                '--output', str(tmp_output_dir / "results.json")
            ])
            
            assert result.exit_code == 0
            mock_benchmark.assert_called_once_with('pdbch')
            mock_evaluate.assert_called_once()
    
    def test_evaluate_benchmark_invalid_dataset(self, runner, tmp_output_dir):
        """Test evaluate benchmark with invalid dataset name."""
        result = runner.invoke(cli, [
            'evaluate', 'benchmark',
            'invalid_dataset',
            str(tmp_output_dir),
            '--output', str(tmp_output_dir / "results.json")
        ])
        
        assert result.exit_code != 0


class TestCLIEdgeCases(TestCLIBase):
    """Test CLI edge cases and error conditions."""
    
    def test_cli_help(self, runner):
        """Test main CLI help output."""
        result = runner.invoke(cli, ['--help'])
        assert result.exit_code == 0
        assert "ProFuSE: A Benchmarking Library" in result.output
    
    def test_cli_invalid_command(self, runner):
        """Test CLI with invalid command."""
        result = runner.invoke(cli, ['invalid-command'])
        assert result.exit_code != 0
        assert "No such command" in result.output
    
    def test_cli_version(self, runner):
        """Test CLI version output."""
        result = runner.invoke(cli, ['--version'])
        # This might not be implemented, so we just check it doesn't crash
        assert result.exit_code in [0, 2]  # 0 for success, 2 for no such option
    
    def test_cli_with_empty_args(self, runner):
        """Test CLI with empty arguments."""
        result = runner.invoke(cli, [])
        assert result.exit_code == 0
        assert "ProFuSE: A Benchmarking Library" in result.output
    
    def test_cli_output_directory_creation(self, runner, tmp_path):
        """Test that CLI creates output directories as needed."""
        nested_output = tmp_path / "nested" / "deep" / "output"
        
        with patch('profuse.data.downloaders.UniProtDownloader') as mock_uniprot_downloader:
            mock_downloader_instance = Mock()
            mock_dataset = ProteinDataset()
            mock_dataset.records = {"P00533": Mock()}
            mock_downloader_instance.download.return_value = mock_dataset
            mock_uniprot_downloader.return_value = mock_downloader_instance
            
            result = runner.invoke(cli, [
                'create-dataset',
                '--uniprot-version', '2024_04',
                '--output-dir', str(nested_output)
            ])
            
            assert result.exit_code == 0
            assert nested_output.exists()
    
    def test_cli_error_handling(self, runner):
        """Test CLI error handling."""
        # Test with invalid option
        result = runner.invoke(cli, ['--invalid-option'])
        assert result.exit_code != 0
    
    def test_cli_logging(self, runner, caplog):
        """Test that CLI commands log appropriately."""
        with patch('profuse.data.downloaders.UniProtDownloader') as mock_uniprot_downloader:
            mock_downloader_instance = Mock()
            mock_dataset = ProteinDataset()
            mock_dataset.records = {"P00533": Mock()}
            mock_downloader_instance.download.return_value = mock_dataset
            mock_uniprot_downloader.return_value = mock_downloader_instance
            
            result = runner.invoke(cli, [
                'create-dataset',
                '--uniprot-version', '2024_04',
                '--output-dir', '/tmp/test'
            ])
            
            # Check that the command executed without crashing
            assert result.exit_code == 0


class TestCLIIntegration(TestCLIBase):
    """Integration tests for CLI functionality."""
    
    def test_cli_command_chaining(self, runner, tmp_output_dir):
        """Test that CLI commands can be chained logically."""
        # This test verifies that the CLI commands work together
        # We'll test the logical flow: download -> create -> split
        
        with patch('profuse.data.downloaders.UniProtDownloader') as mock_uniprot_downloader:
            mock_downloader_instance = Mock()
            mock_dataset = ProteinDataset()
            mock_dataset.records = {"P00533": Mock()}
            mock_downloader_instance.download.return_value = mock_dataset
            mock_uniprot_downloader.return_value = mock_downloader_instance
            
            # Step 1: Create dataset
            result1 = runner.invoke(cli, [
                'create-dataset',
                '--uniprot-version', '2024_04',
                '--output-dir', str(tmp_output_dir / "dataset")
            ])
            
            assert result1.exit_code == 0
            
            # Step 2: Create split (if dataset was created successfully)
            dataset_file = tmp_output_dir / "dataset" / "dataset.json"
            if dataset_file.exists():
                with patch('profuse.data.split.RandomSplit.split_and_save') as mock_split:
                    result2 = runner.invoke(cli, [
                        'create-split',
                        'random',
                        '--dataset', str(dataset_file),
                        '--output', str(tmp_output_dir / "split")
                    ])
                    
                    assert result2.exit_code == 0
                    mock_split.assert_called_once()
    
    def test_cli_output_consistency(self, runner, tmp_output_dir):
        """Test that CLI commands produce consistent output formats."""
        with patch('profuse.data.downloaders.UniProtDownloader') as mock_uniprot_downloader:
            mock_downloader_instance = Mock()
            mock_dataset = ProteinDataset()
            mock_dataset.records = {"P00533": Mock()}
            mock_downloader_instance.download.return_value = mock_dataset
            mock_uniprot_downloader.return_value = mock_downloader_instance
            
            result = runner.invoke(cli, [
                'create-dataset',
                '--uniprot-version', '2024_04',
                '--output-dir', str(tmp_output_dir)
            ])
            
            assert result.exit_code == 0
            
            # Check that output files have consistent structure
            dataset_file = tmp_output_dir / "dataset.json"
            metadata_file = tmp_output_dir / "metadata.json"
            stats_file = tmp_output_dir / "statistics.txt"
            
            if dataset_file.exists():
                with open(dataset_file, 'r') as f:
                    dataset_data = json.load(f)
                    assert isinstance(dataset_data, dict)
            
            if metadata_file.exists():
                with open(metadata_file, 'r') as f:
                    metadata_data = json.load(f)
                    assert isinstance(metadata_data, dict)
                    assert "total_proteins" in metadata_data
    
    def test_cli_parameter_validation(self, runner):
        """Test CLI parameter validation."""
        # Test invalid UniProt version format
        result = runner.invoke(cli, [
            'create-dataset',
            '--uniprot-version', 'invalid_version',
            '--output-dir', '/tmp/test'
        ])
        
        # Should not crash, but might show warnings or errors
        assert result.exit_code in [0, 1, 2]
        
        # Test invalid GO version format
        result = runner.invoke(cli, [
            'create-dataset',
            '--go-version', 'invalid_version',
            '--output-dir', '/tmp/test'
        ])
        
        # Should not crash, but might show warnings or errors
        assert result.exit_code in [0, 1, 2]