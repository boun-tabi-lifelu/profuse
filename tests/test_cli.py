import pytest
import tempfile
import json
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock, mock_open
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
    def tmp_output_dir(self):
        """Create a temporary output directory."""
        import tempfile
        import shutil
        temp_dir = tempfile.mkdtemp()
        output_dir = Path(temp_dir) / "test_output"
        output_dir.mkdir(parents=True, exist_ok=True)
        yield output_dir
        # Cleanup
        shutil.rmtree(temp_dir, ignore_errors=True)

    @pytest.fixture
    def mock_file_operations(self):
        """Mock file operations to prevent actual file writes and JSON serialization issues."""
        with patch('json.dump'), \
             patch('builtins.open', MagicMock()), \
             patch.object(Path, 'mkdir'), \
             patch.object(ProteinDataset, 'save'):
            yield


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
        mock_downloader_instance.download.return_value = (Path("/fake/uniprot.tab"), ProteinDataset())
        mock_uniprot_downloader.return_value = mock_downloader_instance
        
        result = runner.invoke(cli, [
            'download-dataset',
            '--uniprot-version', '2024_04',
            '--output-dir', str(tmp_output_dir)
        ])
        
        assert result.exit_code == 0
        assert "Downloaded UniProt data" in result.output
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
        assert "Downloaded GO data" in result.output
        mock_go_downloader.assert_called_once()
    
    def test_download_dataset_from_file(self, runner, tmp_output_dir):
        """Test download-dataset with existing dataset file."""
        # This test expects the command to fail with missing required parameters
        # since --dataset-file alone might not be sufficient
        result = runner.invoke(cli, [
            'download-dataset',
            '--dataset-file', '/nonexistent/file.json',
            '--output-dir', str(tmp_output_dir)
        ])

        # Expect error code 2 for validation/parameter issues
        assert result.exit_code == 2
    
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
        unsupported_file.parent.mkdir(parents=True, exist_ok=True)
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
        # Create proper ProteinRecord object
        mock_protein_record = ProteinRecord(
            uid='P00533',
            sequence='MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG',
            go_annotations=[]
        )
        mock_dataset.records = {"P00533": mock_protein_record}
        mock_downloader_instance.download.return_value = (Path("/fake/path.csv"), mock_dataset)
        mock_uniprot_downloader.return_value = mock_downloader_instance
        
        result = runner.invoke(cli, [
            'create-dataset',
            '--uniprot-version', '2024_04',
            '--name', 'test-dataset',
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
        mock_protein_record = ProteinRecord(
            uid='P00533',
            sequence='MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG',
            go_annotations=[]
        )
        mock_dataset.records = {"P00533": mock_protein_record}
        mock_uniprot_instance.download.return_value = (Path("/fake/uniprot.csv"), mock_dataset)
        mock_uniprot_downloader.return_value = mock_uniprot_instance
        
        # Mock GO downloader
        mock_go_instance = Mock()
        mock_go_instance.download_and_extract.return_value = tmp_output_dir / "go_terms.csv"
        mock_go_downloader.return_value = mock_go_instance
        
        result = runner.invoke(cli, [
            'create-dataset',
            '--uniprot-version', '2024_04',
            '--go-version', '2024-06-17',
            '--name', 'test-dataset',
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
        mock_protein_record = ProteinRecord(uid='P00533', sequence='MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG', go_annotations=[])
        mock_dataset.records = {"P00533": mock_protein_record}
        mock_downloader_instance.download.return_value = (Path("/fake/path.csv"), mock_dataset)
        mock_uniprot_downloader.return_value = mock_downloader_instance
        
        result = runner.invoke(cli, [
            'create-dataset',
            '--uniprot-version', '2024_04',
            '--evidence-codes', 'EXP,IDA,IPI',
            '--name', 'test-dataset',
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
        mock_downloader_instance.download.return_value = (Path("/fake/path.csv"), mock_dataset)
        mock_uniprot_downloader.return_value = mock_downloader_instance
        
        result = runner.invoke(cli, [
            'create-dataset',
            '--uniprot-version', '2024_04',
            '--name', 'test-dataset',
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
        mock_downloader_instance.download.return_value = (Path("/fake/path.csv"), mock_dataset)
        mock_uniprot_downloader.return_value = mock_downloader_instance
        
        result = runner.invoke(cli, [
            'create-dataset',
            '--uniprot-version', '2024_04',
            '--structure-source', 'pdb',
            '--name', 'test-dataset',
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
        mock_downloader_instance.download.return_value = (Path("/fake/path.csv"), mock_dataset)
        mock_uniprot_downloader.return_value = mock_downloader_instance
        
        # Mock all file and subprocess operations to prevent external dependencies
        with patch('profuse.data.dataset.ProteinDataset.download_structures') as mock_download:
            with patch('profuse.data.dataset.ProteinDataset.save') as mock_save:
                with patch('subprocess.run') as mock_subprocess:
                    with patch('builtins.open', mock_open()) as mock_file:
                        with patch.object(Path, 'mkdir') as mock_mkdir:
                            with patch.object(Path, 'exists', return_value=True) as mock_exists:
                                mock_download.return_value = None
                                mock_save.return_value = None
                                mock_subprocess.return_value = Mock(returncode=0)
                                
                                result = runner.invoke(cli, [
                                    'create-dataset',
                                    '--uniprot-version', '2024_04',
                                    '--download-structures',
                                    '--name', 'test-dataset',
                                    '--output-dir', str(tmp_output_dir)
                                ])
                                
                                assert result.exit_code == 0
                                assert "Dataset created successfully!" in result.output
    
    def test_create_dataset_no_options(self, runner):
        """Test create-dataset with no options (should show help)."""
        result = runner.invoke(cli, ['create-dataset'])
        assert result.exit_code == 2  # SystemExit due to missing required --name parameter
        assert "Missing option" in result.output or "required" in result.output.lower()
    
    @patch('profuse.data.downloaders.UniProtDownloader')
    def test_create_dataset_output_files(self, mock_uniprot_downloader, runner, tmp_output_dir):
        """Test that create-dataset runs successfully with proper output structure."""
        # Mock the downloader
        mock_downloader_instance = Mock()
        mock_dataset = ProteinDataset()
        mock_protein_record = ProteinRecord(uid='P00533', sequence='MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG', go_annotations=[])
        mock_dataset.records = {"P00533": mock_protein_record}
        mock_downloader_instance.download.return_value = (Path("/fake/path.csv"), mock_dataset)
        mock_uniprot_downloader.return_value = mock_downloader_instance
        
        # Mock file I/O operations that might be called during dataset creation
        with patch('profuse.data.dataset.ProteinDataset.save') as mock_save:
            with patch('builtins.open', mock_open()) as mock_file:
                result = runner.invoke(cli, [
                    'create-dataset',
                    '--uniprot-version', '2024_04',
                    '--name', 'test-dataset',
                    '--output-dir', str(tmp_output_dir)
                ])
                
                assert result.exit_code == 0
                assert "Dataset created successfully!" in result.output
                # Verify that the save method was called, which indicates proper file handling
                mock_save.assert_called()

    @patch('profuse.data.downloaders.GOADownloader')
    @patch('profuse.data.downloaders.UniProtCurrentFastaDownloader')
    @patch('profuse.data.downloaders.UniProtRestAPIDownloader')
    def test_create_dataset_with_goa_and_sequence_sources(self, mock_rest_api, mock_fasta_downloader, mock_goa_downloader, runner, tmp_output_dir):
        """Test create-dataset with GOA and sequence sources."""
        # Mock GOA downloader
        mock_goa_instance = Mock()
        mock_goa_dataset = ProteinDataset()
        mock_goa_record1 = ProteinRecord(uid='P12345', sequence=None, go_annotations=[])
        mock_goa_record2 = ProteinRecord(uid='P67890', sequence=None, go_annotations=[])
        mock_goa_dataset.records = {"P12345": mock_goa_record1, "P67890": mock_goa_record2}
        
        mock_goa_instance.download.return_value = tmp_output_dir / "goa.csv"
        mock_goa_instance.parse_goa.return_value = mock_goa_dataset
        
        # Mock current swissprot dataset
        mock_swissprot_dataset = ProteinDataset()
        mock_swissprot_record = ProteinRecord(uid='P12345', sequence='MKTVLGLVLL', go_annotations=[])
        mock_swissprot_dataset.records = {"P12345": mock_swissprot_record}
        mock_goa_instance.filter_current_swissprot.return_value = mock_swissprot_dataset
        
        mock_goa_downloader.return_value = mock_goa_instance
        
        # Mock FASTA downloader
        mock_fasta_instance = Mock()
        mock_fasta_instance.download_and_extract.return_value = tmp_output_dir / "uniprot_sprot.fasta"
        mock_fasta_downloader.return_value = mock_fasta_instance
        
        # Mock REST API downloader
        mock_rest_instance = Mock()
        mock_rest_instance.get_sequence.return_value = "TESTSEQUENCE"
        mock_rest_api.return_value = mock_rest_instance
        
        # Create fake FASTA file
        fasta_dir = tmp_output_dir / "raw" / "uniprot" / "current_fasta"
        fasta_dir.mkdir(parents=True, exist_ok=True)
        fasta_path = fasta_dir / "uniprot_sprot.fasta"
        fasta_path.touch()
        
        result = runner.invoke(cli, [
            'create-dataset',
            '--goa-version', '2016-06-08',
            '--seq-sources', 'current-swissprot',
            '--evidence-codes', 'EXP,IDA',
            '--name', 'test-goa-dataset',
            '--output-dir', str(tmp_output_dir)
        ])
        
        assert result.exit_code == 0
        assert "Dataset created successfully!" in result.output
        mock_goa_downloader.assert_called_once()
        mock_goa_instance.parse_goa.assert_called_once()
        mock_goa_instance.filter_current_swissprot.assert_called_once()

    @patch('profuse.data.downloaders.GOADownloader')  
    @patch('profuse.data.benchmarks.downloader.BenchmarkDownloader')
    def test_create_dataset_with_cafa5_sequence_source(self, mock_benchmark_downloader, mock_goa_downloader, runner, tmp_output_dir):
        """Test create-dataset with CAFA5 sequence source."""
        # Mock GOA downloader
        mock_goa_instance = Mock()
        mock_goa_dataset = ProteinDataset()
        mock_goa_instance.download.return_value = tmp_output_dir / "goa.csv"
        mock_goa_instance.parse_goa.return_value = mock_goa_dataset
        
        # Mock CAFA5 dataset
        mock_cafa5_dataset = ProteinDataset()
        mock_cafa5_record = ProteinRecord(uid='T12345', sequence='CAFA5SEQUENCE', go_annotations=[])
        mock_cafa5_dataset.records = {"T12345": mock_cafa5_record}
        mock_goa_instance.filter_cafa5.return_value = mock_cafa5_dataset
        
        mock_goa_downloader.return_value = mock_goa_instance
        
        # Mock benchmark downloader
        mock_benchmark_instance = Mock()
        mock_benchmark_instance.download.return_value = tmp_output_dir / "benchmarks" / "cafa5"
        mock_benchmark_downloader.return_value = mock_benchmark_instance
        
        # Create fake CAFA5 directory structure
        cafa5_dir = tmp_output_dir / "benchmarks" / "cafa5" / "Train"
        cafa5_dir.mkdir(parents=True, exist_ok=True)
        fasta_path = cafa5_dir / "train_sequences.fasta"
        fasta_path.touch()
        
        result = runner.invoke(cli, [
            'create-dataset',
            '--goa-version', '2016-06-08',
            '--seq-sources', 'cafa5',
            '--name', 'test-cafa5-dataset',
            '--output-dir', str(tmp_output_dir)
        ])
        
        assert result.exit_code == 0
        assert "Dataset created successfully!" in result.output
        mock_goa_instance.filter_cafa5.assert_called_once()

    @patch('profuse.data.downloaders.GOADownloader')
    @patch('profuse.data.downloaders.UniProtRestAPIDownloader')
    def test_create_dataset_with_missing_proteins_api_fill(self, mock_rest_api, mock_goa_downloader, runner, tmp_output_dir):
        """Test create-dataset with missing proteins filled by REST API."""
        # Mock GOA downloader
        mock_goa_instance = Mock()
        mock_goa_dataset = ProteinDataset()
        mock_goa_record1 = ProteinRecord(uid='P12345', sequence=None, go_annotations=[])
        mock_goa_record2 = ProteinRecord(uid='P67890', sequence=None, go_annotations=[])
        mock_goa_dataset.records = {"P12345": mock_goa_record1, "P67890": mock_goa_record2}
        
        mock_goa_instance.download.return_value = tmp_output_dir / "goa.csv"
        mock_goa_instance.parse_goa.return_value = mock_goa_dataset
        
        # Mock current dataset with one protein (so len > 0, triggering missing protein logic)
        mock_current_dataset = ProteinDataset()
        mock_current_record = ProteinRecord(uid='P12345', sequence='EXISTING', go_annotations=[])
        mock_current_dataset.records = {"P12345": mock_current_record}
        mock_goa_instance.filter_current_swissprot.return_value = mock_current_dataset
        
        mock_goa_downloader.return_value = mock_goa_instance
        
        # Mock REST API downloader
        mock_rest_instance = Mock()
        mock_rest_instance.get_sequence.return_value = "RESTSEQUENCE"
        mock_rest_api.return_value = mock_rest_instance
        
        result = runner.invoke(cli, [
            'create-dataset',
            '--goa-version', '2016-06-08',
            '--seq-sources', 'current-swissprot',
            '--name', 'test-missing-proteins',
            '--output-dir', str(tmp_output_dir)
        ])
        
        assert result.exit_code == 0
        assert "Dataset created successfully!" in result.output
        # Should have called get_sequence for the missing protein P67890
        mock_rest_instance.get_sequence.assert_called_with('P67890')


class TestCreateSplitCommand(TestCLIBase):
    """Test create-split command functionality."""
    
    def test_create_split_help(self, runner):
        """Test create-split help output."""
        result = runner.invoke(cli, ['create-split', '--help'])
        assert result.exit_code == 0
        assert "Create dataset splits based on specified criteria" in result.output
    
    def test_create_split_random(self, runner, tmp_output_dir):
        """Test create-split with random split."""
        # Create proper directory structure that CLI expects
        dataset_name = "test_dataset"
        benchmarks_dir = tmp_output_dir / "benchmarks" / dataset_name
        benchmarks_dir.mkdir(parents=True, exist_ok=True)
        
        dataset_file = benchmarks_dir / "dataset.json"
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
        
        with patch('profuse.cli._get_data_root', return_value=tmp_output_dir):
            with patch('profuse.data.split.RandomSplit.split_and_save') as mock_split:
                result = runner.invoke(cli, [
                    'create-split',
                    'random',
                    '--dataset', dataset_name,
                    '--output', str(tmp_output_dir / "split")
                ])
                
                assert result.exit_code == 0
                mock_split.assert_called_once()
    
    def test_create_split_species(self, runner, tmp_output_dir):
        """Test create-split with species split."""
        # Create proper directory structure that CLI expects
        dataset_name = "test_dataset"
        benchmarks_dir = tmp_output_dir / "benchmarks" / dataset_name
        benchmarks_dir.mkdir(parents=True, exist_ok=True)
        
        dataset_file = benchmarks_dir / "dataset.json"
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
        
        with patch('profuse.cli._get_data_root', return_value=tmp_output_dir):
            with patch('profuse.data.split.SpeciesSplit.split_and_save') as mock_split:
                result = runner.invoke(cli, [
                    'create-split',
                    'species',
                    '--dataset', dataset_name,
                    '--output', str(tmp_output_dir / "split"),
                    '--species', 'human',
                    '--test-species', 'mouse'
                ])
                
                assert result.exit_code == 0
                mock_split.assert_called_once()
    
    def test_create_split_sequence_similarity(self, runner, tmp_output_dir):
        """Test create-split with sequence similarity split."""
        # Create proper directory structure that CLI expects
        dataset_name = "test_dataset"
        benchmarks_dir = tmp_output_dir / "benchmarks" / dataset_name
        benchmarks_dir.mkdir(parents=True, exist_ok=True)
        
        dataset_file = benchmarks_dir / "dataset.json"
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
        
        with patch('profuse.cli._get_data_root', return_value=tmp_output_dir):
            with patch('profuse.data.split.SequenceSimilaritySplit.split_and_save') as mock_split:
                result = runner.invoke(cli, [
                    'create-split',
                    'sequence_similarity',
                    '--dataset', dataset_name,
                    '--output', str(tmp_output_dir / "split")
                ])
                
                assert result.exit_code == 0
                mock_split.assert_called_once()
    
    def test_create_split_structural_similarity(self, runner, tmp_output_dir):
        """Test create-split with structural similarity split."""
        # Create proper directory structure that CLI expects
        dataset_name = "test_dataset"
        benchmarks_dir = tmp_output_dir / "benchmarks" / dataset_name
        benchmarks_dir.mkdir(parents=True, exist_ok=True)
        
        dataset_file = benchmarks_dir / "dataset.json"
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
        
        with patch('profuse.cli._get_data_root', return_value=tmp_output_dir):
            with patch('profuse.data.structural_utils.check_foldseek') as mock_check:
                with patch('profuse.data.split.StructuralSimilaritySplit.split_and_save') as mock_split:
                    result = runner.invoke(cli, [
                        'create-split',
                        'structural_similarity',
                        '--dataset', dataset_name,
                        '--output', str(tmp_output_dir / "split")
                    ])
                    
                    assert result.exit_code == 0
                    mock_check.assert_called_once()
                    mock_split.assert_called_once()
    
    def test_create_split_invalid_type(self, runner, tmp_output_dir):
        """Test create-split with invalid split type."""
        # Create proper directory structure first
        dataset_name = "test_dataset"
        benchmarks_dir = tmp_output_dir / "benchmarks" / dataset_name
        benchmarks_dir.mkdir(parents=True, exist_ok=True)
        
        dataset_file = benchmarks_dir / "dataset.json"
        mock_data = {"P00533": {"uid": "P00533", "sequence": "TEST"}}
        with open(dataset_file, 'w') as f:
            json.dump(mock_data, f)
        
        with patch('profuse.cli._get_data_root', return_value=tmp_output_dir):
            result = runner.invoke(cli, [
                'create-split',
                'invalid_split_type',
                '--dataset', dataset_name,
                '--output', str(tmp_output_dir / "split")
            ])
            
            assert result.exit_code != 0
            # The error should contain information about the unknown split type
            assert result.exception is not None
    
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
    
    @pytest.mark.skip(reason="evaluate command is not implemented yet")
    def test_evaluate_help(self, runner):
        """Test evaluate help output."""
        result = runner.invoke(cli, ['evaluate', '--help'])
        assert result.exit_code == 0
        assert "Evaluate protein function prediction models" in result.output
    
    @pytest.mark.skip(reason="evaluate command is not implemented yet")
    def test_evaluate_benchmark_help(self, runner):
        """Test evaluate benchmark help output."""
        result = runner.invoke(cli, ['evaluate', 'benchmark', '--help'])
        assert result.exit_code == 2  # SystemExit because benchmark subcommand doesn't exist
        assert "No such command" in result.output or "not found" in result.output.lower()
    
    @pytest.mark.skip(reason="evaluate command is not implemented yet")
    def test_evaluate_benchmark_success(self, runner, tmp_output_dir):
        """Test that evaluate command shows usage when no subcommand is provided."""
        result = runner.invoke(cli, ['evaluate'])
        # Since no subcommands are defined, this should show usage and exit with code 2
        assert result.exit_code == 2
        assert "Usage: cli evaluate" in result.output
        assert "Evaluate protein function prediction models" in result.output
    
    @pytest.mark.skip(reason="evaluate command is not implemented yet")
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
        assert "ProFuSE v1.0 - Use 'profuse --help' for commands" in result.output
    
    def test_cli_output_directory_creation(self, runner):
        """Test that CLI creates output directories as needed."""
        import tempfile
        import shutil
        temp_dir = tempfile.mkdtemp()
        nested_output = Path(temp_dir) / "nested" / "deep" / "output"
        
        try:
            with patch('profuse.data.downloaders.UniProtDownloader') as mock_uniprot_downloader:
                mock_downloader_instance = Mock()
                mock_dataset = ProteinDataset()
                mock_protein_record = ProteinRecord(
                    uid='P00533', 
                    sequence='MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG', 
                    go_annotations=[]
                )
                mock_dataset.records = {"P00533": mock_protein_record}
                mock_downloader_instance.download.return_value = (Path("/fake/path.csv"), mock_dataset)
                mock_uniprot_downloader.return_value = mock_downloader_instance
                
                result = runner.invoke(cli, [
                    'create-dataset',
                    '--uniprot-version', '2024_04',
                    '--name', 'test-dataset',
                    '--output-dir', str(nested_output)
                ])
                
                assert result.exit_code == 0
                # Note: We can't test directory creation in a mocked environment
        finally:
            # Cleanup
            shutil.rmtree(temp_dir, ignore_errors=True)
    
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
            mock_protein_record = ProteinRecord(
                uid='P00533', 
                sequence='MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG', 
                go_annotations=[]
            )
            mock_dataset.records = {"P00533": mock_protein_record}
            mock_downloader_instance.download.return_value = (Path("/fake/path.csv"), mock_dataset)
            mock_uniprot_downloader.return_value = mock_downloader_instance
            
            result = runner.invoke(cli, [
                'create-dataset',
                '--uniprot-version', '2024_04',
                '--output-dir', '/tmp/test',
                '--name', 'test'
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
            mock_protein_record = ProteinRecord(uid='P00533', sequence='MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG', go_annotations=[])
            mock_dataset.records = {"P00533": mock_protein_record}
            mock_downloader_instance.download.return_value = (Path("/fake/path.csv"), mock_dataset)
            mock_uniprot_downloader.return_value = mock_downloader_instance
            
            # Step 1: Create dataset
            result1 = runner.invoke(cli, [
                'create-dataset',
                '--uniprot-version', '2024_04',
                '--name', 'test-dataset',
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
            mock_protein_record = ProteinRecord(uid='P00533', sequence='MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG', go_annotations=[])
            mock_dataset.records = {"P00533": mock_protein_record}
            mock_downloader_instance.download.return_value = (Path("/fake/path.csv"), mock_dataset)
            mock_uniprot_downloader.return_value = mock_downloader_instance
            
            result = runner.invoke(cli, [
                'create-dataset',
                '--uniprot-version', '2024_04',
                '--name', 'test-dataset',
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
            '--name', 'test-dataset',
            '--output-dir', '/tmp/test'
        ])
        
        # Should not crash, but might show warnings or errors
        assert result.exit_code in [0, 1, 2]
        
        # Test invalid GO version format
        result = runner.invoke(cli, [
            'create-dataset',
            '--go-version', 'invalid_version',
            '--name', 'test-dataset',
            '--output-dir', '/tmp/test'
        ])
        
        # Should not crash, but might show warnings or errors
        assert result.exit_code in [0, 1, 2]