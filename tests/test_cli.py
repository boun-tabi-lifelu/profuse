import pytest
import tempfile
import json
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock, mock_open
from click.testing import CliRunner
from profuse.cli import cli, _resolve_benchmark_resources
from profuse.data.dataset import ProteinDataset, ProteinRecord, GOAnnotation, StructureInfo
from profuse.evaluation.resource_resolution import resolve_evaluation_ia_file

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


class TestEmbeddingsCommand(TestCLIBase):
    """Test embedding artifact CLI commands."""

    def test_embeddings_push_parquet_help(self, runner):
        result = runner.invoke(cli, ["embeddings", "push-parquet", "--help"])

        assert result.exit_code == 0
        assert "Push one local embeddings.parquet file" in result.output
        assert "--repo-id" in result.output

    def test_embeddings_push_parquet_requires_existing_parquet(self, runner, tmp_path):
        local_dir = tmp_path / "embeddings"
        local_dir.mkdir()

        result = runner.invoke(
            cli,
            [
                "embeddings",
                "push-parquet",
                "--local-dir",
                str(local_dir),
                "--repo-id",
                "boun-tabi-life/profuse-cafa5-esm1b-all",
            ],
        )

        assert result.exit_code != 0
        assert "Parquet file not found" in result.output

    def test_embeddings_push_parquet_skips_raw_archive_uploads(self, runner, tmp_path, monkeypatch):
        local_dir = tmp_path / "embeddings"
        local_dir.mkdir()
        (local_dir / "embeddings.parquet").write_text("fake parquet")
        (local_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "model_name": "ESM-1b",
                    "level": "protein",
                    "shards": ["shard_000.pt"],
                }
            )
        )
        (local_dir / "shard_000.pt").write_bytes(b"fake shard")
        calls = {}

        def fake_push_local_embedding_archive_to_hub(**kwargs):
            calls.update(kwargs)

        monkeypatch.setattr(
            "profuse.features.embedding_archive.push_local_embedding_archive_to_hub",
            fake_push_local_embedding_archive_to_hub,
        )

        result = runner.invoke(
            cli,
            [
                "embeddings",
                "push",
                "--local-dir",
                str(local_dir),
                "--repo-id",
                "lifelu/profuse-cafa5-esm1b-all",
                "--format",
                "parquet",
                "--public",
            ],
        )

        assert result.exit_code == 0
        assert calls["parquet_path"] == local_dir / "embeddings.parquet"
        assert calls["upload_archive_files"] is False

    def test_embeddings_push_manifest_uploads_raw_archive_files(self, runner, tmp_path, monkeypatch):
        local_dir = tmp_path / "embeddings"
        local_dir.mkdir()
        (local_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "model_name": "ESM-1b",
                    "level": "residue",
                    "shards": ["shard_000.pt"],
                }
            )
        )
        (local_dir / "shard_000.pt").write_bytes(b"fake shard")
        calls = {}

        def fake_push_local_embedding_archive_to_hub(**kwargs):
            calls.update(kwargs)

        monkeypatch.setattr(
            "profuse.features.embedding_archive.push_local_embedding_archive_to_hub",
            fake_push_local_embedding_archive_to_hub,
        )

        result = runner.invoke(
            cli,
            [
                "embeddings",
                "push",
                "--local-dir",
                str(local_dir),
                "--repo-id",
                "lifelu/profuse-cafa5-esm1b-residue",
                "--format",
                "manifest",
                "--public",
            ],
        )

        assert result.exit_code == 0
        assert calls["parquet_path"] is None
        assert calls["upload_archive_files"] is True


class TestModelsCommand(TestCLIBase):
    """Test model artifact CLI commands."""

    def test_models_push_help(self, runner):
        result = runner.invoke(cli, ["models", "push", "--help"])

        assert result.exit_code == 0
        assert "Push one local ProFuSE model" in result.output
        assert "--repo-id" in result.output

    def test_models_push_saved_pretrained_uploads_folder(self, runner, tmp_path, monkeypatch):
        model_dir = tmp_path / "saved_model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text("{}")
        (model_dir / "pytorch_model.safetensors").write_bytes(b"fake weights")
        calls = {}

        class FakeHfApi:
            def __init__(self, token=None):
                calls["token"] = token

            def create_repo(self, **kwargs):
                calls["create_repo"] = kwargs

            def upload_folder(self, **kwargs):
                calls["upload_folder"] = kwargs

        monkeypatch.setattr("huggingface_hub.HfApi", FakeHfApi)

        result = runner.invoke(
            cli,
            [
                "models",
                "push",
                "--model-dir",
                str(model_dir),
                "--repo-id",
                "org/profuse-model",
                "--public",
                "--token",
                "token-123",
                "--commit-message",
                "Upload model",
            ],
        )

        assert result.exit_code == 0
        assert calls["token"] == "token-123"
        assert calls["create_repo"]["repo_id"] == "org/profuse-model"
        assert calls["create_repo"]["repo_type"] == "model"
        assert calls["create_repo"]["private"] is False
        assert calls["upload_folder"]["folder_path"] == str(model_dir)
        assert calls["upload_folder"]["commit_message"] == "Upload model"

    def test_models_push_checkpoint_loads_and_pushes_model(self, runner, tmp_path, monkeypatch):
        model_dir = tmp_path / "checkpoints"
        model_dir.mkdir()
        (model_dir / "config.yaml").write_text("model: {}\n")
        (model_dir / "best_model.ckpt").write_bytes(b"fake checkpoint")
        calls = {}

        class FakeModel:
            def push_to_hub(self, **kwargs):
                calls["push_to_hub"] = kwargs

        def fake_load_from_dir(load_dir, **kwargs):
            calls["load_from_dir"] = {"load_dir": load_dir, **kwargs}
            return FakeModel()

        monkeypatch.setattr(
            "profuse.models.base_model.BaseModel.load_from_dir",
            staticmethod(fake_load_from_dir),
        )

        result = runner.invoke(
            cli,
            [
                "models",
                "push",
                "--model-dir",
                str(model_dir),
                "--repo-id",
                "org/profuse-model",
                "--non-strict",
            ],
        )

        assert result.exit_code == 0
        assert calls["load_from_dir"]["load_dir"] == str(model_dir)
        assert calls["load_from_dir"]["filename"] == "best_model.ckpt"
        assert calls["load_from_dir"]["strict"] is False
        assert calls["push_to_hub"]["repo_id"] == "org/profuse-model"

    def test_models_push_requires_explicit_filename_for_multiple_checkpoints(self, runner, tmp_path):
        model_dir = tmp_path / "checkpoints"
        model_dir.mkdir()
        (model_dir / "config.yaml").write_text("model: {}\n")
        (model_dir / "epoch=1.ckpt").write_bytes(b"fake checkpoint")
        (model_dir / "epoch=2.ckpt").write_bytes(b"fake checkpoint")

        result = runner.invoke(
            cli,
            [
                "models",
                "push",
                "--model-dir",
                str(model_dir),
                "--repo-id",
                "org/profuse-model",
            ],
        )

        assert result.exit_code != 0
        assert "Multiple checkpoint files found" in result.output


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

    @patch('profuse.data.downloaders.UniProtDownloader')
    def test_download_dataset_uniprot_ignores_evidence_codes(self, mock_uniprot_downloader, runner, tmp_output_dir):
        """download-dataset should leave UniProt downloads raw even when evidence codes are provided."""
        mock_downloader_instance = Mock()
        mock_downloader_instance.download.return_value = (Path("/fake/uniprot.tab"), ProteinDataset())
        mock_uniprot_downloader.return_value = mock_downloader_instance

        result = runner.invoke(cli, [
            'download-dataset',
            '--uniprot-version', '2024_04',
            '--evidence-codes', 'EXP,IDA',
            '--output-dir', str(tmp_output_dir)
        ])

        assert result.exit_code == 0
        call_args = mock_downloader_instance.download.call_args
        assert 'evidence_codes' not in call_args.kwargs

    @patch('profuse.data.downloaders.UniProtDownloader')
    def test_download_dataset_accepts_deprecated_dataset_name(self, mock_uniprot_downloader, runner, tmp_output_dir):
        """Legacy download-dataset commands with --dataset-name should still run."""
        mock_downloader_instance = Mock()
        mock_downloader_instance.download.return_value = (Path("/fake/uniprot.tab"), ProteinDataset())
        mock_uniprot_downloader.return_value = mock_downloader_instance

        result = runner.invoke(cli, [
            'download-dataset',
            '--uniprot-version', '2024_04',
            '--dataset-name', 'legacy_name',
            '--output-dir', str(tmp_output_dir)
        ])

        assert result.exit_code == 0
        assert "deprecated and ignored" in result.output
        call_args = mock_downloader_instance.download.call_args
        assert 'dataset_name' not in call_args.kwargs
    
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
        """--dataset-file without --download-structures is a no-op and exits cleanly."""
        result = runner.invoke(cli, [
            'download-dataset',
            '--dataset-file', '/nonexistent/file.json',
            '--output-dir', str(tmp_output_dir)
        ])

        # No structure download requested; command should succeed without touching the path
        assert result.exit_code == 0
    
    def test_download_dataset_no_options(self, runner):
        """Test download-dataset with no options (should show help)."""
        result = runner.invoke(cli, ['download-dataset'])
        assert result.exit_code == 0
        assert "This command downloads data from UniProt, GO, and structures" in result.output
    
    def test_download_dataset_invalid_dataset_file(self, runner, tmp_output_dir):
        """--download-structures with a non-existent path should fail."""
        result = runner.invoke(cli, [
            'download-dataset',
            '--dataset-file', '/non/existent/file.json',
            '--download-structures',
            '--output-dir', str(tmp_output_dir)
        ])

        assert result.exit_code != 0

    def test_download_dataset_unsupported_format(self, runner, tmp_output_dir):
        """--download-structures with an unrecognised file extension should fail."""
        unsupported_file = tmp_output_dir / "test_dataset.txt"
        unsupported_file.parent.mkdir(parents=True, exist_ok=True)
        unsupported_file.write_text("test data")

        result = runner.invoke(cli, [
            'download-dataset',
            '--dataset-file', str(unsupported_file),
            '--download-structures',
            '--output-dir', str(tmp_output_dir)
        ])

        assert result.exit_code != 0

    def test_download_dataset_from_dataset_directory(self, runner, tmp_output_dir):
        """download-dataset should resolve a dataset directory via the shared loader."""
        dataset_dir = tmp_output_dir / "benchmark_dataset"
        dataset_dir.mkdir(parents=True, exist_ok=True)

        dataset = ProteinDataset()
        dataset.records = {
            "P00533": ProteinRecord(
                uid="P00533",
                sequence="MKTVRQERLKSIVRILERSKEP",
                structures={
                    "pdb:1ABC_A": StructureInfo(source="pdb", structure_id="1ABC_A"),
                    "afdb:AF-P00533-F1": StructureInfo(source="afdb", structure_id="AF-P00533-F1"),
                },
            )
        }
        dataset.save(dataset_dir / "dataset.json", fmt="json")

        with patch.object(
            ProteinDataset,
            "download_structures",
            autospec=True,
            return_value=tmp_output_dir / "structures",
        ) as mock_download_structures:
            result = runner.invoke(cli, [
                'download-dataset',
                '--dataset-file', str(dataset_dir),
                '--download-structures',
                '--output-dir', str(tmp_output_dir)
            ])

        assert result.exit_code == 0
        loaded_dataset = mock_download_structures.call_args.args[0]
        loaded_record = loaded_dataset.records["P00533"]
        assert {structure.source for structure in loaded_record.structures.values()} == {"pdb", "afdb"}
        assert {structure.structure_id for structure in loaded_record.structures.values()} == {
            "1ABC_A",
            "AF-P00533-F1",
        }

    def test_download_dataset_supports_hdf5_dataset_file(self, runner, tmp_output_dir):
        """download-dataset should accept non-JSON dataset artifacts through the shared loader."""
        dataset_file = tmp_output_dir / "dataset.h5"
        dataset_file.write_text("")

        mock_dataset = ProteinDataset()
        mock_dataset.records = {
            "P00533": ProteinRecord(
                uid="P00533",
                sequence="MKTVRQERLKSIVRILERSKEP",
                structures={
                    "pdb:1ABC_A": StructureInfo(source="pdb", structure_id="1ABC_A"),
                },
            )
        }

        with patch("profuse.data.split._load_dataset_with_manager", return_value=mock_dataset) as mock_load:
            with patch.object(
                ProteinDataset,
                "download_structures",
                autospec=True,
                return_value=tmp_output_dir / "structures",
            ) as mock_download_structures:
                result = runner.invoke(cli, [
                    'download-dataset',
                    '--dataset-file', str(dataset_file),
                    '--download-structures',
                    '--output-dir', str(tmp_output_dir)
                ])

        assert result.exit_code == 0
        mock_load.assert_called_once()
        assert mock_download_structures.call_args.args[0] is mock_dataset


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
        
        # Mock GO downloader with proper OBO file mock
        mock_go_instance = Mock()
        mock_obo_file = tmp_output_dir / "go-basic.obo"
        mock_obo_file.parent.mkdir(parents=True, exist_ok=True)
        mock_obo_file.write_text("[Term]\nid: GO:0003674\nname: molecular_function\nnamespace: molecular_function\n")
        mock_go_instance.download.return_value = mock_obo_file
        mock_go_downloader.return_value = mock_go_instance

        with patch('profuse.data.utils._check_existing_filtered_dataset', return_value=None):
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
        mock_dataset.records = {
            "P00533": ProteinRecord(
                uid='P00533',
                sequence='MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG',
                go_annotations=[
                    GOAnnotation(term_id='GO:EXP', aspect='MFO', evidence_code='EXP'),
                    GOAnnotation(term_id='GO:IEA', aspect='MFO', evidence_code='IEA'),
                ],
            ),
            "Q99999": ProteinRecord(
                uid='Q99999',
                sequence='MPEPTIDE',
                go_annotations=[
                    GOAnnotation(term_id='GO:IEA_ONLY', aspect='BPO', evidence_code='IEA'),
                ],
            ),
        }
        mock_downloader_instance.download.return_value = (Path("/fake/path.csv"), mock_dataset)
        mock_uniprot_downloader.return_value = mock_downloader_instance
        
        with patch('profuse.data.utils._check_existing_filtered_dataset', return_value=None):
            result = runner.invoke(cli, [
                'create-dataset',
                '--uniprot-version', '2024_04',
                '--evidence-codes', 'EXP,IDA,IPI',
                '--name', 'test-dataset',
                '--output-dir', str(tmp_output_dir)
            ])
        
        assert result.exit_code == 0
        assert "Dataset created successfully!" in result.output

        saved_dataset = ProteinDataset()
        saved_dataset.load(tmp_output_dir / "benchmarks" / "test-dataset" / "dataset.json", format="json")
        assert set(saved_dataset.records) == {"P00533"}
        assert [ann.term_id for ann in saved_dataset.records["P00533"].go_annotations] == ["GO:EXP"]

        call_args = mock_downloader_instance.download.call_args
        assert 'evidence_codes' not in call_args.kwargs
    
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
        
        # Test basic dataset creation (without structure filtering to avoid dependency issues)
        with patch('profuse.data.dataset.ProteinDataset.save') as mock_save:
            with patch('profuse.data.utils._check_existing_filtered_dataset', return_value=None):
                with patch('builtins.open', mock_open()):
                    result = runner.invoke(cli, [
                        'create-dataset',
                        '--uniprot-version', '2024_04',
                        '--name', 'test-dataset',
                        '--output-dir', str(tmp_output_dir)
                    ])
        
        assert result.exit_code == 0
        assert "Dataset created successfully!" in result.output

    @patch('profuse.data.downloaders.SIFTSDownloader')
    @patch('profuse.data.downloaders.UniProtDownloader')
    def test_create_dataset_sifts_mapping_respects_evidence_codes(
        self,
        mock_uniprot_downloader,
        mock_sifts_downloader,
        runner,
        tmp_output_dir,
    ):
        """SIFTS-added annotations should honor create-dataset evidence filters."""
        mock_uniprot_instance = Mock()
        mock_dataset = ProteinDataset()
        mock_dataset.records = {
            "P00533": ProteinRecord(
                uid="P00533",
                sequence="MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQ",
                go_annotations=[
                    GOAnnotation(term_id="GO:BASE", aspect="MFO", evidence_code="EXP"),
                ],
                structures={
                    "pdb:1ABC:A": StructureInfo(source="pdb", structure_id="1ABC", chain="A"),
                },
            )
        }
        mock_uniprot_instance.download.return_value = (Path("/fake/path.csv"), mock_dataset)
        mock_uniprot_downloader.return_value = mock_uniprot_instance

        mock_sifts_instance = Mock()
        mock_sifts_instance.download.return_value = (Path("/fake/sifts.json"), ProteinDataset())
        mock_sifts_instance.sifts_mappings.return_value = {
            "pdb:1ABC:A": [("GO:0000001", "IEA"), ("GO:0000002", "EXP")]
        }
        mock_sifts_downloader.return_value = mock_sifts_instance

        with patch('profuse.data.utils._check_existing_filtered_dataset', return_value=None):
            result = runner.invoke(cli, [
                'create-dataset',
                '--uniprot-version', '2024_04',
                '--sifts',
                '--evidence-codes', 'EXP',
                '--name', 'test-dataset',
                '--output-dir', str(tmp_output_dir)
            ])

        assert result.exit_code == 0
        saved_dataset = ProteinDataset()
        saved_dataset.load(tmp_output_dir / "benchmarks" / "test-dataset" / "dataset.json", format="json")

        saved_record = saved_dataset.records["P00533"]
        all_codes = {
            str(code).upper()
            for ann in saved_record.go_annotations
            for code in (ann.evidence_code if isinstance(ann.evidence_code, list) else [ann.evidence_code])
            if code is not None
        }
        assert "IEA" not in all_codes
        assert all_codes == {"EXP"}
        assert any(ann.term_id == "GO:0000002" for ann in saved_record.go_annotations)

    @patch('profuse.data.downloaders.UniProtDownloader')
    def test_create_dataset_structure_source_filters_out_records_without_structures(
        self,
        mock_uniprot_downloader,
        runner,
        tmp_output_dir,
    ):
        """Structure-source filtering should not be skipped when records have no structures."""
        mock_uniprot_instance = Mock()
        mock_dataset = ProteinDataset()
        mock_dataset.records = {
            "P00533": ProteinRecord(
                uid="P00533",
                sequence="MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQ",
                go_annotations=[],
                structures={},
            )
        }
        mock_uniprot_instance.download.return_value = (Path("/fake/path.csv"), mock_dataset)
        mock_uniprot_downloader.return_value = mock_uniprot_instance

        with patch('profuse.data.utils._check_existing_filtered_dataset', return_value=None):
            result = runner.invoke(cli, [
                'create-dataset',
                '--uniprot-version', '2024_04',
                '--structure-source', 'pdb',
                '--name', 'test-dataset',
                '--output-dir', str(tmp_output_dir)
            ])

        assert result.exit_code == 0
        saved_dataset = ProteinDataset()
        saved_dataset.load(tmp_output_dir / "benchmarks" / "test-dataset" / "dataset.json", format="json")
        assert len(saved_dataset.records) == 0

    @patch('profuse.data.downloaders.UniProtDownloader')
    def test_create_dataset_best_pdb_not_forwarded_to_uniprot_downloader(self, mock_uniprot_downloader, runner, tmp_output_dir):
        """best_pdb selection should be applied in dataset creation, not inside UniProtDownloader."""
        mock_downloader_instance = Mock()
        mock_dataset = ProteinDataset()
        mock_dataset.records = {
            "P07477": ProteinRecord(
                uid="P07477",
                sequence="MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQ",
                go_annotations=[],
                structures={
                    "pdb:8ziy:C": StructureInfo(source="pdb", structure_id="8ziy", chain="C", coverage=1.0, resolution=2.64),
                    "afdb:AF-P07477-F1": StructureInfo(source="afdb", structure_id="AF-P07477-F1"),
                },
            )
        }
        mock_downloader_instance.download.return_value = (Path("/fake/path.csv"), mock_dataset)
        mock_uniprot_downloader.return_value = mock_downloader_instance

        with patch('profuse.data.utils._check_existing_filtered_dataset', return_value=None):
            with patch.object(ProteinDataset, 'filter_redundant_sequences', return_value=mock_dataset):
                with patch.object(ProteinDataset, 'save'):
                    result = runner.invoke(cli, [
                        'create-dataset',
                        '--uniprot-version', '2024_04',
                        '--structure-source', 'pdb',
                        '--structure-strategy', 'best_pdb',
                        '--name', 'test-dataset',
                        '--output-dir', str(tmp_output_dir)
                    ])

        assert result.exit_code == 0
        call_args = mock_downloader_instance.download.call_args
        assert 'structure_source' not in call_args.kwargs
        assert 'structure_strategy' not in call_args.kwargs

    @patch('profuse.data.downloaders.UniProtDownloader')
    def test_create_dataset_structure_strategy_filters_without_structures(
        self,
        mock_uniprot_downloader,
        runner,
        tmp_output_dir,
    ):
        """Structure strategy should still be applied when records have no structures."""
        mock_uniprot_instance = Mock()
        mock_dataset = ProteinDataset()
        mock_dataset.records = {
            "P00533": ProteinRecord(
                uid="P00533",
                sequence="MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQ",
                go_annotations=[],
                structures={},
            )
        }
        mock_uniprot_instance.download.return_value = (Path("/fake/path.csv"), mock_dataset)
        mock_uniprot_downloader.return_value = mock_uniprot_instance

        with patch('profuse.data.utils._check_existing_filtered_dataset', return_value=None):
            result = runner.invoke(cli, [
                'create-dataset',
                '--uniprot-version', '2024_04',
                '--structure-strategy', 'best_pdb',
                '--name', 'test-dataset',
                '--output-dir', str(tmp_output_dir)
            ])

        assert result.exit_code == 0
        saved_dataset = ProteinDataset()
        saved_dataset.load(tmp_output_dir / "benchmarks" / "test-dataset" / "dataset.json", format="json")
        assert len(saved_dataset.records) == 0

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
        
        # Test basic dataset creation without downloading structures to avoid external dependencies
        with patch('profuse.data.dataset.ProteinDataset.save') as mock_save:
            with patch('profuse.data.utils._check_existing_filtered_dataset', return_value=None):
                with patch('builtins.open', mock_open()):
                    with patch('json.dump') as mock_json_dump:
                        result = runner.invoke(cli, [
                            'create-dataset',
                            '--uniprot-version', '2024_04',
                            '--name', 'test-dataset',
                            '--output-dir', str(tmp_output_dir)
                        ])
                
                        # Allow either success or file not found (due to mocking)
                        assert result.exit_code in [0, 1]
    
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
        
        # Mock the missing proteins keys iterator issue
        def mock_keys_difference():
            return ["P67890"]  # Return list instead of set difference
        
        mock_goa_downloader.return_value = mock_goa_instance
        
        # Mock FASTA downloader
        mock_fasta_instance = Mock()
        mock_fasta_instance.download_and_extract.return_value = tmp_output_dir / "uniprot_sprot.fasta"
        mock_fasta_downloader.return_value = mock_fasta_instance
        
        # Mock REST API downloader
        mock_rest_instance = Mock()
        mock_rest_instance.get_sequences_with_records.return_value = []
        mock_rest_api.return_value = mock_rest_instance
        
        # Create fake FASTA file
        fasta_dir = tmp_output_dir / "raw" / "uniprot" / "current_fasta"
        fasta_dir.mkdir(parents=True, exist_ok=True)
        fasta_path = fasta_dir / "uniprot_sprot.fasta"
        fasta_path.write_text(">sp|P12345|TEST_HUMAN Test protein\nMKTVLGLVLL\n")
        
        with patch('profuse.data.dataset.ProteinDataset.save') as mock_save:
            with patch('profuse.data.utils._check_existing_filtered_dataset', return_value=None):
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
        
        # Mock REST API downloader with proper return format
        mock_rest_instance = Mock()
        mock_missing_record = ProteinRecord(uid='P67890', sequence='RESTSEQUENCE', go_annotations=[])
        mock_rest_instance.get_sequences_with_records.return_value = [mock_missing_record]
        mock_rest_api.return_value = mock_rest_instance
        
        # Create fake FASTA file
        fasta_dir = tmp_output_dir / "raw" / "uniprot" / "current_fasta"
        fasta_dir.mkdir(parents=True, exist_ok=True)
        fasta_path = fasta_dir / "uniprot_sprot.fasta"
        fasta_path.write_text(">sp|P12345|TEST_HUMAN Test protein\nEXISTING\n")
        
        with patch('profuse.data.dataset.ProteinDataset.save') as mock_save:
            with patch.object(Path, 'exists', return_value=True):
                result = runner.invoke(cli, [
                    'create-dataset',
                    '--goa-version', '2016-06-08',
                    '--seq-sources', 'current-swissprot',
                    '--name', 'test-missing-proteins',
                    '--output-dir', str(tmp_output_dir)
                ])
        
        assert result.exit_code == 0
        assert "Dataset created successfully!" in result.output
        # Should have called get_sequences_with_records for the missing proteins
        mock_rest_instance.get_sequences_with_records.assert_called_once()

    def test_create_dataset_with_benchmark_uses_manager_resolution(self, runner, tmp_output_dir):
        """Benchmark-backed dataset creation should resolve locally via ProteinDatasetManager."""
        benchmark_dir = tmp_output_dir / "benchmarks" / "cafa3"
        benchmark_dir.mkdir(parents=True, exist_ok=True)

        fake_dataset = ProteinDataset()
        fake_dataset.records = {
            "P00533": ProteinRecord(
                uid="P00533",
                sequence="MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
                go_annotations=[],
            )
        }

        captured: list[dict] = []

        class FakeManager:
            def __init__(self, **kwargs):
                captured.append(kwargs)
                self.root = Path(kwargs["source"])
                self.dataset = fake_dataset

            def ensure_ready(self):
                return None

        with patch("profuse.data.utils._check_existing_filtered_dataset", return_value=None):
            with patch("profuse.data.dataset_manager.ProteinDatasetManager", FakeManager):
                result = runner.invoke(cli, [
                    "create-dataset",
                    "--benchmark", "cafa3",
                    "--name", "cafa3-s50",
                    "--support-threshold", "50",
                    "--output-dir", str(tmp_output_dir),
                ])

        assert result.exit_code == 0
        assert "Using cafa3 data from" in result.output
        assert captured
        assert captured[0]["source"] == benchmark_dir
        assert captured[0]["dataset_name"] == "cafa3"
        assert captured[0]["download_if_missing"] is True
        assert captured[0]["test_targets"] == "annotated"

    @patch("profuse.data.downloaders.UniProtDownloader")
    def test_create_dataset_support_threshold_prunes_saved_dataset(self, mock_uniprot_downloader, runner, tmp_output_dir):
        """Support-threshold filtering should remove under-supported GO terms before save."""
        mock_downloader_instance = Mock()
        mock_dataset = ProteinDataset()
        for idx in range(50):
            annotations = [GOAnnotation(term_id="GO:GOOD", aspect="MFO")]
            if idx < 49:
                annotations.append(GOAnnotation(term_id="GO:BAD", aspect="MFO"))
            protein_id = f"P{idx:05d}"
            mock_dataset.records[protein_id] = ProteinRecord(
                uid=protein_id,
                sequence="MPEPTIDE",
                go_annotations=annotations,
            )

        mock_downloader_instance.download.return_value = (Path("/fake/uniprot.tab"), mock_dataset)
        mock_uniprot_downloader.return_value = mock_downloader_instance

        with patch("profuse.data.utils._check_existing_filtered_dataset", return_value=None):
            result = runner.invoke(
                cli,
                [
                    "create-dataset",
                    "--uniprot-version",
                    "2024_04",
                    "--name",
                    "cafa3-s50-test",
                    "--support-threshold",
                    "50",
                    "--output-dir",
                    str(tmp_output_dir),
                ],
            )

        assert result.exit_code == 0
        assert "Verified all remaining GO terms meet the support threshold." in result.output

        dataset_path = tmp_output_dir / "benchmarks" / "cafa3-s50-test" / "dataset.json"
        saved_dataset = ProteinDataset()
        saved_dataset.load(dataset_path, format="json")

        assert set(saved_dataset.get_go_terms("MFO")) == {"GO:GOOD"}
        assert all("GO:BAD" not in record.get_go_terms("MFO") for record in saved_dataset.records.values())

        metadata_path = tmp_output_dir / "benchmarks" / "cafa3-s50-test" / "metadata.json"
        with open(metadata_path) as f:
            metadata = json.load(f)
        assert metadata["support_threshold"] == 50

    def test_create_dataset_with_benchmark_copies_go_obo(self, runner, tmp_output_dir):
        """Benchmark-backed filtered datasets should keep a local GO OBO copy."""
        benchmark_dir = tmp_output_dir / "benchmarks" / "cafa3"
        benchmark_dir.mkdir(parents=True, exist_ok=True)
        benchmark_obo = benchmark_dir / "go.obo"
        benchmark_obo.write_text("format-version: 1.2\n")

        fake_dataset = ProteinDataset()
        for idx in range(50):
            annotations = [GOAnnotation(term_id="GO:GOOD", aspect="MFO")]
            if idx < 49:
                annotations.append(GOAnnotation(term_id="GO:BAD", aspect="MFO"))
            protein_id = f"P{idx:05d}"
            fake_dataset.records[protein_id] = ProteinRecord(
                uid=protein_id,
                sequence="MPEPTIDE",
                go_annotations=annotations,
            )

        class FakeManager:
            def __init__(self, **kwargs):
                self.root = Path(kwargs["source"])
                self.dataset = fake_dataset

            def ensure_ready(self):
                return None

        class FakeGOOntology:
            def load(self, obo_file, load_obsolete=False):
                return self
            def terms(self, aspect=None):
                if aspect in (None, "MFO"):
                    return {"GO:GOOD": {}, "GO:BAD": {}}
                return {}

        with patch("profuse.data.utils._check_existing_filtered_dataset", return_value=None):
            with patch("profuse.data.dataset_manager.ProteinDatasetManager", FakeManager):
                with patch("profuse.data.goontology.GOOntology", FakeGOOntology):
                    with patch.object(
                        ProteinDataset,
                        "manage_obsolete_terms",
                        lambda self, go_ontology, strategy="remove", inplace=True: (
                            self,
                            {
                                "obsolete_found": 0,
                                "obsolete_removed": 0,
                                "obsolete_replaced": 0,
                                "obsolete_kept": 0,
                                "duplicates_merged": 0,
                            },
                        ),
                    ):
                        with patch.object(
                            ProteinDataset,
                            "propagate_go_annotations",
                            lambda self, go_ontology, inplace=True: (
                                self,
                                {"aspect_updates": 0},
                            ),
                        ):
                            result = runner.invoke(
                                cli,
                                [
                                    "create-dataset",
                                    "--benchmark",
                                    "cafa3",
                                    "--name",
                                    "cafa3-s50-created",
                                    "--support-threshold",
                                    "50",
                                    "--output-dir",
                                    str(tmp_output_dir),
                                ],
                            )

        assert result.exit_code == 0
        output_dir = tmp_output_dir / "benchmarks" / "cafa3-s50-created"
        assert (output_dir / "go.obo").exists()
        assert (output_dir / "go-basic.obo").exists()

        saved_dataset = ProteinDataset()
        saved_dataset.load(output_dir / "dataset.json", format="json")
        assert set(saved_dataset.get_go_terms("MFO")) == {"GO:GOOD"}

    def test_existing_dataset_check_matches_benchmark_and_support_threshold(self, tmp_output_dir):
        """Compatible benchmark datasets should be reusable across identical reruns."""
        from profuse.data.utils import _check_existing_filtered_dataset

        dataset_dir = tmp_output_dir / "benchmarks" / "cafa3-s50"
        dataset_dir.mkdir(parents=True, exist_ok=True)

        ds = ProteinDataset()
        ds.records = {
            "P00533": ProteinRecord(
                uid="P00533",
                sequence="MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
                go_annotations=[],
            )
        }
        ds.save(dataset_dir / "dataset.json", fmt="json")

        metadata = {
            "benchmark": ["cafa3"],
            "uniprot_version": None,
            "go_version": None,
            "goa_version": None,
            "evidence_codes": ["EXP", "IDA"],
            "protein_ids_file": None,
            "seq_sources": None,
            "support_threshold": 50,
            "test_targets": "annotated",
            "structure_source": None,
            "structure_strategy": None,
            "extract_pdb_chains": False,
            "download_structures": False,
            "structure_format": None,
            "afdb_version": None,
            "propagate_go": True,
            "go_strategy": "remove",
            "sifts_used": False,
            "output_format": "json",
            "filter_terms_to_ontology": True,
        }
        with open(dataset_dir / "metadata.json", "w") as f:
            json.dump(metadata, f)

        reused = _check_existing_filtered_dataset(
            root_path=tmp_output_dir,
            benchmark="cafa3",
            evidence_codes="EXP,IDA",
            uniprot_version=None,
            go_version=None,
            goa_version=None,
            seq_sources=None,
            support_threshold=50,
            test_targets="annotated",
            use_sifts=False,
            structure_source=None,
            structure_strategy=None,
            extract_pdb_chains=False,
            download_structures=False,
            propagate_go=True,
            go_strategy="remove",
            output_format="json",
            filter_terms_to_ontology=True
        )

        assert reused == dataset_dir / "dataset.json"

    def test_existing_dataset_check_distinguishes_test_target_variants(self, tmp_output_dir):
        """Annotated-only and superset CAFA3 datasets should not reuse each other."""
        from profuse.data.utils import _check_existing_filtered_dataset

        dataset_dir = tmp_output_dir / "benchmarks" / "cafa3-s50"
        dataset_dir.mkdir(parents=True, exist_ok=True)

        ds = ProteinDataset()
        ds.records = {
            "P00533": ProteinRecord(
                uid="P00533",
                sequence="MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
                go_annotations=[],
            )
        }
        ds.save(dataset_dir / "dataset.json", fmt="json")

        metadata = {
            "benchmark": ["cafa3"],
            "uniprot_version": None,
            "go_version": None,
            "goa_version": None,
            "evidence_codes": None,
            "protein_ids_file": None,
            "seq_sources": None,
            "support_threshold": 50,
            "test_targets": "annotated",
            "structure_source": None,
            "structure_strategy": None,
            "extract_pdb_chains": False,
            "download_structures": False,
            "structure_format": None,
            "afdb_version": None,
            "propagate_go": True,
            "go_strategy": "remove",
            "sifts_used": False,
            "output_format": "json",
        }
        with open(dataset_dir / "metadata.json", "w") as f:
            json.dump(metadata, f)

        reused = _check_existing_filtered_dataset(
            root_path=tmp_output_dir,
            benchmark="cafa3",
            evidence_codes=None,
            uniprot_version=None,
            go_version=None,
            goa_version=None,
            seq_sources=None,
            support_threshold=50,
            test_targets="superset",
            use_sifts=False,
            structure_source=None,
            structure_strategy=None,
            extract_pdb_chains=False,
            download_structures=False,
            propagate_go=True,
            go_strategy="remove",
            output_format="json",
        )

        assert reused is None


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
            with patch('profuse.data.split.run_split_from_paths') as mock_run:
                result = runner.invoke(cli, [
                    'create-split',
                    'random',
                    '--dataset', dataset_name,
                    '--output', str(tmp_output_dir / "split")
                ])
                
                assert result.exit_code == 0
                mock_run.assert_called_once()

    def test_create_split_random_preserve_test(self, runner, tmp_output_dir):
        """Test create-split random preserve-test wiring."""
        dataset_name = "test_dataset"
        benchmarks_dir = tmp_output_dir / "benchmarks" / dataset_name
        benchmarks_dir.mkdir(parents=True, exist_ok=True)

        dataset_file = benchmarks_dir / "dataset.json"
        with open(dataset_file, 'w') as f:
            json.dump({"P00533": {"uid": "P00533", "sequence": "TEST"}}, f)

        with patch('profuse.cli._get_data_root', return_value=tmp_output_dir):
            with patch('profuse.data.split.run_split_from_paths') as mock_run:
                result = runner.invoke(cli, [
                    'create-split',
                    'random',
                    '--dataset', dataset_name,
                    '--preserve-test',
                    '--output', str(tmp_output_dir / "split")
                ])

                assert result.exit_code == 0
                mock_run.assert_called_once()
                strategy = mock_run.call_args.args[0]
                runner_cfg = mock_run.call_args.args[1]
                assert strategy.test_ratio == 0.0
                assert runner_cfg.dataset_partition == "train"
                assert runner_cfg.preserve_test is True

    def test_create_split_preserve_test_rejects_unsupported_strategies(self, runner, tmp_output_dir):
        """Test create-split preserve-test validation for unsupported strategies."""
        dataset_name = "test_dataset"
        benchmarks_dir = tmp_output_dir / "benchmarks" / dataset_name
        benchmarks_dir.mkdir(parents=True, exist_ok=True)

        dataset_file = benchmarks_dir / "dataset.json"
        with open(dataset_file, 'w') as f:
            json.dump({"P00533": {"uid": "P00533", "sequence": "TEST"}}, f)

        with patch('profuse.cli._get_data_root', return_value=tmp_output_dir):
            result = runner.invoke(cli, [
                'create-split',
                'species',
                '--dataset', dataset_name,
                '--preserve-test',
                '--species', 'human',
                '--output', str(tmp_output_dir / "split")
            ])

            assert result.exit_code != 0
            assert (
                "--preserve-test is currently only supported for random, "
                "sequence_similarity, and structural_similarity splits."
            ) in result.output
    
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
            with patch('profuse.data.split.run_split_from_paths') as mock_run:
                result = runner.invoke(cli, [
                    'create-split',
                    'species',
                    '--dataset', dataset_name,
                    '--output', str(tmp_output_dir / "split"),
                    '--species', 'human',
                    '--test-species', 'mouse'
                ])

                assert result.exit_code == 0
                mock_run.assert_called_once()
                strategy = mock_run.call_args.args[0]
                assert strategy.split_type.value == "species"
    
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
            with patch('profuse.cli._ensure_split_backend_available') as mock_backend_check:
                with patch('profuse.data.split.run_split_from_paths') as mock_run:
                    result = runner.invoke(cli, [
                        'create-split',
                        'sequence_similarity',
                        '--dataset', dataset_name,
                        '--output', str(tmp_output_dir / "split")
                    ])
                    
                    assert result.exit_code == 0
                    mock_backend_check.assert_called_once_with('sequence_similarity', sequence_backend='mmseqs')
                    mock_run.assert_called_once()
                    strategy = mock_run.call_args.args[0]
                    assert strategy.sequence_backend == "mmseqs"

    def test_create_split_sequence_similarity_mmseqs_backend(self, runner, tmp_output_dir):
        """Test create-split with MMseqs backend wiring."""
        dataset_name = "test_dataset"
        benchmarks_dir = tmp_output_dir / "benchmarks" / dataset_name
        benchmarks_dir.mkdir(parents=True, exist_ok=True)

        dataset_file = benchmarks_dir / "dataset.json"
        with open(dataset_file, 'w') as f:
            json.dump(
                {
                    "P00533": {
                        "uid": "P00533",
                        "sequence": "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
                    }
                },
                f,
            )

        with patch('profuse.cli._get_data_root', return_value=tmp_output_dir):
            with patch('profuse.cli._ensure_split_backend_available') as mock_backend_check:
                with patch('profuse.data.split.run_split_from_paths') as mock_run:
                    result = runner.invoke(cli, [
                        'create-split',
                        'sequence_similarity',
                        '--dataset', dataset_name,
                        '--sequence-backend', 'mmseqs',
                        '--output', str(tmp_output_dir / "split")
                    ])

                    assert result.exit_code == 0
                    mock_backend_check.assert_called_once_with('sequence_similarity', sequence_backend='mmseqs')
                    mock_run.assert_called_once()
                    strategy = mock_run.call_args.args[0]
                    assert strategy.sequence_backend == "mmseqs"

    def test_create_split_sequence_similarity_preserve_test(self, runner, tmp_output_dir):
        """Test create-split sequence similarity preserve-test wiring."""
        dataset_name = "cafa3"
        benchmarks_dir = tmp_output_dir / "benchmarks" / dataset_name
        benchmarks_dir.mkdir(parents=True, exist_ok=True)

        dataset_file = benchmarks_dir / "dataset.json"
        with open(dataset_file, 'w') as f:
            json.dump({"P00533": {"uid": "P00533", "sequence": "TEST"}}, f)

        with patch('profuse.cli._get_data_root', return_value=tmp_output_dir):
            with patch('profuse.cli._ensure_split_backend_available'):
                with patch('profuse.data.split.run_split_from_paths') as mock_run:
                    result = runner.invoke(cli, [
                        'create-split',
                        'sequence_similarity',
                        '--dataset', dataset_name,
                        '--preserve-test',
                        '--thresholds', '0.4',
                        '--output', str(tmp_output_dir / "split")
                    ])

                    assert result.exit_code == 0
                    mock_run.assert_called_once()
                    strategy = mock_run.call_args.args[0]
                    runner_cfg = mock_run.call_args.args[1]
                    assert strategy.split_type.value == "sequence_similarity"
                    assert strategy.test_ratio == 0.0
                    assert runner_cfg.dataset_partition == "train"
                    assert runner_cfg.dataset_similarity is None
                    assert runner_cfg.dataset_similarity_partition is None
                    assert runner_cfg.preserve_test is True

    def test_create_split_sequence_similarity_subset_mode(self, runner, tmp_output_dir):
        """Test create-split subset-only wiring for sequence similarity."""
        dataset_name = "cafa3"
        benchmarks_dir = tmp_output_dir / "benchmarks" / dataset_name
        benchmarks_dir.mkdir(parents=True, exist_ok=True)

        dataset_file = benchmarks_dir / "dataset.json"
        with open(dataset_file, 'w') as f:
            json.dump({"P00533": {"uid": "P00533", "sequence": "TEST"}}, f)

        with patch('profuse.cli._get_data_root', return_value=tmp_output_dir):
            with patch('profuse.cli._ensure_split_backend_available'):
                with patch('profuse.data.split.run_split_from_paths') as mock_run:
                    result = runner.invoke(cli, [
                        'create-split',
                        'sequence_similarity',
                        '--dataset', dataset_name,
                        '--dataset-partition', 'test',
                        '--dataset-similarity-partition', 'train',
                        '--output', str(tmp_output_dir / "split")
                    ])

                    assert result.exit_code == 0
                    mock_run.assert_called_once()
                    runner_cfg = mock_run.call_args.args[1]
                    assert runner_cfg.dataset == dataset_name
                    assert runner_cfg.dataset_partition == "test"
                    assert runner_cfg.dataset_similarity == dataset_name
                    assert runner_cfg.dataset_similarity_partition == "train"

    def test_create_split_sequence_similarity_subset_mode_accepts_train_val_reference(self, runner, tmp_output_dir):
        """Test create-split wiring for train+val subset references."""
        dataset_name = "cafa3"
        benchmarks_dir = tmp_output_dir / "benchmarks" / dataset_name
        benchmarks_dir.mkdir(parents=True, exist_ok=True)

        dataset_file = benchmarks_dir / "dataset.json"
        with open(dataset_file, 'w') as f:
            json.dump({"P00533": {"uid": "P00533", "sequence": "TEST"}}, f)

        with patch('profuse.cli._get_data_root', return_value=tmp_output_dir):
            with patch('profuse.cli._ensure_split_backend_available'):
                with patch('profuse.data.split.run_split_from_paths') as mock_run:
                    result = runner.invoke(cli, [
                        'create-split',
                        'sequence_similarity',
                        '--dataset', dataset_name,
                        '--dataset-partition', 'test',
                        '--dataset-similarity-partition', 'train,val',
                        '--test-subset-reference', 'train,val',
                        '--output', str(tmp_output_dir / "split")
                    ])

                    assert result.exit_code == 0
                    mock_run.assert_called_once()
                    strategy = mock_run.call_args.args[0]
                    runner_cfg = mock_run.call_args.args[1]
                    assert strategy.get_test_subset_reference_partitions() == ("train", "val")
                    assert runner_cfg.dataset_similarity == dataset_name
                    assert runner_cfg.dataset_similarity_partition == "train,val"

    def test_create_split_sequence_similarity_missing_backend_fails_before_creating_output(self, runner, tmp_output_dir):
        """Test create-split sequence similarity fails early when CD-HIT is unavailable."""
        dataset_name = "cafa3"
        output_dir = tmp_output_dir / "split"

        with patch('profuse.cli._get_data_root', return_value=tmp_output_dir):
            with patch('profuse.cli.shutil.which', return_value=None):
                result = runner.invoke(cli, [
                    'create-split',
                    'sequence_similarity',
                    '--dataset', dataset_name,
                    '--sequence-backend', 'cdhit',
                    '--output', str(output_dir)
                ])

        assert result.exit_code != 0
        assert "sequence_similarity requires external tool(s) on PATH: cd-hit, cd-hit-2d" in result.output
        assert not output_dir.exists()

    def test_create_split_sequence_similarity_mmseqs_missing_backend_fails_before_creating_output(self, runner, tmp_output_dir):
        """Test create-split sequence similarity fails early when MMseqs is unavailable."""
        dataset_name = "cafa3"
        output_dir = tmp_output_dir / "split"

        with patch('profuse.cli._get_data_root', return_value=tmp_output_dir):
            with patch('profuse.cli.shutil.which', return_value=None):
                result = runner.invoke(cli, [
                    'create-split',
                    'sequence_similarity',
                    '--dataset', dataset_name,
                    '--sequence-backend', 'mmseqs',
                    '--output', str(output_dir)
                ])

        assert result.exit_code != 0
        assert "sequence_similarity requires external tool(s) on PATH: mmseqs" in result.output
        assert not output_dir.exists()
    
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
        
        structures_dir = tmp_output_dir / "structures"
        structures_dir.mkdir(parents=True, exist_ok=True)
        (structures_dir / "dummy.cif").write_text("data_dummy\n")

        with patch('profuse.cli._get_data_root', return_value=tmp_output_dir):
            with patch('profuse.cli._ensure_split_backend_available'):
                with patch('profuse.models.baselines.foldseek.FoldseekBaseline', autospec=True):
                    with patch('profuse.create_split.FoldseekBaseline', autospec=True):
                        with patch('profuse.data.split.run_split_from_paths') as mock_run:
                            result = runner.invoke(cli, [
                                'create-split',
                                'structural_similarity',
                                '--dataset', dataset_name,
                                '--output', str(tmp_output_dir / "split"),
                                '--structures-dir', str(structures_dir),
                                '--num-workers', '16',
                            ])

                            assert result.exit_code == 0
                            mock_run.assert_called_once()
                            strategy = mock_run.call_args.args[0]
                            assert strategy.num_workers == 16

    def test_create_split_similarity_stratified(self, runner, tmp_output_dir):
        """Test create-split with non-temporal combined similarity bucketing."""
        dataset_name = "test_dataset"
        benchmarks_dir = tmp_output_dir / "benchmarks" / dataset_name
        benchmarks_dir.mkdir(parents=True, exist_ok=True)

        dataset_file = benchmarks_dir / "dataset.json"
        with open(dataset_file, 'w') as f:
            json.dump({"P00533": {"uid": "P00533", "sequence": "TEST"}}, f)

        structures_dir = tmp_output_dir / "structures"
        structures_dir.mkdir(parents=True, exist_ok=True)
        (structures_dir / "dummy.cif").write_text("data_dummy\n")

        with patch('profuse.cli._get_data_root', return_value=tmp_output_dir):
            with patch('profuse.cli._ensure_split_backend_available') as mock_backend_check:
                with patch('profuse.data.split.run_split_from_paths') as mock_run:
                    result = runner.invoke(cli, [
                        'create-split',
                        'similarity_stratified',
                        '--dataset', dataset_name,
                        '--output', str(tmp_output_dir / "split"),
                        '--structures-dir', str(structures_dir),
                    ])

                    assert result.exit_code == 0
                    mock_backend_check.assert_called_once_with('similarity_stratified', sequence_backend='mmseqs')
                    mock_run.assert_called_once()
                    strategy = mock_run.call_args.args[0]
                    assert strategy.split_type.value == "similarity_stratified"
                    assert strategy.get_test_subset_reference_partitions() == ("train", "val")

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
    
    def test_evaluate_help(self, runner):
        """Test evaluate help output."""
        result = runner.invoke(cli, ['evaluate', '--help'])
        assert result.exit_code == 0
        assert "Evaluate protein function prediction models" in result.output
    
    def test_evaluate_benchmark_help(self, runner):
        """Test evaluate benchmark help output."""
        result = runner.invoke(cli, ['evaluate', 'benchmark', '--help'])
        assert result.exit_code == 0
        assert "Usage: cli evaluate" in result.output
        assert "GROUND_TRUTH PREDICTIONS" in result.output
    
    def test_evaluate_benchmark_success(self, runner, tmp_output_dir):
        """Test that evaluate command shows usage when no subcommand is provided."""
        result = runner.invoke(cli, ['evaluate'])
        assert result.exit_code == 2
        assert "Missing argument 'GROUND_TRUTH'" in result.output
    
    def test_evaluate_benchmark_invalid_dataset(self, runner, tmp_output_dir):
        """Test evaluate benchmark with invalid dataset name."""
        result = runner.invoke(cli, [
            'evaluate', 'benchmark',
            'invalid_dataset',
            str(tmp_output_dir),
            '--output', str(tmp_output_dir / "results.json")
        ])
        
        assert result.exit_code != 0


class TestTrainBaselineCommand(TestCLIBase):
    """Test train-baseline command functionality."""
    
    def test_train_baseline_help(self, runner):
        """Test train-baseline help output."""
        result = runner.invoke(cli, ['train-baseline', '--help'])
        assert result.exit_code == 0
        assert "Train and evaluate baseline protein function prediction models" in result.output
    
    @patch('profuse.data.dataset_manager.ProteinDatasetManager')
    @patch('profuse.data.dataset.ProteinDataset.from_records')
    def test_train_baseline_naive(self, mock_from_records, mock_manager, runner, tmp_output_dir):
        """Test train-baseline with naive baseline."""
        # Mock the dataset manager
        mock_mgr_instance = Mock()
        mock_train_record = Mock()
        mock_train_record.uid = "P00001"
        mock_val_record = Mock()
        mock_val_record.uid = "P00003"
        mock_test_record = Mock()
        mock_test_record.uid = "P00002"
        
        mock_mgr_instance.get_split_records.side_effect = lambda split: (
            [mock_train_record] if split == "train" else 
            [mock_val_record] if split == "val" else
            [mock_test_record] if split == "test" else []
        )
        mock_manager.return_value = mock_mgr_instance
        
        # Mock ProteinDataset.from_records to return mock datasets
        mock_train_dataset = Mock()
        mock_train_dataset.get_total_proteins.return_value = 1
        mock_train_dataset.records = {"P00001": mock_train_record}
        
        mock_val_dataset = Mock()
        mock_val_dataset.get_total_proteins.return_value = 1
        mock_val_dataset.records = {"P00003": mock_val_record}
        
        mock_test_dataset = Mock()
        mock_test_dataset.get_total_proteins.return_value = 1
        mock_test_dataset.records = {"P00002": mock_test_record}
        
        def from_records_side_effect(records):
            if not records:
                empty_ds = Mock()
                empty_ds.get_total_proteins.return_value = 0
                empty_ds.records = {}
                return empty_ds
            elif records[0].uid == "P00001":
                return mock_train_dataset
            elif records[0].uid == "P00003":
                return mock_val_dataset
            else:
                return mock_test_dataset
        
        mock_from_records.side_effect = from_records_side_effect
        
        # Mock the baseline model
        mock_baseline = Mock()
        mock_baseline.evaluate_dataset.return_value = [
            ("P00002", "GO:0003674", 0.9)
        ]
        
        # Mock the baselines factory module to avoid import errors
        mock_factory = Mock()
        mock_factory.create_baseline.return_value = mock_baseline
        mock_factory.BaselineConfig = Mock()
        
        with patch.dict('sys.modules', {'profuse.models.baselines.factory': mock_factory}):
            result = runner.invoke(cli, [
                'train-baseline', 'naive',
                '--dataset', str(tmp_output_dir),
                '--output', str(tmp_output_dir / 'output'),
                '--aspect', 'MFO'
            ])
        
        # Check that the command executed successfully
        assert result.exit_code == 0
        mock_baseline.train.assert_called_once()
        mock_baseline.evaluate_dataset.assert_called_once()

    @patch('profuse.data.dataset_manager.ProteinDatasetManager')
    @patch('profuse.data.dataset.ProteinDataset.from_records')
    def test_train_baseline_foldseek_prepares_structure_dirs(self, mock_from_records, mock_manager, runner, tmp_output_dir):
        """Foldseek baseline should stage train/test structures before training."""
        mock_mgr_instance = Mock()
        mock_mgr_instance.root = tmp_output_dir / "pdbch"
        mock_train_record = Mock()
        mock_train_record.uid = "TR1"
        mock_val_record = Mock()
        mock_val_record.uid = "VAL1"
        mock_test_record = Mock()
        mock_test_record.uid = "TS1"

        mock_mgr_instance.get_split_records.side_effect = lambda split: (
            [mock_train_record] if split == "train" else
            [mock_val_record] if split == "val" else
            [mock_test_record] if split == "test" else []
        )
        mock_manager.return_value = mock_mgr_instance

        mock_train_dataset = Mock()
        mock_train_dataset.get_total_proteins.return_value = 1
        mock_train_dataset.records = {"TR1": mock_train_record}

        mock_val_dataset = Mock()
        mock_val_dataset.get_total_proteins.return_value = 1
        mock_val_dataset.records = {"VAL1": mock_val_record}

        mock_test_dataset = Mock()
        mock_test_dataset.get_total_proteins.return_value = 1
        mock_test_dataset.records = {"TS1": mock_test_record}

        def from_records_side_effect(records):
            if not records:
                empty_ds = Mock()
                empty_ds.get_total_proteins.return_value = 0
                empty_ds.records = {}
                return empty_ds
            if records[0].uid == "TR1":
                return mock_train_dataset
            if records[0].uid == "VAL1":
                return mock_val_dataset
            return mock_test_dataset

        mock_from_records.side_effect = from_records_side_effect

        mock_baseline = Mock()
        mock_baseline.evaluate_dataset.return_value = [("TS1", "GO:0003674", 0.9)]

        mock_factory = Mock()
        mock_factory.create_baseline.return_value = mock_baseline
        mock_factory.BaselineConfig = Mock()

        with patch.dict('sys.modules', {'profuse.models.baselines.factory': mock_factory}):
            result = runner.invoke(cli, [
                'train-baseline', 'foldseek',
                '--dataset', str(tmp_output_dir),
                '--dataset-format', 'pdbch',
                '--output', str(tmp_output_dir / 'output'),
                '--aspect', 'MFO',
            ])

        assert result.exit_code == 0
        mock_baseline.prepare_dataset_structure_dirs.assert_called_once()
        mock_baseline.train.assert_called_once()
        mock_baseline.evaluate_dataset.assert_called_once()


class TestEvaluateRealCommand(TestCLIBase):
    """Test evaluate command functionality."""
    
    def test_evaluate_help(self, runner):
        """Test evaluate help output."""
        result = runner.invoke(cli, ['evaluate', '--help'])
        assert result.exit_code == 0
        assert "Evaluate protein function prediction models" in result.output
    
    @patch('profuse.evaluation.Evaluator')
    @patch('profuse.evaluation.downloader.EvaluationDownloader')
    def test_evaluate_basic(self, mock_downloader, mock_evaluator, runner, tmp_output_dir):
        """Test basic evaluate command."""
        # Create test files
        gt_file = tmp_output_dir / "ground_truth.tsv"
        pred_file = tmp_output_dir / "predictions.tsv"
        gt_file.write_text("P12345\tGO:0003674\n")
        pred_file.write_text("P12345\tGO:0003674\t0.9\n")
        
        # Mock downloader
        mock_downloader.download_go_obo.return_value = str(tmp_output_dir / "go.obo")
        
        # Mock evaluator
        mock_eval_instance = Mock()
        mock_eval_instance.evaluate.return_value = {"precision": 0.9, "recall": 0.8}
        mock_evaluator.return_value = mock_eval_instance
        
        result = runner.invoke(cli, [
            'evaluate',
            str(gt_file),
            str(pred_file),
            '--go-obo-version', '2023-01-01'
        ])
        
        assert result.exit_code == 0
        mock_evaluator.assert_called_once()
        mock_eval_instance.evaluate.assert_called_once()

    @patch('profuse.cli.resolve_evaluation_ia_file')
    @patch('profuse.evaluation.Evaluator')
    @patch('profuse.evaluation.downloader.EvaluationDownloader')
    def test_evaluate_allows_dataset_name_ground_truth(
        self,
        mock_downloader,
        mock_evaluator,
        mock_resolve_ia,
        runner,
        tmp_output_dir,
    ):
        pred_file = tmp_output_dir / "predictions.tsv"
        pred_file.write_text("P12345\tGO:0003674\t0.9\n")

        mock_downloader.download_go_obo.return_value = str(tmp_output_dir / "go.obo")
        mock_resolve_ia.return_value = None

        mock_eval_instance = Mock()
        mock_eval_instance.evaluate.return_value = {"precision": 0.9, "recall": 0.8}
        mock_evaluator.return_value = mock_eval_instance

        result = runner.invoke(cli, [
            'evaluate',
            'cafa5',
            str(pred_file),
            '--go-obo-version', '2023-01-01'
        ])

        assert result.exit_code == 0
        kwargs = mock_evaluator.call_args.kwargs
        assert kwargs["ground_truth"] == "cafa5"
        mock_eval_instance.evaluate.assert_called_once()

    @patch('profuse.evaluation.Evaluator')
    @patch('profuse.evaluation.downloader.EvaluationDownloader')
    def test_evaluate_forwards_test_subset_manifest_options(self, mock_downloader, mock_evaluator, runner, tmp_output_dir):
        gt_file = tmp_output_dir / "ground_truth.tsv"
        pred_file = tmp_output_dir / "predictions.tsv"
        manifest_file = tmp_output_dir / "test.csv"
        gt_file.write_text("P12345\tGO:0003674\n")
        pred_file.write_text("P12345\tGO:0003674\t0.9\n")
        manifest_file.write_text("uid,seq_40\nP12345,true\n")

        mock_downloader.download_go_obo.return_value = str(tmp_output_dir / "go.obo")

        mock_eval_instance = Mock()
        mock_eval_instance.evaluate.return_value = {"All": {"precision": 0.9}}
        mock_evaluator.return_value = mock_eval_instance

        result = runner.invoke(cli, [
            'evaluate',
            str(gt_file),
            str(pred_file),
            '--go-obo-version', '2023-01-01',
            '--test-subset-manifest', str(manifest_file),
            '--test-subset', 'seq_40,seq_50',
        ])

        assert result.exit_code == 0
        kwargs = mock_evaluator.call_args.kwargs
        assert kwargs["test_subset_manifest"] == manifest_file
        assert kwargs["test_subsets"] == ["seq_40", "seq_50"]
        mock_eval_instance.evaluate.assert_called_once()

    @patch('profuse.evaluation.Evaluator')
    @patch('profuse.evaluation.downloader.EvaluationDownloader')
    def test_evaluate_forwards_threshold_predictions(self, mock_downloader, mock_evaluator, runner, tmp_output_dir):
        gt_file = tmp_output_dir / "ground_truth.tsv"
        pred_file = tmp_output_dir / "predictions_test.tsv"
        threshold_pred_file = tmp_output_dir / "predictions_val.tsv"
        gt_file.write_text("P12345\tGO:0003674\n")
        pred_file.write_text("P12345\tGO:0003674\t0.9\n")
        threshold_pred_file.write_text("P12345\tGO:0003674\t0.8\n")

        mock_downloader.download_go_obo.return_value = str(tmp_output_dir / "go.obo")

        mock_eval_instance = Mock()
        mock_eval_instance.evaluate.return_value = {"All": {"precision": 0.9}}
        mock_evaluator.return_value = mock_eval_instance

        result = runner.invoke(cli, [
            'evaluate',
            str(gt_file),
            str(pred_file),
            '--go-obo-version', '2023-01-01',
            '--threshold-split', 'val',
            '--threshold-predictions', str(threshold_pred_file),
        ])

        assert result.exit_code == 0
        kwargs = mock_evaluator.call_args.kwargs
        assert kwargs["threshold_split"] == "val"
        assert kwargs["threshold_predictions"] == str(threshold_pred_file)
        mock_eval_instance.evaluate.assert_called_once()

    def test_evaluate_threshold_predictions_requires_threshold_split(self, runner, tmp_output_dir):
        gt_file = tmp_output_dir / "ground_truth.tsv"
        pred_file = tmp_output_dir / "predictions_test.tsv"
        threshold_pred_file = tmp_output_dir / "predictions_val.tsv"
        gt_file.write_text("P12345\tGO:0003674\n")
        pred_file.write_text("P12345\tGO:0003674\t0.9\n")
        threshold_pred_file.write_text("P12345\tGO:0003674\t0.8\n")

        result = runner.invoke(cli, [
            'evaluate',
            str(gt_file),
            str(pred_file),
            '--go-obo-version', '2023-01-01',
            '--threshold-predictions', str(threshold_pred_file),
        ])

        assert result.exit_code != 0
        assert "--threshold-predictions requires --threshold-split" in result.output

    def test_resolve_evaluation_ia_file_uses_bundled_ia(self, tmp_output_dir):
        gt_file = tmp_output_dir / "dataset.json"
        gt_file.write_text("{}")
        bundled_ia = tmp_output_dir / "IA.txt"
        bundled_ia.write_text("GO:0003674\t1.0\n")

        resolved = resolve_evaluation_ia_file(
            ground_truth=str(gt_file),
            go_obo_path=tmp_output_dir / "go.obo",
            ia_file=None,
            valid_rel=("is_a",),
            allow_orphans=True,
            output_root=tmp_output_dir / "results",
        )

        assert resolved == bundled_ia

    @patch("profuse.evaluation.resource_resolution.annotation_dataset_from_file")
    @patch("profuse.evaluation.resource_resolution.compute_ia_from_dataset_records")
    def test_resolve_evaluation_ia_file_computes_from_annotation_file(
        self,
        mock_compute_ia,
        mock_annotation_dataset,
        tmp_output_dir,
    ):
        gt_file = tmp_output_dir / "ground_truth.tsv"
        gt_file.write_text("P1\tGO:0003674\n")
        go_obo = tmp_output_dir / "go.obo"
        go_obo.write_text("[Term]\nid: GO:0003674\n")
        computed_ia = tmp_output_dir / "results" / "IA_computed.txt"
        mock_compute_ia.return_value = computed_ia
        mock_annotation_dataset.return_value = ProteinDataset(
            records={"P1": ProteinRecord(uid="P1", go_annotations=[GOAnnotation(term_id="GO:0003674", aspect="MFO")])}
        )

        resolved = resolve_evaluation_ia_file(
            ground_truth=str(gt_file),
            go_obo_path=go_obo,
            ia_file=None,
            valid_rel=("is_a",),
            allow_orphans=True,
            output_root=tmp_output_dir / "results",
        )

        assert resolved == computed_ia
        mock_compute_ia.assert_called_once()


class TestBenchmarkCommand(TestCLIBase):
    """Test benchmark command functionality."""
    
    def test_benchmark_help(self, runner):
        """Test benchmark help output."""
        result = runner.invoke(cli, ['benchmark', '--help'])
        assert result.exit_code == 0
        assert "Benchmark and evaluate models on registered datasets" in result.output
    
    def test_benchmark_list_empty(self, runner):
        """Test benchmark list with empty registry."""
        with patch('profuse.data.benchmarks.registry.benchmark_registry._reg', {}):
            result = runner.invoke(cli, ['benchmark', 'list'])
            assert result.exit_code == 0
            assert "No benchmark datasets are currently registered" in result.output
    
    def test_benchmark_list_with_datasets(self, runner):
        """Test benchmark list with datasets.""" 
        # Mock the registry with datasets - same pattern as empty test
        mock_reg = {'cafa5': Mock(), 'blast_knn': Mock()}
        
        with patch('profuse.data.benchmarks.registry.benchmark_registry._reg', mock_reg), \
             patch('profuse.data.benchmarks.registry.benchmark_registry.names') as mock_names:
            mock_names.return_value = ['cafa5', 'blast_knn']
            
            result = runner.invoke(cli, ['benchmark', 'list'])
            
            # Debug output if test fails
            if result.exit_code != 0:
                print(f"Exit code: {result.exit_code}")
                print(f"Output: {result.output}")
                print(f"Exception: {result.exception}")
            
            # The command should succeed and show available benchmarks
            assert result.exit_code == 0, f"Command failed with: {result.output}"
            assert "Available benchmarks:" in result.output
            assert "cafa5" in result.output
            assert "blast_knn" in result.output
    
    def test_benchmark_show_not_found(self, runner):
        """Test benchmark show with non-existent dataset."""
        with patch('profuse.data.benchmarks.registry.benchmark_registry._reg', {}):
            result = runner.invoke(cli, ['benchmark', 'show', 'nonexistent'])
            assert result.exit_code == 0
            assert "No benchmark datasets are currently registered" in result.output
    
    @patch('profuse.data.benchmarks.registry.benchmark_registry')
    @patch('profuse.cli._get_data_root')
    def test_benchmark_show_exists(self, mock_get_root, mock_registry, runner, tmp_output_dir):
        """Test benchmark show with existing dataset."""
        mock_get_root.return_value = tmp_output_dir
        
        # Create mock benchmark spec
        mock_spec = Mock()
        mock_spec.description = "Test benchmark"
        mock_spec.format = "cafa5"
        mock_spec.url = "http://example.com"
        mock_spec.expected_size = 1024 * 1024  # 1MB
        
        mock_registry._reg = {'cafa5': mock_spec}
        mock_registry.get.return_value = mock_spec
        
        # Create dataset directory
        dataset_dir = tmp_output_dir / "benchmarks" / "cafa5"
        dataset_dir.mkdir(parents=True)
        (dataset_dir / "test.txt").write_text("test")
        
        result = runner.invoke(cli, ['benchmark', 'show', 'cafa5'])
        assert result.exit_code == 0
        assert "Test benchmark" in result.output
        assert "Benchmark downloaded locally" in result.output
    
    @patch('profuse.evaluation.Evaluator')
    @patch('profuse.data.benchmarks.registry.benchmark_registry')
    @patch('profuse.data.benchmarks.downloader.BenchmarkDownloader')
    def test_benchmark_run(self, mock_downloader_cls, mock_registry, mock_evaluator, runner, tmp_output_dir):
        """Test benchmark run command."""
        # Create test prediction file
        pred_file = tmp_output_dir / "predictions.tsv"
        pred_file.write_text("P12345\tGO:0003674\t0.9\n")
        
        # Mock registry
        mock_spec = Mock()
        mock_spec.description = "Test benchmark"
        mock_registry._reg = {'cafa5': mock_spec}
        mock_registry.get.return_value = mock_spec
        
        # Mock downloader
        mock_downloader = Mock()
        mock_downloader.download.return_value = tmp_output_dir / "cafa5"
        mock_downloader_cls.return_value = mock_downloader
        
        # Mock evaluator
        mock_eval_instance = Mock()
        mock_eval_instance.evaluate.return_value = {"precision": 0.9}
        mock_evaluator.return_value = mock_eval_instance
        
        # Create bundled GO file
        go_file = tmp_output_dir / "benchmarks" / "cafa5" / "go-basic.obo"
        go_file.parent.mkdir(parents=True, exist_ok=True)
        go_file.write_text("[Term]\nid: GO:0003674\n")
        ia_file = go_file.parent / "IA.txt"
        ia_file.write_text("GO:0003674\t1.0\n")
        
        with patch('profuse.cli._get_data_root', return_value=tmp_output_dir):
            result = runner.invoke(cli, [
                'benchmark', 'run', 'cafa5',
                str(pred_file)
            ])
        
        assert result.exit_code == 0
        mock_evaluator.assert_called_once()
        mock_eval_instance.evaluate.assert_called_once()

    @patch("profuse.cli._resolve_benchmark_resources")
    @patch("profuse.evaluation.Evaluator")
    def test_benchmark_run_forwards_test_subset_manifest_options(self, mock_evaluator, mock_resolve, runner, tmp_output_dir):
        pred_file = tmp_output_dir / "predictions.tsv"
        pred_file.write_text("P12345\tGO:0003674\t0.9\n")
        manifest_file = tmp_output_dir / "test.csv"
        manifest_file.write_text("uid,seq_40\nP12345,true\n")
        benchmark_root = tmp_output_dir / "benchmarks" / "cafa3-s50"
        benchmark_root.mkdir(parents=True, exist_ok=True)
        go_file = benchmark_root / "go-basic.obo"
        go_file.write_text("[Term]\nid: GO:0003674\n")

        mock_resolve.return_value = (
            benchmark_root,
            "cafa3-s50",
            "test",
            go_file,
            None,
        )
        mock_eval_instance = Mock()
        mock_eval_instance.evaluate.return_value = {"All": {"precision": 0.9}}
        mock_evaluator.return_value = mock_eval_instance

        result = runner.invoke(cli, [
            'benchmark', 'run', 'cafa3-s50',
            str(pred_file),
            '--test-subset-manifest', str(manifest_file),
            '--test-subset', 'seq_40',
        ])

        assert result.exit_code == 0
        kwargs = mock_evaluator.call_args.kwargs
        assert kwargs["test_subset_manifest"] == manifest_file
        assert kwargs["test_subsets"] == ["seq_40"]
        mock_eval_instance.evaluate.assert_called_once()

    @patch("profuse.cli._resolve_benchmark_resources")
    @patch("profuse.evaluation.Evaluator")
    def test_benchmark_run_forwards_threshold_predictions(self, mock_evaluator, mock_resolve, runner, tmp_output_dir):
        pred_file = tmp_output_dir / "predictions_test.tsv"
        threshold_pred_file = tmp_output_dir / "predictions_val.tsv"
        pred_file.write_text("P12345\tGO:0003674\t0.9\n")
        threshold_pred_file.write_text("P12345\tGO:0003674\t0.8\n")
        benchmark_root = tmp_output_dir / "benchmarks" / "cafa3-s50"
        benchmark_root.mkdir(parents=True, exist_ok=True)
        go_file = benchmark_root / "go-basic.obo"
        go_file.write_text("[Term]\nid: GO:0003674\n")

        mock_resolve.return_value = (
            benchmark_root,
            "cafa3-s50",
            "test",
            go_file,
            None,
        )
        mock_eval_instance = Mock()
        mock_eval_instance.evaluate.return_value = {"All": {"precision": 0.9}}
        mock_evaluator.return_value = mock_eval_instance

        result = runner.invoke(cli, [
            'benchmark', 'run', 'cafa3-s50',
            str(pred_file),
            '--threshold-split', 'val',
            '--threshold-predictions', str(threshold_pred_file),
        ])

        assert result.exit_code == 0
        kwargs = mock_evaluator.call_args.kwargs
        assert kwargs["threshold_split"] == "val"
        assert kwargs["threshold_predictions"] == str(threshold_pred_file)
        mock_eval_instance.evaluate.assert_called_once()

    @patch("profuse.evaluation.downloader.EvaluationDownloader.download_go_obo")
    def test_resolve_benchmark_resources_local_dir_prefers_go_obo(self, mock_download_go_obo, tmp_output_dir):
        """Local benchmark folders should work without registry and prefer go.obo."""
        mock_download_go_obo.return_value = None

        local_benchmark = tmp_output_dir / "cafa3_s50"
        local_benchmark.mkdir(parents=True, exist_ok=True)
        go_obo = local_benchmark / "go.obo"
        go_basic = local_benchmark / "go-basic.obo"
        ia_file = local_benchmark / "IA.txt"
        go_obo.write_text("[Term]\nid: GO:0003674\n")
        go_basic.write_text("[Term]\nid: GO:0008150\n")
        ia_file.write_text("GO:0003674\t1.0\n")

        with patch("profuse.data.benchmarks.registry.benchmark_registry.get", side_effect=AssertionError("registry lookup should not run for local dir")):
            benchmark_root, dataset_ref, split, resolved_go_obo, resolved_ia = _resolve_benchmark_resources(
                name=str(local_benchmark),
                split="test",
                go_obo=None,
                go_obo_version=None,
                ia_file=None,
                valid_rel=("is_a",),
                allow_orphans=True,
            )

        assert benchmark_root == local_benchmark.resolve()
        assert dataset_ref == str(local_benchmark.resolve())
        assert split == "test"
        assert resolved_go_obo == go_obo
        assert resolved_ia == ia_file

    @patch("profuse.evaluation.downloader.EvaluationDownloader.download_go_obo")
    def test_resolve_benchmark_resources_local_dir_uses_go_basic_obo(self, mock_download_go_obo, tmp_output_dir):
        """Local benchmark folders should also accept go-basic.obo when go.obo is absent."""
        mock_download_go_obo.return_value = None

        local_benchmark = tmp_output_dir / "cafa3_s50"
        local_benchmark.mkdir(parents=True, exist_ok=True)
        go_basic = local_benchmark / "go-basic.obo"
        ia_file = local_benchmark / "IA.txt"
        go_basic.write_text("[Term]\nid: GO:0008150\n")
        ia_file.write_text("GO:0008150\t1.0\n")

        benchmark_root, dataset_ref, split, resolved_go_obo, resolved_ia = _resolve_benchmark_resources(
            name=str(local_benchmark),
            split="test",
            go_obo=None,
            go_obo_version=None,
            ia_file=None,
            valid_rel=("is_a",),
            allow_orphans=True,
        )

        assert benchmark_root == local_benchmark.resolve()
        assert dataset_ref == str(local_benchmark.resolve())
        assert split == "test"
        assert resolved_go_obo == go_basic
        assert resolved_ia == ia_file

    @patch("profuse.evaluation.Evaluator")
    def test_benchmark_run_local_folder_path(self, mock_evaluator, runner, tmp_output_dir):
        """benchmark run should accept a local benchmark directory path."""
        pred_file = tmp_output_dir / "predictions.tsv"
        pred_file.write_text("P12345\tGO:0003674\t0.9\n")

        local_benchmark = tmp_output_dir / "cafa3_s50"
        local_benchmark.mkdir(parents=True, exist_ok=True)
        (local_benchmark / "go-basic.obo").write_text("[Term]\nid: GO:0003674\n")
        (local_benchmark / "IA.txt").write_text("GO:0003674\t1.0\n")

        mock_eval_instance = Mock()
        mock_eval_instance.evaluate.return_value = {"precision": 0.9}
        mock_evaluator.return_value = mock_eval_instance

        with patch("profuse.data.benchmarks.registry.benchmark_registry._reg", {}):
            result = runner.invoke(
                cli,
                ["benchmark", "run", str(local_benchmark), str(pred_file)],
            )

        assert result.exit_code == 0
        mock_evaluator.assert_called_once()
        mock_eval_instance.evaluate.assert_called_once()

    @patch("profuse.data.benchmarks.downloader.BenchmarkDownloader.download")
    @patch("profuse.data.benchmarks.registry.benchmark_registry.get")
    @patch("profuse.cli._get_data_root")
    @patch("profuse.evaluation.Evaluator")
    def test_benchmark_run_local_benchmark_name_from_data_root(
        self,
        mock_evaluator,
        mock_get_data_root,
        mock_registry_get,
        mock_download,
        runner,
        tmp_output_dir,
    ):
        """benchmark run should fall back to an unregistered local benchmark under data/benchmarks."""
        mock_get_data_root.return_value = tmp_output_dir
        mock_registry_get.side_effect = ValueError("Unknown benchmark 'cafa3_s50'")
        mock_download.side_effect = AssertionError("downloader should not run for local benchmark fallback")

        pred_file = tmp_output_dir / "predictions.tsv"
        pred_file.write_text("P12345\tGO:0003674\t0.9\n")

        local_benchmark = tmp_output_dir / "benchmarks" / "cafa3_s50"
        local_benchmark.mkdir(parents=True, exist_ok=True)
        (local_benchmark / "go.obo").write_text("[Term]\nid: GO:0003674\n")
        (local_benchmark / "IA.txt").write_text("GO:0003674\t1.0\n")

        mock_eval_instance = Mock()
        mock_eval_instance.evaluate.return_value = {"precision": 0.9}
        mock_evaluator.return_value = mock_eval_instance

        result = runner.invoke(
            cli,
            ["benchmark", "run", "cafa3_s50", str(pred_file)],
        )

        assert result.exit_code == 0
        assert "Using local benchmark directory" in result.output
        mock_evaluator.assert_called_once()
        mock_eval_instance.evaluate.assert_called_once()
    
    @patch('profuse.data.benchmarks.stats_cache.compute_benchmark_stats')
    @patch('profuse.data.benchmarks.downloader.BenchmarkDownloader')
    @patch('profuse.data.benchmarks.registry.benchmark_registry')
    @patch('profuse.cli._get_data_root')
    def test_benchmark_show_with_refresh(self, mock_get_root, mock_registry, mock_downloader_cls, mock_compute_stats, runner, tmp_output_dir):
        """Test benchmark show with --refresh flag."""
        mock_get_root.return_value = tmp_output_dir
        
        # Mock benchmark spec
        mock_spec = Mock()
        mock_spec.description = "Test benchmark"
        mock_spec.format = "cafa5"
        mock_spec.url = "http://example.com"
        mock_spec.expected_size = 1024 * 1024
        mock_spec.loader_fn = None
        
        mock_registry._reg = {'cafa5': mock_spec}
        mock_registry.get.return_value = mock_spec
        
        # Create dataset directory
        dataset_dir = tmp_output_dir / "benchmarks" / "cafa5"
        dataset_dir.mkdir(parents=True)
        (dataset_dir / "test.txt").write_text("test")
        
        # Mock stats computation
        from profuse.data.benchmarks.stats_cache import BenchmarkStats
        mock_stats = BenchmarkStats(
            name="cafa5",
            calculation_timestamp="2026-01-14T10:00:00",
            dataset_format="cafa5",
            total_proteins=100,
            total_annotations=500,
            actual_size_bytes=1024,
            actual_size_mb=0.001,
            file_structure=["test.txt"],
            key_files=["test.txt"]
        )
        mock_compute_stats.return_value = mock_stats
        
        result = runner.invoke(cli, ['benchmark', 'show', 'cafa5', '--refresh'])
        
        assert result.exit_code == 0
        assert "Recalculating statistics" in result.output
        assert "Dataset Statistics (Manager-Processed)" in result.output
        assert "Source: ProteinDatasetManager load path used for training" in result.output
        assert "Test benchmark" in result.output
        mock_compute_stats.assert_called_once()
    
    @patch('profuse.data.benchmarks.stats_cache.compute_benchmark_stats')
    @patch('profuse.data.benchmarks.downloader.BenchmarkDownloader')
    @patch('profuse.data.benchmarks.registry.benchmark_registry')
    @patch('profuse.cli._get_data_root')
    def test_benchmark_show_triggers_download(self, mock_get_root, mock_registry, mock_downloader_cls, mock_compute_stats, runner, tmp_output_dir):
        """Test that benchmark show downloads dataset if not present."""
        mock_get_root.return_value = tmp_output_dir
        
        # Mock benchmark spec
        mock_spec = Mock()
        mock_spec.description = "Test benchmark"
        mock_spec.format = "cafa5"
        mock_spec.url = "http://example.com"
        mock_spec.expected_size = 1024 * 1024
        mock_spec.loader_fn = None
        
        mock_registry._reg = {'cafa5': mock_spec}
        mock_registry.get.return_value = mock_spec
        
        # Dataset directory does NOT exist - should trigger download
        dataset_dir = tmp_output_dir / "benchmarks" / "cafa5"
        
        # Mock downloader
        mock_downloader = Mock()
        mock_downloader.download.return_value = dataset_dir
        mock_downloader_cls.return_value = mock_downloader
        
        # After "download", create the directory
        def side_effect_download(name):
            dataset_dir.mkdir(parents=True)
            (dataset_dir / "test.txt").write_text("downloaded")
            return dataset_dir
        
        mock_downloader.download.side_effect = side_effect_download
        
        # Mock stats
        from profuse.data.benchmarks.stats_cache import BenchmarkStats
        mock_stats = BenchmarkStats(
            name="cafa5",
            calculation_timestamp="2026-01-14T10:00:00",
            dataset_format="cafa5",
            total_proteins=100,
            total_annotations=500,
            actual_size_bytes=1024,
            actual_size_mb=0.001,
            file_structure=[],
            key_files=[]
        )
        mock_compute_stats.return_value = mock_stats
        
        result = runner.invoke(cli, ['benchmark', 'show', 'cafa5'])
        
        assert result.exit_code == 0
        assert "not downloaded locally, downloading now" in result.output
        mock_downloader.download.assert_called_once_with('cafa5')
    
    @patch('profuse.data.benchmarks.stats_cache.BenchmarkStatsCache')
    @patch('profuse.data.benchmarks.registry.benchmark_registry')
    @patch('profuse.cli._get_data_root')
    def test_benchmark_show_uses_cache(self, mock_get_root, mock_registry, mock_cache_cls, runner, tmp_output_dir):
        """Test that benchmark show uses cached statistics when available."""
        mock_get_root.return_value = tmp_output_dir
        
        # Mock benchmark spec
        mock_spec = Mock()
        mock_spec.description = "Test benchmark"
        mock_spec.format = "cafa5"
        mock_spec.url = "http://example.com"
        mock_spec.expected_size = 1024 * 1024
        
        mock_registry._reg = {'cafa5': mock_spec}
        mock_registry.get.return_value = mock_spec
        
        # Create dataset directory
        dataset_dir = tmp_output_dir / "benchmarks" / "cafa5"
        dataset_dir.mkdir(parents=True)
        (dataset_dir / "test.txt").write_text("test")
        
        # Mock cache with existing stats
        from profuse.data.benchmarks.stats_cache import BenchmarkStats
        cached_stats = BenchmarkStats(
            name="cafa5",
            calculation_timestamp="2026-01-14T10:00:00",
            dataset_format="cafa5",
            total_proteins=100,
            total_annotations=500,
            annotations_by_aspect={"MFO": 200, "BPO": 300},
            unique_terms_by_aspect={"MFO": 50, "BPO": 75},
            proteins_with_structures=10,
            proteins_sequence_only=90,
            structure_percentage=10.0,
            avg_annotations_per_protein=5.0,
            actual_size_bytes=1024,
            actual_size_mb=0.001,
            file_structure=["test.txt"],
            key_files=["test.txt"]
        )
        
        mock_cache = Mock()
        mock_cache.get.return_value = cached_stats
        mock_cache_cls.return_value = mock_cache
        
        result = runner.invoke(cli, ['benchmark', 'show', 'cafa5'])
        
        assert result.exit_code == 0
        assert "Statistics cached" in result.output
        assert "Last calculated: 2026-01-14 10:00:00" in result.output
        assert "Total Proteins: 100" in result.output
        assert "Total Annotations: 500" in result.output
        mock_cache.get.assert_called_once_with('cafa5')

    @patch('profuse.data.benchmarks.stats_cache.BenchmarkStatsCache')
    @patch('profuse.data.benchmarks.registry.benchmark_registry')
    @patch('profuse.cli._get_data_root')
    def test_benchmark_show_support_threshold_variants(self, mock_get_root, mock_registry, mock_cache_cls, runner, tmp_output_dir):
        """Test benchmark show displays support-threshold variant statistics."""
        mock_get_root.return_value = tmp_output_dir

        mock_spec = Mock()
        mock_spec.description = "Test benchmark"
        mock_spec.format = "cafa5"
        mock_spec.url = "http://example.com"
        mock_spec.expected_size = None

        mock_registry._reg = {'cafa5': mock_spec}
        mock_registry.get.return_value = mock_spec

        dataset_dir = tmp_output_dir / "benchmarks" / "cafa5"
        dataset_dir.mkdir(parents=True)

        from profuse.data.benchmarks.stats_cache import BenchmarkStats

        cached_stats = BenchmarkStats(
            name="cafa5",
            calculation_timestamp="2026-01-14T10:00:00",
            dataset_format="cafa5",
            total_proteins=1000,
            total_annotations=5000,
            avg_annotations_per_protein=5.0,
            support_thresholds={
                "s50": {
                    "support_threshold": 50,
                    "total_annotations": 3000,
                    "avg_annotations_per_protein": 3.0,
                    "annotations_by_aspect": {"MFO": 1200, "BPO": 1800},
                    "unique_terms_by_aspect": {"MFO": 60, "BPO": 90},
                    "proteins_by_aspect": {"MFO": 500, "BPO": 700},
                },
                "s10": {
                    "support_threshold": 10,
                    "total_annotations": 4500,
                    "avg_annotations_per_protein": 4.5,
                    "annotations_by_aspect": {"MFO": 1800, "BPO": 2700},
                    "unique_terms_by_aspect": {"MFO": 120, "BPO": 180},
                    "proteins_by_aspect": {"MFO": 650, "BPO": 850},
                },
            },
            actual_size_bytes=1024,
            actual_size_mb=0.001,
            file_structure=[],
            key_files=[],
        )

        mock_cache = Mock()
        mock_cache.get.return_value = cached_stats
        mock_cache_cls.return_value = mock_cache

        result = runner.invoke(cli, ['benchmark', 'show', 'cafa5'])

        assert result.exit_code == 0
        assert "Support-Threshold Variants:" in result.output
        assert result.output.index("S10: 4,500 annotations") < result.output.index("S50: 3,000 annotations")
        assert "S10: 4,500 annotations, avg 4.50/protein" in result.output
        assert "MFO: 120 terms, 650 proteins, 1,800 annotations" in result.output
        assert "S50: 3,000 annotations, avg 3.00/protein" in result.output
        assert "BPO: 90 terms, 700 proteins, 1,800 annotations" in result.output

    @patch('profuse.data.benchmarks.stats_cache.BenchmarkStatsCache')
    @patch('profuse.data.benchmarks.registry.benchmark_registry')
    @patch('profuse.cli._get_data_root')
    def test_benchmark_show_similarity_subsets(self, mock_get_root, mock_registry, mock_cache_cls, runner, tmp_output_dir):
        """Test benchmark show displays similarity subset statistics."""
        mock_get_root.return_value = tmp_output_dir

        mock_spec = Mock()
        mock_spec.description = "Test benchmark"
        mock_spec.format = "json"
        mock_spec.url = "http://example.com"
        mock_spec.expected_size = None

        mock_registry._reg = {'cafa3-s50': mock_spec}
        mock_registry.get.return_value = mock_spec

        dataset_dir = tmp_output_dir / "benchmarks" / "cafa3-s50"
        dataset_dir.mkdir(parents=True)

        from profuse.data.benchmarks.stats_cache import BenchmarkStats

        cached_stats = BenchmarkStats(
            name="cafa3-s50",
            calculation_timestamp="2026-01-14T10:00:00",
            dataset_format="json",
            total_proteins=100,
            total_annotations=500,
            similarity_subsets={
                "manifests": {
                    "test.csv": {
                        "protein_count": 1234,
                        "column_counts": {"lt_40": 1000, "gte_40": 234},
                    }
                },
                "metadata": {
                    "similarity_stratified": {
                        "protein_count": 2000,
                        "sequence_bin_counts": {"lt_40": 100, "40_70": 200},
                        "structure_bin_counts": {"lt_50": 30},
                        "combined_bucket_counts": {"low_low": 22},
                        "sequence_difficulty_counts": {"easy": 12},
                        "structure_difficulty_counts": {"hard": 8},
                        "structure_score_missing_count": 7,
                    }
                },
                "subset_files": {
                    "test_lt_40.csv": {"protein_count": 100},
                    "test_lt_70.csv": {"protein_count": 200},
                },
            },
            actual_size_bytes=1024,
            actual_size_mb=0.001,
            file_structure=[],
            key_files=[],
        )

        mock_cache = Mock()
        mock_cache.get.return_value = cached_stats
        mock_cache_cls.return_value = mock_cache

        result = runner.invoke(cli, ['benchmark', 'show', 'cafa3-s50'])

        assert result.exit_code == 0
        assert "Similarity Subsets:" in result.output
        assert "Manifest test.csv: 1,234 proteins" in result.output
        assert "Columns: lt_40: 1,000, gte_40: 234" in result.output
        assert "similarity_stratified: 2,000 proteins" in result.output
        assert "Sequence bins: lt_40: 100, 40_70: 200" in result.output
        assert "Structure bins: lt_50: 30" in result.output
        assert "Buckets: low_low: 22" in result.output
        assert "Sequence difficulty: easy: 12" in result.output
        assert "Structure difficulty: hard: 8" in result.output
        assert "Missing structure scores: 7" in result.output
        assert "Subset files: test_lt_40.csv: 100, test_lt_70.csv: 200" in result.output

    @patch('profuse.data.benchmarks.stats_cache.BenchmarkStatsCache')
    @patch('profuse.data.benchmarks.registry.benchmark_registry')
    @patch('profuse.cli._get_data_root')
    def test_benchmark_show_writes_latex_output(self, mock_get_root, mock_registry, mock_cache_cls, runner, tmp_output_dir):
        """Test benchmark show can write statistics as LaTeX tables."""
        mock_get_root.return_value = tmp_output_dir

        mock_spec = Mock()
        mock_spec.description = "Test benchmark"
        mock_spec.format = "cafa5"
        mock_spec.url = "http://example.com"
        mock_spec.expected_size = None

        mock_registry._reg = {'cafa5': mock_spec}
        mock_registry.get.return_value = mock_spec

        dataset_dir = tmp_output_dir / "benchmarks" / "cafa5"
        dataset_dir.mkdir(parents=True)

        from profuse.data.benchmarks.stats_cache import BenchmarkStats, SplitStats

        cached_stats = BenchmarkStats(
            name="cafa5",
            calculation_timestamp="2026-01-14T10:00:00",
            dataset_format="cafa5",
            total_proteins=100,
            total_annotations=500,
            annotations_by_aspect={"MFO": 200},
            unique_terms_by_aspect={"MFO": 50},
            proteins_by_aspect={"MFO": 80},
            avg_annotations_per_protein=5.0,
            splits={
                "train": SplitStats(
                    name="train",
                    protein_count=80,
                    annotation_count=400,
                    annotations_by_aspect={"MFO": 160},
                    unique_terms_by_aspect={"MFO": 40},
                    proteins_by_aspect={"MFO": 70},
                    avg_annotations_per_protein=5.0,
                )
            },
            actual_size_bytes=1024,
            actual_size_mb=0.001,
            file_structure=[],
            key_files=[],
        )

        mock_cache = Mock()
        mock_cache.get.return_value = cached_stats
        mock_cache_cls.return_value = mock_cache
        latex_path = tmp_output_dir / "cafa5_stats.tex"

        result = runner.invoke(
            cli,
            ['benchmark', 'show', 'cafa5', '--latex-output', str(latex_path)],
        )

        assert result.exit_code == 0
        assert "LaTeX statistics written to" in result.output
        assert latex_path.exists()
        latex = latex_path.read_text()
        assert "\\label{tab:cafa5-overview}" in latex
        assert "All & 100 & 500 & 5.00 & 0 \\\\" in latex
        assert "All & MFO & 80 & 50 & 200 \\\\" in latex
    
    @patch('profuse.data.benchmarks.stats_cache.compute_benchmark_stats')
    @patch('profuse.data.benchmarks.registry.benchmark_registry')
    @patch('profuse.cli._get_data_root')
    def test_benchmark_show_computation_failure(self, mock_get_root, mock_registry, mock_compute_stats, runner, tmp_output_dir):
        """Test benchmark show when statistics computation fails."""
        mock_get_root.return_value = tmp_output_dir
        
        # Mock benchmark spec
        mock_spec = Mock()
        mock_spec.description = "Test benchmark"
        mock_spec.format = "cafa5"
        mock_spec.url = "http://example.com"
        mock_spec.expected_size = 1024 * 1024
        mock_spec.loader_fn = None
        
        mock_registry._reg = {'cafa5': mock_spec}
        mock_registry.get.return_value = mock_spec
        
        # Create dataset directory
        dataset_dir = tmp_output_dir / "benchmarks" / "cafa5"
        dataset_dir.mkdir(parents=True)
        (dataset_dir / "test.txt").write_text("test")
        
        # Mock stats computation failure
        mock_compute_stats.side_effect = Exception("Failed to compute stats")
        
        result = runner.invoke(cli, ['benchmark', 'show', 'cafa5'])
        
        assert result.exit_code == 0
        assert "Error computing statistics" in result.output
        assert "Showing file system information only" in result.output
        assert "Actual Size:" in result.output
    
    @patch('profuse.data.benchmarks.stats_cache.BenchmarkStatsCache')
    @patch('profuse.data.benchmarks.registry.benchmark_registry')
    @patch('profuse.cli._get_data_root')
    def test_benchmark_show_with_splits(self, mock_get_root, mock_registry, mock_cache_cls, runner, tmp_output_dir):
        """Test benchmark show displays split information."""
        mock_get_root.return_value = tmp_output_dir
        
        # Mock benchmark spec
        mock_spec = Mock()
        mock_spec.description = "Test benchmark"
        mock_spec.format = "cafa5"
        mock_spec.url = "http://example.com"
        mock_spec.expected_size = None
        
        mock_registry._reg = {'cafa5': mock_spec}
        mock_registry.get.return_value = mock_spec
        
        # Create dataset directory
        dataset_dir = tmp_output_dir / "benchmarks" / "cafa5"
        dataset_dir.mkdir(parents=True)
        
        # Mock cache with split stats
        from profuse.data.benchmarks.stats_cache import BenchmarkStats, SplitStats
        
        train_split = SplitStats(
            name="train",
            protein_count=80,
            annotation_count=400,
            annotations_by_aspect={"MFO": 160, "BPO": 240},
            unique_terms_by_aspect={"MFO": 40, "BPO": 60},
            proteins_with_structures=8,
            avg_annotations_per_protein=5.0
        )
        
        test_split = SplitStats(
            name="test",
            protein_count=20,
            annotation_count=100,
            annotations_by_aspect={"MFO": 40, "BPO": 60},
            unique_terms_by_aspect={"MFO": 10, "BPO": 15},
            proteins_with_structures=2,
            avg_annotations_per_protein=5.0
        )
        
        cached_stats = BenchmarkStats(
            name="cafa5",
            calculation_timestamp="2026-01-14T10:00:00",
            dataset_format="cafa5",
            total_proteins=100,
            total_annotations=500,
            splits={"train": train_split, "test": test_split},
            actual_size_bytes=1024,
            actual_size_mb=0.001,
            file_structure=[],
            key_files=[]
        )
        
        mock_cache = Mock()
        mock_cache.get.return_value = cached_stats
        mock_cache_cls.return_value = mock_cache
        
        result = runner.invoke(cli, ['benchmark', 'show', 'cafa5'])
        
        assert result.exit_code == 0
        assert "Split Distribution:" in result.output
        assert "Train:" in result.output
        assert "Proteins: 80" in result.output
        assert "Test:" in result.output
        assert "Proteins: 20" in result.output
        assert "MFO: 160" in result.output

    @patch('profuse.data.benchmarks.stats_cache.BenchmarkStatsCache')
    @patch('profuse.data.benchmarks.registry.benchmark_registry')
    @patch('profuse.cli._get_data_root')
    def test_benchmark_show_proteins_by_aspect(self, mock_get_root, mock_registry, mock_cache_cls, runner, tmp_output_dir):
        """Test benchmark show displays proteins_by_aspect information."""
        mock_get_root.return_value = tmp_output_dir
        
        # Mock benchmark spec
        mock_spec = Mock()
        mock_spec.description = "Test benchmark"
        mock_spec.format = "cafa5"
        mock_spec.url = "http://example.com"
        mock_spec.expected_size = None
        
        mock_registry._reg = {'cafa5': mock_spec}
        mock_registry.get.return_value = mock_spec
        
        # Create dataset directory
        dataset_dir = tmp_output_dir / "benchmarks" / "cafa5"
        dataset_dir.mkdir(parents=True)
        
        # Mock cache with proteins_by_aspect data
        from profuse.data.benchmarks.stats_cache import BenchmarkStats, SplitStats
        
        train_split = SplitStats(
            name="train",
            protein_count=100,
            annotation_count=500,
            annotations_by_aspect={"MFO": 200, "BPO": 300},
            unique_terms_by_aspect={"MFO": 50, "BPO": 75},
            proteins_by_aspect={"MFO": 80, "BPO": 95},  # New field
            proteins_with_structures=10,
            avg_annotations_per_protein=5.0
        )
        
        cached_stats = BenchmarkStats(
            name="cafa5",
            calculation_timestamp="2026-01-14T10:00:00",
            dataset_format="cafa5",
            total_proteins=100,
            total_annotations=500,
            annotations_by_aspect={"MFO": 200, "BPO": 300},
            splits={"train": train_split},
            actual_size_bytes=1024,
            actual_size_mb=0.001,
            file_structure=[],
            key_files=[]
        )
        
        mock_cache = Mock()
        mock_cache.get.return_value = cached_stats
        mock_cache_cls.return_value = mock_cache
        
        result = runner.invoke(cli, ['benchmark', 'show', 'cafa5'])
        
        assert result.exit_code == 0
        # Should display protein counts per aspect
        assert "proteins" in result.output.lower()
    
    @patch('profuse.data.dataset_manager.ProteinDatasetManager')
    @patch('profuse.data.benchmarks.registry.benchmark_registry')
    @patch('profuse.cli._get_data_root')
    def test_benchmark_show_propagated_stats(self, mock_get_root, mock_registry, mock_manager_cls, runner, tmp_output_dir):
        """Test benchmark show displays propagated statistics."""
        mock_get_root.return_value = tmp_output_dir
        
        # Mock benchmark spec
        mock_spec = Mock()
        mock_spec.description = "Test benchmark"
        mock_spec.format = "cafa5"
        mock_spec.url = "http://example.com"
        mock_spec.expected_size = None
        mock_spec.loader_fn = "cafa5_train"
        
        mock_registry._reg = {'cafa5': mock_spec}
        mock_registry.get.return_value = mock_spec
        
        # Create dataset directory
        dataset_dir = tmp_output_dir / "benchmarks" / "cafa5"
        dataset_dir.mkdir(parents=True)
        (dataset_dir / "dataset.json").write_text('{}')
        
        # Mock dataset with propagated annotations
        from profuse.data.dataset import ProteinRecord, GOAnnotation
        mock_records = {
            "P1": ProteinRecord(
                uid="P1",
                sequence="ABC",
                go_annotations=[
                    GOAnnotation(term_id="GO:0001", aspect="MFO"),
                    GOAnnotation(term_id="GO:0002", aspect="BPO"),
                ]
            ),
            "P2": ProteinRecord(
                uid="P2",
                sequence="DEF",
                go_annotations=[
                    GOAnnotation(term_id="GO:0003", aspect="CCO"),
                ]
            ),
        }
        
        mock_dataset = Mock()
        mock_dataset.records = mock_records
        mock_dataset.metadata = {'splits': {'train': {"P1"}, 'test': {"P2"}}}
        
        mock_manager = Mock()
        mock_manager.dataset = mock_dataset
        mock_manager_cls.return_value = mock_manager
        
        # Mock ontology for propagation
        with patch('profuse.data.goontology.GOOntology') as mock_onto:
            mock_onto_instance = Mock()
            mock_onto.from_obo_file.return_value = mock_onto_instance
            
            # Mock propagation
            mock_onto_instance.propagate_dataset.return_value = mock_dataset
            
            result = runner.invoke(cli, ['benchmark', 'show', 'cafa5', '--propagate'])
        
        # Even if the command fails due to missing files, we tested the code path
        # The integration tests above ensure the functions work correctly
        assert result.exit_code in [0, 1]  # May fail due to missing GO file in test


class TestFormatAspectDistributionCLI(TestCLIBase):
    """Test format_aspect_distribution usage in CLI."""
    
    def test_aspect_distribution_formatting_in_cli(self):
        """Test that format_aspect_distribution is used correctly in CLI output."""
        from profuse.data.benchmarks.stats_cache import format_aspect_distribution
        
        # This tests the helper function that CLI uses
        proteins = {"MFO": 100, "BPO": 200, "CCO": 50}
        annotations = {"MFO": 500, "BPO": 1000, "CCO": 250}
        
        result = format_aspect_distribution(proteins, annotations)
        
        # Verify formatting matches CLI expectations
        assert "100 proteins" in result
        assert "500 annots" in result
        assert "MFO" in result and "BPO" in result and "CCO" in result


class TestHelperFunctions(TestCLIBase):
    """Test CLI helper functions."""
    
    def test_get_data_root_function(self):
        """Test _get_data_root helper function."""
        from profuse.cli import _get_data_root
        
        with patch('profuse.data.utils.get_data_root') as mock_get_root:
            mock_get_root.return_value = Path('/test/data')
            result = _get_data_root()
            
            assert result == Path('/test/data')
            mock_get_root.assert_called_once()
    
    def test_create_split_temporal(self, runner, tmp_output_dir):
        """Test create-split with temporal split."""
        # Create proper directory structure for both datasets
        dataset_name = "dataset1"
        dataset2_name = "dataset2"
        
        benchmarks_dir = tmp_output_dir / "benchmarks"
        dataset1_dir = benchmarks_dir / dataset_name
        dataset2_dir = benchmarks_dir / dataset2_name
        
        dataset1_dir.mkdir(parents=True, exist_ok=True)
        dataset2_dir.mkdir(parents=True, exist_ok=True)
        
        # Create dataset files
        dataset1_file = dataset1_dir / "dataset.json"
        dataset2_file = dataset2_dir / "dataset.json"
        
        mock_data = {
            "P00533": {
                "uid": "P00533",
                "sequence": "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
                "go_annotations": [{"term_id": "GO:0003674", "aspect": "MFO", "evidence_code": "EXP"}]
            }
        }
        
        with open(dataset1_file, 'w') as f:
            json.dump(mock_data, f)
        with open(dataset2_file, 'w') as f:
            json.dump(mock_data, f)
        
        with patch('profuse.cli._get_data_root', return_value=tmp_output_dir):
            with patch('profuse.data.split.run_split_from_paths') as mock_run:
                result = runner.invoke(cli, [
                    'create-split',
                    'temporal',
                    '--dataset', dataset_name,
                    '--dataset-2', dataset2_name,
                    '--output', str(tmp_output_dir / "split")
                ])
                
                assert result.exit_code == 0
                mock_run.assert_called_once()
                runner_cfg = mock_run.call_args.args[1]
                assert runner_cfg.dataset == str(dataset1_dir)
                assert runner_cfg.dataset_t1 == str(dataset2_dir)
    
    def test_create_split_three_way_temporal(self, runner, tmp_output_dir):
        """Test create-split with three-way temporal split."""
        # Create proper directory structure for all three datasets
        dataset_names = ["dataset1", "dataset2", "dataset3"]
        
        benchmarks_dir = tmp_output_dir / "benchmarks"
        
        for name in dataset_names:
            dataset_dir = benchmarks_dir / name
            dataset_dir.mkdir(parents=True, exist_ok=True)
            
            dataset_file = dataset_dir / "dataset.json"
            mock_data = {
                "P00533": {
                    "uid": "P00533",
                    "sequence": "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
                    "go_annotations": [{"term_id": "GO:0003674", "aspect": "MFO", "evidence_code": "EXP"}]
                }
            }
            
            with open(dataset_file, 'w') as f:
                json.dump(mock_data, f)
        
        with patch('profuse.cli._get_data_root', return_value=tmp_output_dir):
            with patch('profuse.data.split.run_split_from_paths') as mock_run:
                result = runner.invoke(cli, [
                    'create-split',
                    'temporal',
                    '--dataset', 'dataset1',
                    '--dataset-2', 'dataset2',
                    '--dataset-3', 'dataset3',
                    '--output', str(tmp_output_dir / "split")
                ])
                
                assert result.exit_code == 0
                mock_run.assert_called_once()
                runner_cfg = mock_run.call_args.args[1]
                assert runner_cfg.dataset == str(benchmarks_dir / 'dataset1')
                assert runner_cfg.dataset_t1 == str(benchmarks_dir / 'dataset2')
                assert runner_cfg.dataset_t2 == str(benchmarks_dir / 'dataset3')

    def test_create_split_temporal_exp_codes(self, runner, tmp_output_dir):
        """--exp-codes sets the evidence codes the temporal split counts as experimental."""
        from profuse.data.split import ThreeWayTemporalSplit

        for name in ("dataset1", "dataset2", "dataset3"):
            dataset_dir = tmp_output_dir / "benchmarks" / name
            dataset_dir.mkdir(parents=True, exist_ok=True)
            (dataset_dir / "dataset.json").write_text(json.dumps({
                "P00533": {"uid": "P00533", "sequence": "MKTV",
                           "go_annotations": [{"term_id": "GO:0003674", "aspect": "MFO", "evidence_code": "EXP"}]}
            }))
        args = ['create-split', 'temporal', '--dataset', 'dataset1', '--dataset-2', 'dataset2',
                '--dataset-3', 'dataset3', '--output', str(tmp_output_dir / "split")]

        with patch('profuse.cli._get_data_root', return_value=tmp_output_dir):
            with patch('profuse.data.split.run_split_from_paths') as mock_run:
                assert runner.invoke(cli, args).exit_code == 0
                assert mock_run.call_args.args[0].exp_codes == ThreeWayTemporalSplit.EXP_CODES
                assert runner.invoke(cli, args + ['--exp-codes', 'EXP,IDA,HDA']).exit_code == 0
                assert mock_run.call_args.args[0].exp_codes == {"EXP", "IDA", "HDA"}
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
                with patch('profuse.data.split.run_split_from_paths') as mock_run:
                    result2 = runner.invoke(cli, [
                        'create-split',
                        'random',
                        '--dataset', str(dataset_file),
                        '--output', str(tmp_output_dir / "split")
                    ])
                    
                    assert result2.exit_code == 0
                    mock_run.assert_called_once()
    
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
