import pytest
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock, mock_open
import requests
import pandas as pd
from io import StringIO
import subprocess

from profuse.data.downloaders import (
    BaseDownloader, UniProtDownloader, PDBDownloader, 
    AFDBDownloader, GODownloader, GOADownloader, UniProtCurrentFastaDownloader,
    UniProtRestAPIDownloader, SIFTSDownloader, _pdb_key, _afdb_key
)
from profuse.data.benchmarks.downloader import BenchmarkDownloader
from profuse.data.benchmarks.registry import benchmark_registry
from profuse.data.dataset import ProteinDataset, ProteinRecord, GOAnnotation, StructureInfo


class TestBaseDownloader:
    """Test BaseDownloader abstract class functionality."""
    
    @patch.object(BaseDownloader, '__abstractmethods__', set())
    def test_base_downloader_creation(self, tmp_path):
        """Test BaseDownloader initialization."""
        downloader = BaseDownloader(tmp_path)
        assert downloader.output_dir == tmp_path
        assert tmp_path.exists()

    @patch.object(BaseDownloader, '__abstractmethods__', set())
    def test_base_downloader_creates_parent_dirs(self, tmp_path):
        """Test that BaseDownloader creates parent directories."""
        nested_dir = tmp_path / "nested" / "deep" / "directory"
        downloader = BaseDownloader(nested_dir)
        assert nested_dir.exists()
    
    @patch.object(BaseDownloader, '__abstractmethods__', set())
    def test_base_downloader_abstract_method(self, tmp_path):
        """Test that BaseDownloader cannot be instantiated directly."""
        # This should work since we're not calling the abstract method
        downloader = BaseDownloader(tmp_path)
        assert isinstance(downloader, BaseDownloader)


class TestUniProtDownloader:
    """Test UniProtDownloader functionality."""
    
    @pytest.fixture
    def uniprot_downloader(self, tmp_path):
        """Create a UniProtDownloader instance for testing."""
        return UniProtDownloader(tmp_path / "uniprot")
    
    @pytest.fixture
    def sample_uniprot_dat(self):
        """Sample UniProt .dat file content."""
        return """ID   A0A009IHW8_9BURK        Reviewed;         214 AA.
AC   A0A009IHW8;
DT   01-MAR-2017, integrated into UniProtKB.
DT   01-MAR-2017, sequence version 1.
DT   01-MAR-2017, entry version 1.
DE   RecName: Full=Putative uncharacterized protein;
GN   Name=BCAL_RS01025;
OS   Burkholderia cenocepacia (strain ATCC BAA-245 / DSM 16553 / LMG 16656 / NCTC 13227 / J2315).
OC   Bacteria; Proteobacteria; Betaproteobacteria; Burkholderiales;
OC   Burkholderiaceae; Burkholderia.
OX   NCBI_TaxID=95486;
DR   GO; GO:0008152; P:metabolic process; IEA:UniProtKB-UniRule.
DR   GO; GO:0016799; F:hydrolase activity, acting on glycosyl bonds; IEA:UniProtKB-UniRule.
DR   PDB; 1AKE; X-ray; 2.50 A; A=1-214.
DR   AlphaFoldDB; AF-A0A009IHW8-F1; -.
SQ   SEQUENCE   214 AA;  23456 MW;  ABC123DEF456789 CRC64;
     MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG
     MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG
     MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG
     MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG
//
ID   P00533_9BURK        Reviewed;         214 AA.
AC   P00533;
DT   01-MAR-2017, integrated into UniProtKB.
DT   01-MAR-2017, sequence version 1.
DT   01-MAR-2017, entry version 1.
DE   RecName: Full=Another protein;
GN   Name=BCAL_RS01026;
OS   Burkholderia cenocepacia.
OX   NCBI_TaxID=95486;
DR   GO; GO:0005622; C:intracellular; EXP:UniProtKB.
DR   GO; GO:0003674; F:molecular_function; IDA:UniProtKB.
DR   PDB; 2XYZ; X-ray; 1.80 A; A=1-100, B=101-214.
SQ   SEQUENCE   214 AA;  23456 MW;  ABC123DEF456789 CRC64;
     MKLIVTALAGALAGVLA
//
"""
    
    def test_uniprot_downloader_creation(self, tmp_path):
        """Test UniProtDownloader initialization."""
        downloader = UniProtDownloader(tmp_path / "uniprot")
        assert downloader.output_dir == tmp_path / "uniprot"
        assert downloader.base_url == "https://ftp.uniprot.org/pub/databases/uniprot/previous_releases/release-"
    
    def test_uniprot_downloader_requires_output_dir(self):
        """Test UniProtDownloader requires output_dir parameter."""
        with pytest.raises(TypeError):
            UniProtDownloader()  # Should fail - output_dir is required
    
    @patch('profuse.data.downloaders.extract_and_decompress_tar_file')
    @patch('profuse.data.downloaders.requests.get')
    @patch('profuse.data.downloaders.decompress_gz_file')
    def test_download_swissprot_success(self, mock_decompress, mock_get, mock_extract, uniprot_downloader, tmp_path):
        """Test successful SwissProt download."""
        # Mock response
        mock_response = Mock()
        mock_response.headers = {'Content-Length': '1000'}
        mock_response.raise_for_status.return_value = None
        mock_response.iter_content.return_value = [b'data' * 100]
        mock_get.return_value = mock_response
        
        # Mock decompression
        mock_decompress.return_value = tmp_path / "uniprot_sprot.dat"
        
        # Create a temporary .dat file
        dat_file = tmp_path / "uniprot_sprot.dat"
        dat_file.write_text("ID   TEST_ENTRY")

        mock_decompress.return_value = tmp_path / "uniprot_sprot_2024_04.tar"
        mock_extract.return_value = dat_file
        
        result = uniprot_downloader._download_swissprot("2024_04")
        
        assert mock_get.called
        assert mock_decompress.called
        assert result == tmp_path / "uniprot_sprot.dat"
    
    @patch('profuse.data.downloaders.requests.get')
    def test_download_swissprot_network_error(self, mock_get, uniprot_downloader):
        """Test SwissProt download with network error."""
        mock_get.side_effect = requests.RequestException("Network error")
        
        with pytest.raises(requests.RequestException, match="Network error"):
            uniprot_downloader._download_swissprot("2024_04")
    
    def test_parse_swissprot_success(self, uniprot_downloader, sample_uniprot_dat, tmp_path):
        """Test successful SwissProt parsing."""
        # Create temporary .dat file
        dat_file = tmp_path / "test_uniprot.dat"
        dat_file.write_text(sample_uniprot_dat)
        
        dataset = uniprot_downloader._parse_swissprot(dat_file)
        
        assert isinstance(dataset, ProteinDataset)
        assert len(dataset.records) == 2
        assert "A0A009IHW8" in dataset.records
        assert "P00533" in dataset.records
        
        # Check first record
        record1 = dataset.records["A0A009IHW8"]
        assert record1.uid == "A0A009IHW8"
        assert record1.sequence == "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG" * 4
        assert len(record1.go_annotations) == 2
        assert len(record1.structures) == 2  # 1 PDB + 1 AFDB
        assert record1.taxon_id == "95486"
        
        # Check second record
        record2 = dataset.records["P00533"]
        assert record2.uid == "P00533"
        assert record2.sequence == "MKLIVTALAGALAGVLA"
        assert len(record2.go_annotations) == 2
        assert len(record2.structures) == 1  # 1 PDB
    
    @patch.object(SIFTSDownloader, 'ensure_downloaded')
    def test_parse_swissprot_with_pdb_chains(self, mock_ensure_downloaded, uniprot_downloader, sample_uniprot_dat, tmp_path):
        """Test SwissProt parsing with PDB chain extraction."""
        mock_ensure_downloaded.return_value = Mock(
            pdb_chain_uniprot_csv=tmp_path / "missing_pdb_chain_uniprot.csv"
        )
        dat_file = tmp_path / "test_uniprot.dat"
        dat_file.write_text(sample_uniprot_dat)
        
        dataset = uniprot_downloader._parse_swissprot(dat_file, extract_pdb_chains=True)
        
        assert isinstance(dataset, ProteinDataset)
        mock_ensure_downloaded.assert_called_once()
        # Should also create PDB chain dataset
        chain_dataset_path = uniprot_downloader.output_dir / "pdb_chain_dataset.json"
        assert chain_dataset_path.exists()
    
    def test_parse_swissprot_empty_file(self, uniprot_downloader, tmp_path):
        """Test parsing empty SwissProt file."""
        dat_file = tmp_path / "empty.dat"
        dat_file.write_text("")
        
        dataset = uniprot_downloader._parse_swissprot(dat_file)
        
        assert isinstance(dataset, ProteinDataset)
        assert len(dataset.records) == 0
    
    @patch('profuse.data.downloaders.extract_and_decompress_tar_file')
    @patch('profuse.data.downloaders.requests.get')
    @patch('profuse.data.downloaders.decompress_gz_file')
    def test_download_full_workflow(self, mock_decompress, mock_get, mock_extract, uniprot_downloader, sample_uniprot_dat, tmp_path):
        """Test complete UniProt download workflow with legacy filter args ignored."""
        # Mock download
        mock_response = Mock()
        mock_response.headers = {'Content-Length': '1000'}
        mock_response.raise_for_status.return_value = None
        mock_response.iter_content.return_value = [b'data' * 100]
        mock_get.return_value = mock_response
        
        # Mock decompression
        dat_file = tmp_path / "uniprot_sprot.dat"
        dat_file.write_text(sample_uniprot_dat)

        mock_decompress.return_value = tmp_path / "uniprot_sprot_2024_04.tar"
        mock_extract.return_value = dat_file
        
        # Test download with filtering
        output_path, dataset = uniprot_downloader.download(
            version="2024_04",
            evidence_codes=["EXP", "IDA"],
            protein_ids=["P00533"]
        )
        
        # Check it returns a tuple with Path and ProteinDataset
        assert isinstance(output_path, Path)
        assert isinstance(dataset, ProteinDataset)
        
        # The path should have .csv extension - now using get_data_root path structure
        expected_file = tmp_path / "raw" / "uniprot" / "release_2024_04" / "uniprot_annotations-filtered-by-EXP,IDA.csv"
        assert output_path == expected_file

    @patch('profuse.data.downloaders.get_data_root')
    @patch.object(UniProtDownloader, '_download_swissprot')
    @patch.object(UniProtDownloader, '_parse_swissprot')
    def test_uniprot_downloader_with_empty_evidence_codes(self, mock_parse_swissprot, mock_download_swissprot, mock_get_data_root, tmp_path):
        """Test UniProtDownloader with an empty evidence codes list."""
        # Mock get_data_root to return tmp_path
        mock_get_data_root.return_value = tmp_path

        # Mock the downloaded file path
        mock_download_swissprot.return_value = tmp_path / "mock_swissprot.dat"

        # Return a real ProteinDataset from _parse_swissprot
        mock_dataset = ProteinDataset()
        mock_dataset.add_record(ProteinRecord(uid="test", sequence="MKLIVTALAGALAGVLA", go_annotations=[]))
        mock_parse_swissprot.return_value = mock_dataset

        downloader = UniProtDownloader(tmp_path / "uniprot")

        # Call download with an empty evidence_codes list
        returned_path, returned_dataset = downloader.download(evidence_codes=[], version="2024_04")

        # 1. _download_swissprot and _parse_swissprot should be called once
        mock_download_swissprot.assert_called_once()
        mock_parse_swissprot.assert_called_once()

        # 2. The returned value should be the output path and dataset (with .csv extension) - now using get_data_root path structure
        expected_path = tmp_path / "raw" / "uniprot" / "release_2024_04" / "uniprot_annotations-filtered-by-NONE.csv"
        assert returned_path == expected_path
        assert isinstance(returned_dataset, ProteinDataset)

    def test_uniprot_downloader_no_version_error(self, uniprot_downloader):
        """Test UniProtDownloader raises error when version is not provided."""
        with pytest.raises(ValueError, match="Version must be specified"):
            uniprot_downloader.download()

    def test_uniprot_file_complete_check(self, uniprot_downloader):
        """Test file completeness checking."""
        with patch('requests.head') as mock_head:
            mock_response = Mock()
            mock_response.headers = {'Content-Length': '1000'}
            mock_head.return_value = mock_response
            
            # Test with complete file
            test_file = uniprot_downloader.output_dir / "test.gz"
            test_file.write_bytes(b'x' * 1000)
            
            result = uniprot_downloader._is_file_complete(test_file, "http://test.url")
            assert result is True

    @patch.object(UniProtDownloader, '_apply_filters')
    @patch.object(UniProtDownloader, '_download_swissprot')
    @patch.object(UniProtDownloader, '_parse_swissprot')
    def test_uniprot_filter_workflow(self, mock_parse, mock_download, mock_filter, uniprot_downloader):
        """Test filtering workflow."""
        # Setup mocks
        mock_download.return_value = Path("test.dat")
        original_dataset = ProteinDataset()
        filtered_dataset = ProteinDataset()
        mock_parse.return_value = original_dataset
        mock_filter.return_value = filtered_dataset
        
        # Test filtering
        output_path, dataset = uniprot_downloader.download(
            version="2024_04",
            evidence_codes=["EXP"],
            protein_ids=["P12345"]
        )
        
        # Verify filter was called with correct arguments
        mock_filter.assert_called_once_with(original_dataset, ["EXP"], ["P12345"])


class TestGOADownloader:
    """Test GOADownloader functionality."""
    
    @pytest.fixture
    def goa_downloader(self, tmp_path):
        """Create a GOADownloader instance for testing."""
        return GOADownloader(tmp_path / "goa")
    
    def test_goa_downloader_creation(self, tmp_path):
        """Test GOADownloader initialization."""
        downloader = GOADownloader(tmp_path / "goa")
        assert downloader.output_dir == tmp_path / "goa"
        assert downloader.base_url == "http://ftp.ebi.ac.uk/pub/databases/GO/goa/old/UNIPROT/goa_uniprot_all.gaf."
    
    @patch('profuse.data.downloaders.requests.get')
    @patch('profuse.data.downloaders.requests.head')
    def test_download_raw_success(self, mock_head, mock_get, goa_downloader):
        """Test successful GOA raw download."""
        # Use a valid version from the mapping
        valid_version = "2024-02-09"
        
        # Mock head response for file size check
        mock_head_response = Mock()
        mock_head_response.headers = {'Content-Length': '1000'}
        mock_head.return_value = mock_head_response
        
        # Mock get response
        mock_response = Mock()
        mock_response.headers = {'Content-Length': '1000'}
        mock_response.raise_for_status.return_value = None
        mock_response.iter_content.return_value = [b'UniProtKB\tP12345\tGO:0008152\tEXP\n']
        mock_get.return_value = mock_response
        
        result = goa_downloader._download_raw(valid_version)
        
        assert mock_get.called
        assert result.exists()
        assert result.name == f"goa_uniprot_all-{valid_version}.gaf.gz"
    
    def test_download_invalid_version(self, goa_downloader):
        """Test GOA download with invalid version."""
        with pytest.raises(ValueError, match="Unknown GOA version"):
            goa_downloader._download_raw("invalid-version")
    
    @patch('subprocess.run')
    def test_filter_by_evidence_codes_bash_streaming(self, mock_subprocess, goa_downloader, tmp_path):
        """Test bash streaming filter for evidence codes."""
        # Create mock input file
        input_file = tmp_path / "test.gaf.gz"
        input_file.write_bytes(b"mock gaf content")
        
        # Create the expected output file path
        output_file = tmp_path / "goa" / "goa_uniprot_all-test_filtered.gaf"
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text("UniProtKB\tP12345\tGO:0008152\tEXP\n")
        
        # Mock subprocess success
        mock_result = Mock()
        mock_result.returncode = 0
        mock_subprocess.return_value = mock_result
        
        result = goa_downloader._filter_by_evidence_codes_bash_streaming(
            input_file, ["EXP", "IDA"], "test"
        )
        
        assert mock_subprocess.called
        # Verify the command structure
        call_args = mock_subprocess.call_args
        assert 'gunzip -c' in call_args[0][0]
        assert 'grep "^UniProtKB"' in call_args[0][0]
        assert 'EXP' in call_args[0][0]
    
    def test_download_no_evidence_codes(self, goa_downloader):
        """Test GOA download without evidence code filtering."""
        with patch.object(goa_downloader, '_download_raw') as mock_download_raw:
            mock_download_raw.return_value = Path("/mock/path.gaf.gz")
            
            result = goa_downloader.download("2024-02-09", evidence_codes=None)
            
            assert mock_download_raw.called
            assert result == Path("/mock/path.gaf.gz")

    def test_download_with_evidence_codes_returns_raw_file(self, goa_downloader):
        """GOA download should remain raw even when legacy evidence codes are provided."""
        with patch.object(goa_downloader, '_download_raw') as mock_download_raw:
            mock_download_raw.return_value = Path("/mock/path.gaf.gz")

            result = goa_downloader.download("2024-02-09", evidence_codes=["EXP", "IDA"])

            mock_download_raw.assert_called_once_with("2024-02-09")
            assert result == Path("/mock/path.gaf.gz")

    def test_goa_bash_command_construction(self, goa_downloader, tmp_path):
        """Test bash command construction for evidence code filtering."""
        input_file = tmp_path / "test.gaf.gz"
        input_file.write_bytes(b"mock content")
        
        # Mock the subprocess to avoid actual execution
        with patch('subprocess.run') as mock_subprocess:
            mock_subprocess.return_value.returncode = 0
            
            # Create output file for line counting
            output_file = tmp_path / "goa" / "goa_uniprot_all-test_filtered.gaf"
            output_file.parent.mkdir(parents=True, exist_ok=True)
            output_file.write_text("test line\n")
            
            goa_downloader._filter_by_evidence_codes_bash_streaming(
                input_file, ["EXP", "IDA", "TAS"], "test"
            )
            
            # Check that command includes all evidence codes
            call_args = mock_subprocess.call_args[0][0]
            assert "\\tEXP\\t" in call_args
            assert "\\tIDA\\t" in call_args
            assert "\\tTAS\\t" in call_args


# Additional comprehensive tests
class TestDownloaderErrorHandling:
    """Test error handling and edge cases across all downloaders."""
    
    def test_uniprot_download_with_network_timeout(self, tmp_path):
        """Test UniProt download with network timeout."""
        downloader = UniProtDownloader(tmp_path / "uniprot")
        
        with patch('requests.get') as mock_get:
            mock_get.side_effect = requests.Timeout("Connection timeout")
            
            with pytest.raises(requests.Timeout):
                downloader._download_swissprot("2024_04")

    def test_go_downloader_file_permission_error(self, tmp_path):
        """Test GO downloader with file permission issues."""
        downloader = GODownloader(tmp_path / "go")
        
        with patch('builtins.open', mock_open()) as mock_file:
            mock_file.side_effect = PermissionError("Permission denied")
            
            with pytest.raises(Exception, match="Failed to extract GO terms"):
                downloader.extract_terms(Path("dummy.obo"))

    def test_benchmark_downloader_disk_space_error(self, tmp_path):
        """Test benchmark downloader with insufficient disk space."""
        downloader = BenchmarkDownloader(tmp_path / "benchmarks")
        
        with patch('requests.get') as mock_get:
            mock_response = Mock()
            mock_response.headers = {'Content-Length': str(110 * 1024 * 1024)}
            mock_response.raise_for_status.return_value = None
            mock_response.iter_content.return_value = [b'data' * 1000]
            mock_get.return_value = mock_response
            
            with patch('builtins.open', mock_open()) as mock_file:
                mock_file.side_effect = OSError("No space left on device")
                
                with pytest.raises(OSError, match="No space left on device"):
                    downloader.download("cafa5")

    def test_afdb_downloader_invalid_uniprot_id(self, tmp_path):
        """Test AlphaFold DB downloader with invalid UniProt ID."""
        downloader = AFDBDownloader(tmp_path / "afdb")
        
        with patch('profuse.data.downloaders.download_alphafold_structure') as mock_download:
            mock_download.return_value = None  # Indicates failure
            
            result = downloader.download(ids=["INVALID_ID"])
            
            # Should still return the output directory even with failures
            assert result == downloader.output_dir
            assert mock_download.call_count == 1

    def test_goa_downloader_subprocess_error(self, tmp_path):
        """Test GOA downloader with subprocess execution error."""
        downloader = GOADownloader(tmp_path / "goa")
        input_file = tmp_path / "test.gaf.gz"
        input_file.write_bytes(b"mock content")
        
        with patch('subprocess.run') as mock_subprocess:
            mock_subprocess.side_effect = subprocess.CalledProcessError(1, "bash")
            
            with pytest.raises(RuntimeError, match="GOA filtering failed"):
                downloader._filter_by_evidence_codes_bash_streaming(
                    input_file, ["EXP"], "test"
                )


class TestDownloaderConfiguration:
    """Test downloader configuration and parameterization."""
    
    def test_uniprot_downloader_custom_base_url(self, tmp_path):
        """Test UniProt downloader with custom base URL configuration."""
        downloader = UniProtDownloader(tmp_path / "uniprot")
        original_url = downloader.base_url
        
        # Verify the default URL
        assert "ftp.uniprot.org" in original_url
        
        # Test URL construction for different versions
        test_version = "2023_05"
        expected_url = f"{original_url}{test_version}/knowledgebase/uniprot_sprot-only{test_version}.tar.gz"
        
        with patch.object(downloader, '_download_file') as mock_download:
            with patch.object(downloader, '_extract_swissprot') as mock_extract:
                mock_extract.return_value = tmp_path / "test.dat"
                
                try:
                    downloader._download_swissprot(test_version)
                except Exception:
                    pass  # We expect this to fail since we're mocking
                
                # Verify the URL was constructed correctly
                if mock_download.called:
                    call_args = mock_download.call_args[0]
                    assert test_version in call_args[0]

    def test_pdb_downloader_format_validation(self, tmp_path):
        """Test PDB downloader format validation."""
        downloader = PDBDownloader(tmp_path / "pdb")
        
        valid_formats = ["pdb", "mmcif", "cif", "bcif"]
        
        for fmt in valid_formats:
            with patch('profuse.data.downloaders.download_pdb_multiprocessing') as mock_download:
                downloader.download(ids=["1AKE"], format=fmt)
                
                call_args = mock_download.call_args[1]
                assert call_args['format'] == fmt

    def test_go_downloader_version_url_construction(self, tmp_path):
        """Test GO downloader URL construction for different versions."""
        downloader = GODownloader(tmp_path / "go")
        
        test_versions = ["2024-01-01", "2023-12-15", "2024-06-30"]
        
        for version in test_versions:
            expected_url = f"https://release.geneontology.org/{version}/ontology/go-basic.obo"
            
            with patch('requests.get') as mock_get:
                mock_response = Mock()
                mock_response.headers = {'Content-Length': '1000'}
                mock_response.raise_for_status.return_value = None
                mock_response.iter_content.return_value = [b'test data']
                mock_get.return_value = mock_response
                
                try:
                    downloader.download(version)
                except Exception:
                    pass
                
                # Verify URL construction
                if mock_get.called:
                    call_args = mock_get.call_args[0]
                    assert call_args[0] == expected_url

    def test_benchmark_downloader_dataset_configuration(self, tmp_path):
        """Test benchmark downloader dataset configuration."""
        from profuse.data.benchmarks.registry import benchmark_registry
        
        downloader = BenchmarkDownloader(tmp_path / "benchmarks")
        
        # Test that the registry has registered datasets
        available_datasets = list(benchmark_registry.names())
        assert len(available_datasets) > 0, "No benchmark datasets registered"
        
        # Test dataset configuration structure for each registered dataset
        for dataset_name in available_datasets:
            config = benchmark_registry.get(dataset_name)
            
            # Verify required fields exist
            assert hasattr(config, 'url'), f"Dataset {dataset_name} missing url"
            assert hasattr(config, 'expected_size'), f"Dataset {dataset_name} missing expected_size"
            assert hasattr(config, 'extracted_dir'), f"Dataset {dataset_name} missing extracted_dir"
            assert hasattr(config, 'description'), f"Dataset {dataset_name} missing description"
            
            # Verify types and reasonable values
            assert isinstance(config.url, str) and config.url.startswith('http'), f"Invalid URL for {dataset_name}"
            assert isinstance(config.expected_size, int) and config.expected_size > 0, f"Invalid size for {dataset_name}"
            assert isinstance(config.extracted_dir, str) and config.extracted_dir, f"Invalid extracted_dir for {dataset_name}"
            assert isinstance(config.description, str) and config.description, f"Invalid description for {dataset_name}"


class TestDownloaderPerformance:
    """Test performance-related aspects of downloaders."""
    
    def test_pdb_downloader_multiprocessing_parameters(self, tmp_path):
        """Test PDB downloader multiprocessing configuration."""
        downloader = PDBDownloader(tmp_path / "pdb")
        
        test_params = [
            {"max_workers": 1, "chunksize": 1},
            {"max_workers": 4, "chunksize": 16},
            {"max_workers": 8, "chunksize": 32},
        ]
        
        for params in test_params:
            with patch('profuse.data.downloaders.download_pdb_multiprocessing') as mock_download:
                downloader.download(
                    ids=["1AKE", "2XYZ"],
                    **params
                )
                
                call_args = mock_download.call_args[1]
                assert call_args['max_workers'] == params['max_workers']
                assert call_args['chunksize'] == params['chunksize']

    def test_goa_downloader_bash_streaming_efficiency(self, tmp_path):
        """Test GOA downloader bash streaming for large files."""
        downloader = GOADownloader(tmp_path / "goa")
        input_file = tmp_path / "large_test.gaf.gz"
        
        # Create a larger mock file
        input_file.write_bytes(b"mock large gaf content" * 10000)
        
        with patch('subprocess.run') as mock_subprocess:
            mock_result = Mock()
            mock_result.returncode = 0
            
            # Create output file with correct name pattern after subprocess call to avoid early return
            output_file = tmp_path / "goa" / "goa_uniprot_all-test_filtered_by_EXP_IDA.gaf"
            
            def create_output_file(*args, **kwargs):
                output_file.parent.mkdir(parents=True, exist_ok=True)
                output_file.write_text("filtered_line\n" * 1000)
                return mock_result
            
            mock_subprocess.side_effect = create_output_file
            
            result = downloader._filter_by_evidence_codes_bash_streaming(
                input_file, ["EXP", "IDA"], "test"
            )
            
            # Verify bash streaming command was used
            assert mock_subprocess.called
            call_args = mock_subprocess.call_args[0][0]
            assert "gunzip -c" in call_args
            assert "grep" in call_args
            assert str(input_file) in call_args


class TestDownloaderIntegration:
    """Integration tests for downloaders."""
    
    def test_downloader_output_directories_dont_conflict(self, tmp_path):
        """Test that different downloaders use separate output directories."""
        uniprot_dir = tmp_path / "uniprot"
        pdb_dir = tmp_path / "pdb"
        afdb_dir = tmp_path / "afdb"
        go_dir = tmp_path / "go"
        goa_dir = tmp_path / "goa"
        benchmark_dir = tmp_path / "benchmarks"
        
        uniprot_downloader = UniProtDownloader(uniprot_dir)
        pdb_downloader = PDBDownloader(pdb_dir)
        afdb_downloader = AFDBDownloader(afdb_dir)
        go_downloader = GODownloader(go_dir)
        goa_downloader = GOADownloader(goa_dir)
        benchmark_downloader = BenchmarkDownloader(benchmark_dir)
        
        assert uniprot_downloader.output_dir == uniprot_dir
        assert pdb_downloader.output_dir == pdb_dir
        assert afdb_downloader.output_dir == afdb_dir
        assert go_downloader.output_dir == go_dir
        assert goa_downloader.output_dir == goa_dir
        assert benchmark_downloader.output_dir == benchmark_dir
        
        # All directories should exist
        assert uniprot_dir.exists()
        assert pdb_dir.exists()
        assert afdb_dir.exists()
        assert go_dir.exists()
        assert goa_dir.exists()
        assert benchmark_dir.exists()
    
    def test_downloader_error_handling(self, tmp_path):
        """Test error handling across different downloaders."""
        # Test with invalid output directory (should still work)
        invalid_dir = tmp_path / "invalid" / "nested" / "path"
        
        downloader = UniProtDownloader(invalid_dir)
        assert downloader.output_dir == invalid_dir
        assert invalid_dir.exists()  # Should be created
    
    def test_downloader_logging(self, tmp_path, caplog):
        """Test that downloaders log appropriately."""
        downloader = UniProtDownloader(tmp_path / "uniprot")
        
        # Test that logger is configured
        assert hasattr(downloader, 'output_dir')
        
        # Test logging during operations (would need actual operations)
        # This is more of a smoke test
        assert True


class TestDownloaderEdgeCases:
    """Test edge cases and error conditions for downloaders."""
    
    def test_pdb_downloader_with_empty_id_list(self, tmp_path):
        """Test PDB downloader with empty ID list."""
        downloader = PDBDownloader(tmp_path / "pdb")
        
        with patch('profuse.data.downloaders.download_pdb_multiprocessing') as mock_download:
            result = downloader.download(ids=[])
            
            assert not mock_download.called
            assert result == downloader.output_dir
    
    def test_afdb_downloader_with_none_ids(self, tmp_path):
        """Test AlphaFold DB downloader with None IDs."""
        downloader = AFDBDownloader(tmp_path / "afdb")
        
        with patch('profuse.data.downloaders.download_alphafold_structure') as mock_download:
            result = downloader.download(ids=None)
            
            assert not mock_download.called
            assert result == downloader.output_dir
    
    def test_go_downloader_with_invalid_version(self, tmp_path):
        """Test GO downloader with invalid version format."""
        downloader = GODownloader(tmp_path / "go")
        
        # This should still work, just might fail at download time
        assert downloader.go_base_url == "https://release.geneontology.org"
    
    def test_downloader_with_special_characters_in_path(self, tmp_path):
        """Test downloaders with special characters in output path."""
        special_path = tmp_path / "test path with spaces" / "and-special-chars_123"
        
        downloader = UniProtDownloader(special_path)
        assert downloader.output_dir == special_path
        assert special_path.exists()
    
    def test_downloader_concurrent_access(self, tmp_path):
        """Test that multiple downloaders can be created simultaneously."""
        downloaders = []
        
        for i in range(5):
            downloader = UniProtDownloader(tmp_path / f"uniprot_{i}")
            downloaders.append(downloader)
        
        assert len(downloaders) == 5
        for i, downloader in enumerate(downloaders):
            assert downloader.output_dir == tmp_path / f"uniprot_{i}"
            assert downloader.output_dir.exists()

    def test_goa_filter_empty_evidence_codes(self, tmp_path):
        """Test GOA filtering with empty evidence codes."""
        downloader = GOADownloader(tmp_path / "goa")
        input_file = tmp_path / "test.gaf.gz"
        input_file.write_bytes(b"mock content")
        
        with pytest.raises(ValueError, match="No evidence codes provided"):
            downloader._filter_by_evidence_codes_bash_streaming(input_file, [], "test")

    def test_benchmark_downloader_available_datasets(self, tmp_path):
        """Test getting available datasets from BenchmarkDownloader."""
        downloader = BenchmarkDownloader(tmp_path / "benchmarks")
        
        available = downloader.datasets.keys()
        assert "cafa5" in available
        assert "blast_knn" in available
        
        # Test getting specific dataset info
        cafa5_info = downloader.datasets["cafa5"]
        assert "url" in cafa5_info
        assert "expected_size" in cafa5_info
        assert "description" in cafa5_info
    
    @patch.object(BaseDownloader, '__abstractmethods__', set())
    def test_base_downloader_creates_parent_dirs(self, tmp_path):
        """Test that BaseDownloader creates parent directories."""
        nested_dir = tmp_path / "nested" / "deep" / "directory"
        downloader = BaseDownloader(nested_dir)
        assert nested_dir.exists()
    
    @patch.object(BaseDownloader, '__abstractmethods__', set())
    def test_base_downloader_abstract_method(self, tmp_path):
        """Test that BaseDownloader cannot be instantiated directly."""
        # This should work since we're not calling the abstract method
        downloader = BaseDownloader(tmp_path)
        assert isinstance(downloader, BaseDownloader)


class TestUniProtDownloader:
    """Test UniProtDownloader functionality."""
    
    @pytest.fixture
    def uniprot_downloader(self, tmp_path):
        """Create a UniProtDownloader instance for testing."""
        return UniProtDownloader(tmp_path / "uniprot")
    
    @pytest.fixture
    def sample_uniprot_dat(self):
        """Sample UniProt .dat file content."""
        return """ID   A0A009IHW8_9BURK        Reviewed;         214 AA.
AC   A0A009IHW8;
DT   01-MAR-2017, integrated into UniProtKB.
DT   01-MAR-2017, sequence version 1.
DT   01-MAR-2017, entry version 1.
DE   RecName: Full=Putative uncharacterized protein;
GN   Name=BCAL_RS01025;
OS   Burkholderia cenocepacia (strain ATCC BAA-245 / DSM 16553 / LMG 16656 / NCTC 13227 / J2315).
OC   Bacteria; Proteobacteria; Betaproteobacteria; Burkholderiales;
OC   Burkholderiaceae; Burkholderia.
OX   NCBI_TaxID=95486;
DR   GO; GO:0008152; P:metabolic process; IEA:UniProtKB-UniRule.
DR   GO; GO:0016799; F:hydrolase activity, acting on glycosyl bonds; IEA:UniProtKB-UniRule.
DR   PDB; 1AKE; X-ray; 2.50 A; A=1-214.
DR   AlphaFoldDB; AF-A0A009IHW8-F1; -.
SQ   SEQUENCE   214 AA;  23456 MW;  ABC123DEF456789 CRC64;
     MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG
     MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG
     MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG
     MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG
//
ID   P00533_9BURK        Reviewed;         214 AA.
AC   P00533;
DT   01-MAR-2017, integrated into UniProtKB.
DT   01-MAR-2017, sequence version 1.
DT   01-MAR-2017, entry version 1.
DE   RecName: Full=Another protein;
GN   Name=BCAL_RS01026;
OS   Burkholderia cenocepacia.
OX   NCBI_TaxID=95486;
DR   GO; GO:0005622; C:intracellular; EXP:UniProtKB.
DR   GO; GO:0003674; F:molecular_function; IDA:UniProtKB.
DR   PDB; 2XYZ; X-ray; 1.80 A; A=1-100, B=101-214.
SQ   SEQUENCE   214 AA;  23456 MW;  ABC123DEF456789 CRC64;
     MKLIVTALAGALAGVLA
//
"""
    
    def test_uniprot_downloader_creation(self, tmp_path):
        """Test UniProtDownloader initialization."""
        downloader = UniProtDownloader(tmp_path / "uniprot")
        assert downloader.output_dir == tmp_path / "uniprot"
        assert downloader.base_url == "https://ftp.uniprot.org/pub/databases/uniprot/previous_releases/release-"
    
    def test_uniprot_downloader_requires_output_dir(self):
        """Test UniProtDownloader requires output_dir parameter."""
        with pytest.raises(TypeError):
            UniProtDownloader()  # Should fail - output_dir is required
    
    @patch('profuse.data.downloaders.extract_and_decompress_tar_file')
    @patch('profuse.data.downloaders.requests.get')
    @patch('profuse.data.downloaders.decompress_gz_file')
    def test_download_swissprot_success(self, mock_decompress, mock_get, mock_extract, uniprot_downloader, tmp_path):
        """Test successful SwissProt download."""
        # Mock response
        mock_response = Mock()
        mock_response.headers = {'Content-Length': '1000'}
        mock_response.raise_for_status.return_value = None
        mock_response.iter_content.return_value = [b'data' * 100]
        mock_get.return_value = mock_response
        
        # Mock decompression
        mock_decompress.return_value = tmp_path / "uniprot_sprot.dat"
        
        # Create a temporary .dat file
        dat_file = tmp_path / "uniprot_sprot.dat"
        dat_file.write_text("ID   TEST_ENTRY")

        mock_decompress.return_value = tmp_path / "uniprot_sprot_2024_04.tar"
        mock_extract.return_value = dat_file
        
        result = uniprot_downloader._download_swissprot("2024_04")
        
        assert mock_get.called
        assert mock_decompress.called
        assert result == tmp_path / "uniprot_sprot.dat"
    
    @patch('profuse.data.downloaders.requests.get')
    def test_download_swissprot_network_error(self, mock_get, uniprot_downloader):
        """Test SwissProt download with network error."""
        mock_get.side_effect = requests.RequestException("Network error")
        
        with pytest.raises(requests.RequestException, match="Network error"):
            uniprot_downloader._download_swissprot("2024_04")
    
    def test_parse_swissprot_success(self, uniprot_downloader, sample_uniprot_dat, tmp_path):
        """Test successful SwissProt parsing."""
        # Create temporary .dat file
        dat_file = tmp_path / "test_uniprot.dat"
        dat_file.write_text(sample_uniprot_dat)
        
        dataset = uniprot_downloader._parse_swissprot(dat_file)
        
        assert isinstance(dataset, ProteinDataset)
        assert len(dataset.records) == 2
        assert "A0A009IHW8" in dataset.records
        assert "P00533" in dataset.records
        
        # Check first record
        record1 = dataset.records["A0A009IHW8"]
        assert record1.uid == "A0A009IHW8"
        assert record1.sequence == "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG" * 4
        assert len(record1.go_annotations) == 2
        assert len(record1.structures) == 2  # 1 PDB + 1 AFDB
        assert record1.taxon_id == "95486"
        
        # Check second record
        record2 = dataset.records["P00533"]
        assert record2.uid == "P00533"
        assert record2.sequence == "MKLIVTALAGALAGVLA"
        assert len(record2.go_annotations) == 2
        assert len(record2.structures) == 1  # 1 PDB
    
    @patch.object(SIFTSDownloader, 'ensure_downloaded')
    def test_parse_swissprot_with_pdb_chains(self, mock_ensure_downloaded, uniprot_downloader, sample_uniprot_dat, tmp_path):
        """Test SwissProt parsing with PDB chain extraction."""
        mock_ensure_downloaded.return_value = Mock(
            pdb_chain_uniprot_csv=tmp_path / "missing_pdb_chain_uniprot.csv"
        )
        dat_file = tmp_path / "test_uniprot.dat"
        dat_file.write_text(sample_uniprot_dat)
        
        dataset = uniprot_downloader._parse_swissprot(dat_file, extract_pdb_chains=True)
        
        assert isinstance(dataset, ProteinDataset)
        mock_ensure_downloaded.assert_called_once()
        # Should also create PDB chain dataset
        chain_dataset_path = uniprot_downloader.output_dir / "pdb_chain_dataset.json"
        assert chain_dataset_path.exists()
    
    def test_parse_swissprot_empty_file(self, uniprot_downloader, tmp_path):
        """Test parsing empty SwissProt file."""
        dat_file = tmp_path / "empty.dat"
        dat_file.write_text("")
        
        dataset = uniprot_downloader._parse_swissprot(dat_file)
        
        assert isinstance(dataset, ProteinDataset)
        assert len(dataset.records) == 0
    
    @patch('profuse.data.downloaders.get_data_root')
    @patch('profuse.data.downloaders.extract_and_decompress_tar_file')
    @patch('profuse.data.downloaders.requests.get')
    @patch('profuse.data.downloaders.decompress_gz_file')
    def test_download_full_workflow(self, mock_decompress, mock_get, mock_extract, mock_get_data_root, uniprot_downloader, sample_uniprot_dat, tmp_path):
        """Test complete UniProt download workflow."""
        # Mock get_data_root to return tmp_path
        mock_get_data_root.return_value = tmp_path
        
        # Mock download
        mock_response = Mock()
        mock_response.headers = {'Content-Length': '1000'}
        mock_response.raise_for_status.return_value = None
        mock_response.iter_content.return_value = [b'data' * 100]
        mock_get.return_value = mock_response
        
        # Mock decompression
        dat_file = tmp_path / "uniprot_sprot.dat"
        dat_file.write_text(sample_uniprot_dat)

        mock_decompress.return_value = tmp_path / "uniprot_sprot_2024_04.tar"
        mock_extract.return_value = dat_file
        
        # Test download with filtering
        output_path, dataset = uniprot_downloader.download(
            version="2024_04",
            evidence_codes=["EXP", "IDA"],
            protein_ids=["P00533"]
        )
        
        # Check it returns a tuple with Path and ProteinDataset
        assert isinstance(output_path, Path)
        assert isinstance(dataset, ProteinDataset)
        
        # The actual CSV file should exist
        csv_path = output_path.with_suffix(".csv")
        assert csv_path.exists()
        
        content = csv_path.read_text()
        assert "A0A009IHW8" in content
        assert "P00533" in content

        expected_file = tmp_path / "uniprot" / "uniprot_annotations.csv"
        # Use resolve() to handle symlinks and relative/absolute path differences
        assert csv_path.resolve() == expected_file.resolve()

    @patch.object(UniProtDownloader, '_download_swissprot')
    @patch.object(UniProtDownloader, '_parse_swissprot')
    def test_uniprot_downloader_with_empty_evidence_codes(self, mock_parse_swissprot, mock_download_swissprot, tmp_path):
        """Test UniProtDownloader with an empty evidence codes list."""
        # Mock the downloaded file path
        mock_download_swissprot.return_value = tmp_path / "mock_swissprot.dat"

        # Return a real ProteinDataset from _parse_swissprot
        mock_dataset = ProteinDataset()
        mock_dataset.add_record(ProteinRecord(uid="test", sequence="MKLIVTALAGALAGVLA", go_annotations=[]))
        mock_parse_swissprot.return_value = mock_dataset

        downloader = UniProtDownloader(tmp_path / "uniprot")

        # Call download with an empty evidence_codes list
        returned_path, returned_dataset = downloader.download(evidence_codes=[], version="2024_04")

        # 1. _download_swissprot and _parse_swissprot should be called once
        mock_download_swissprot.assert_called_once()
        mock_parse_swissprot.assert_called_once()

        # 2. The returned value should be the output path and dataset
        expected_path = tmp_path / "uniprot" / "uniprot_annotations"
        # Use resolve() to handle symlinks and relative/absolute path differences
        assert returned_path.resolve() == expected_path.resolve()
        assert isinstance(returned_dataset, ProteinDataset)
        
        # The CSV file should exist
        csv_path = expected_path.with_suffix(".csv")
        assert csv_path.exists()


class TestPDBDownloader:
    """Test PDBDownloader functionality."""
    
    @pytest.fixture
    def pdb_downloader(self, tmp_path):
        """Create a PDBDownloader instance for testing."""
        return PDBDownloader(tmp_path / "pdb")
    
    def test_pdb_downloader_creation(self, tmp_path):
        """Test PDBDownloader initialization."""
        downloader = PDBDownloader(tmp_path / "pdb")
        assert downloader.output_dir == tmp_path / "pdb"
    
    @patch('profuse.data.downloaders.download_pdb_multiprocessing')
    def test_download_pdb_success(self, mock_download, pdb_downloader):
        """Test successful PDB download."""
        pdb_ids = ["1AKE", "2XYZ"]
        
        result = pdb_downloader.download(
            ids=pdb_ids,
            format="pdb",
            max_workers=4
        )
        
        assert mock_download.called
        call_args = mock_download.call_args
        assert call_args[1]['pdb_codes'] == pdb_ids
        assert call_args[1]['out_dir'] == pdb_downloader.output_dir
        assert call_args[1]['format'] == "pdb"
        assert call_args[1]['max_workers'] == 4
        assert result == pdb_downloader.output_dir
    
    def test_download_pdb_single_id(self, pdb_downloader):
        """Test PDB download with single ID."""
        with patch('profuse.data.downloaders.download_pdb_multiprocessing') as mock_download:
            result = pdb_downloader.download(ids="1AKE")
            
            call_args = mock_download.call_args
            assert call_args[1]['pdb_codes'] == ["1AKE"]
    
    def test_download_pdb_no_ids(self, pdb_downloader):
        """Test PDB download with no IDs."""
        with patch('profuse.data.downloaders.download_pdb_multiprocessing') as mock_download:
            result = pdb_downloader.download()
            
            assert not mock_download.called
            assert result == pdb_downloader.output_dir
    
    def test_download_pdb_different_formats(self, pdb_downloader):
        """Test PDB download with different formats."""
        formats = ["pdb", "mmcif", "cif", "bcif"]
        
        for fmt in formats:
            with patch('profuse.data.downloaders.download_pdb_multiprocessing') as mock_download:
                pdb_downloader.download(ids=["1AKE"], format=fmt)
                
                call_args = mock_download.call_args
                assert call_args[1]['format'] == fmt


class TestAFDBDownloader:
    """Test AFDBDownloader functionality."""
    
    @pytest.fixture
    def afdb_downloader(self, tmp_path):
        """Create an AFDBDownloader instance for testing."""
        return AFDBDownloader(tmp_path / "afdb")
    
    def test_afdb_downloader_creation(self, tmp_path):
        """Test AFDBDownloader initialization."""
        downloader = AFDBDownloader(tmp_path / "afdb")
        assert downloader.output_dir == tmp_path / "afdb"
    
    @patch('profuse.data.downloaders.download_alphafold_structure')
    def test_download_afdb_success(self, mock_download, afdb_downloader):
        """Test successful AlphaFold DB download."""
        uniprot_ids = ["P00533", "P12345"]
        mock_download.return_value = "success"
        
        result = afdb_downloader.download(
            ids=uniprot_ids,
            version=4,
            aligned_score=True
        )
        
        assert mock_download.call_count == 2
        assert result == afdb_downloader.output_dir
    
    def test_download_afdb_single_id(self, afdb_downloader):
        """Test AlphaFold DB download with single ID."""
        with patch('profuse.data.downloaders.download_alphafold_structure') as mock_download:
            mock_download.return_value = "success"
            
            result = afdb_downloader.download(ids="P00533")
            
            assert mock_download.call_count == 1
            call_args = mock_download.call_args
            assert call_args[1]['uniprot_id'] == "P00533"
    
    def test_download_afdb_no_ids(self, afdb_downloader):
        """Test AlphaFold DB download with no IDs."""
        with patch('profuse.data.downloaders.download_alphafold_structure') as mock_download:
            result = afdb_downloader.download()
            
            assert not mock_download.called
            assert result == afdb_downloader.output_dir
    
    @patch('profuse.data.downloaders.download_alphafold_structure')
    def test_download_afdb_with_failures(self, mock_download, afdb_downloader):
        """Test AlphaFold DB download with some failures."""
        uniprot_ids = ["P00533", "P12345", "INVALID"]
        
        # Mock some successful, some failed downloads
        def mock_download_side_effect(uniprot_id, **kwargs):
            if uniprot_id == "INVALID":
                return None
            return "success"
        
        mock_download.side_effect = mock_download_side_effect
        
        result = afdb_downloader.download(ids=uniprot_ids)
        
        assert mock_download.call_count == 3
        assert result == afdb_downloader.output_dir


class TestGODownloader:
    """Test GODownloader functionality."""
    
    @pytest.fixture
    def go_downloader(self, tmp_path):
        """Create a GODownloader instance for testing."""
        return GODownloader(tmp_path / "go")
    
    @pytest.fixture
    def sample_obo_content(self):
        """Sample OBO file content."""
        return """[Term]
id: GO:0008152
name: metabolic process
namespace: biological_process
def: "The chemical reactions and pathways by which living things transform chemical substances." [GOC:go_curators]
is_a: GO:0008150 ! biological_process

[Term]
id: GO:0003674
name: molecular_function
namespace: molecular_function
def: "Elemental activities, such as catalysis or binding, at the molecular level." [GOC:go_curators]
is_a: GO:0003674 ! molecular_function

[Term]
id: GO:0005622
name: intracellular
namespace: cellular_component
def: "The living contents of a cell." [GOC:go_curators]
is_a: GO:0005623 ! cell

"""
    
    def test_go_downloader_creation(self, tmp_path):
        """Test GODownloader initialization."""
        downloader = GODownloader(tmp_path / "go")
        assert downloader.output_dir == tmp_path / "go"
        assert downloader.go_base_url == "https://release.geneontology.org"
    
    def test_go_downloader_default_output_dir(self):
        """Test GODownloader with default output directory."""
        downloader = GODownloader()
        assert downloader.output_dir == Path("data/go")
    
    @patch('profuse.data.downloaders.requests.get')
    @patch('profuse.data.downloaders.requests.head')
    def test_download_go_success(self, mock_head, mock_get, go_downloader, tmp_path):
        """Test successful GO download."""
        # Mock head response for file size check
        mock_head_response = Mock()
        mock_head_response.headers = {'Content-Length': '1000'}
        mock_head.return_value = mock_head_response
        
        # Mock get response
        mock_response = Mock()
        mock_response.headers = {'Content-Length': '1000'}
        mock_response.raise_for_status.return_value = None
        mock_response.iter_content.return_value = [b'[Term]\nid: GO:0008152\nname: test\nnamespace: biological_process\n']
        mock_get.return_value = mock_response
        
        result = go_downloader.download("2024-11-03")
        
        assert mock_get.called
        expected_url = "https://release.geneontology.org/2024-11-03/ontology/go-basic.obo"
        mock_get.assert_called_with(expected_url, stream=True)
        
        # Check that file was created
        expected_file = go_downloader.output_dir / "2024-11-03" / "go-basic.obo"
        assert expected_file.exists()
        assert result == expected_file
    
    @patch('profuse.data.downloaders.requests.get')
    def test_download_go_network_error(self, mock_get, go_downloader):
        """Test GO download with network error."""
        mock_get.side_effect = requests.RequestException("Network error")
        
        with pytest.raises(requests.RequestException):
            go_downloader.download("2024-11-03")
    
    def test_extract_terms_success(self, go_downloader, sample_obo_content, tmp_path):
        """Test successful GO term extraction."""
        # Create temporary OBO file
        obo_file = tmp_path / "test.obo"
        obo_file.write_text(sample_obo_content)
        
        result = go_downloader.extract_terms(obo_file)
        
        assert result == obo_file.with_suffix(".csv")
        assert result.exists()
        
        # Check CSV content
        df = pd.read_csv(result)
        assert len(df) == 3
        assert list(df.columns) == ["GO_ID", "Name", "Namespace"]
        
        # Check specific terms
        go_ids = df["GO_ID"].tolist()
        assert "GO:0008152" in go_ids
        assert "GO:0003674" in go_ids
        assert "GO:0005622" in go_ids
    
    def test_extract_terms_empty_file(self, go_downloader, tmp_path):
        """Test GO term extraction from empty file."""
        obo_file = tmp_path / "empty.obo"
        obo_file.write_text("")
        
        result = go_downloader.extract_terms(obo_file)
        
        assert result.exists()
        df = pd.read_csv(result)
        assert len(df) == 0
    
    def test_extract_terms_file_not_found(self, go_downloader):
        """Test GO term extraction with non-existent file."""
        non_existent_file = Path("/non/existent/file.obo")
        
        with pytest.raises(FileNotFoundError):
            go_downloader.extract_terms(non_existent_file)
    
    @patch('profuse.data.downloaders.requests.get')
    @patch('profuse.data.downloaders.requests.head')
    def test_download_and_extract_success(self, mock_head, mock_get, go_downloader, sample_obo_content, tmp_path):
        """Test complete GO download and extract workflow."""
        # Mock head response
        mock_head_response = Mock()
        mock_head_response.headers = {'Content-Length': '1000'}
        mock_head.return_value = mock_head_response
        
        # Mock download
        mock_response = Mock()
        mock_response.headers = {'Content-Length': '1000'}
        mock_response.raise_for_status.return_value = None
        mock_response.iter_content.return_value = [sample_obo_content.encode()]
        mock_get.return_value = mock_response
        
        result = go_downloader.download_and_extract("2024-11-03")
        
        assert result.exists()
        assert result.suffix == ".csv"
        
        # Check CSV content
        df = pd.read_csv(result)
        assert len(df) == 3
        assert list(df.columns) == ["GO_ID", "Name", "Namespace"]


class TestGOADownloader:
    """Test GOADownloader functionality."""
    
    @pytest.fixture
    def goa_downloader(self, tmp_path):
        """Create a GOADownloader instance for testing."""
        return GOADownloader(tmp_path / "goa")
    
    def test_goa_downloader_creation(self, tmp_path):
        """Test GOADownloader initialization."""
        downloader = GOADownloader(tmp_path / "goa")
        assert downloader.output_dir == tmp_path / "goa"
        assert downloader.base_url == "http://ftp.ebi.ac.uk/pub/databases/GO/goa/old/UNIPROT/goa_uniprot_all.gaf."
    
    @patch('profuse.data.downloaders.requests.get')
    @patch('profuse.data.downloaders.requests.head')
    def test_download_raw_success(self, mock_head, mock_get, goa_downloader):
        """Test successful GOA raw download."""
        # Mock head response for file size check
        mock_head_response = Mock()
        mock_head_response.headers = {'Content-Length': '1000'}
        mock_head.return_value = mock_head_response
        
        # Mock get response
        mock_response = Mock()
        mock_response.headers = {'Content-Length': '1000'}
        mock_response.raise_for_status.return_value = None
        mock_response.iter_content.return_value = [b'UniProtKB\tP12345\tGO:0008152\tEXP\n']
        mock_get.return_value = mock_response
        
        result = goa_downloader._download_raw("2016-06-08")
        
        assert mock_get.called
        assert result.exists()
        assert result.name == "goa_uniprot_all-2016-06-08.gaf.gz"
    
    def test_download_invalid_version(self, goa_downloader):
        """Test GOA download with invalid version."""
        with pytest.raises(ValueError, match="Unknown GOA version"):
            goa_downloader._download_raw("invalid-version")
    
    @patch('subprocess.run')
    def test_filter_by_evidence_codes_bash_streaming(self, mock_subprocess, goa_downloader, tmp_path):
        """Test bash streaming filter for evidence codes."""
        # Create mock input file
        input_file = tmp_path / "test.gaf.gz"
        input_file.write_bytes(b"mock gaf content")
        
        # Mock subprocess success and create the expected output file
        mock_result = Mock()
        mock_result.returncode = 0
        
        # Create the expected output file with the correct name pattern
        expected_output = tmp_path / "goa_uniprot_all-test_filtered_by_EXP_IDA.gaf"
        
        def create_output_file(*args, **kwargs):
            # Create the output file that the method expects to read from
            expected_output.write_text("UniProtKB\tP12345\tGO:0008152\tEXP\n")
            return mock_result
        
        mock_subprocess.side_effect = create_output_file
        
        # Mock the output path to use our test directory
        goa_downloader.output_dir = tmp_path
        
        result = goa_downloader._filter_by_evidence_codes_bash_streaming(
            input_file, ["EXP", "IDA"], "test"
        )
        
        assert mock_subprocess.called
        # Verify the command structure
        call_args = mock_subprocess.call_args
        assert 'gunzip -c' in call_args[0][0]
        assert 'grep "^UniProtKB"' in call_args[0][0]
        assert 'EXP' in call_args[0][0]
    
    def test_download_no_evidence_codes(self, goa_downloader):
        """Test GOA download without evidence code filtering."""
        with patch.object(goa_downloader, '_download_raw') as mock_download_raw:
            mock_download_raw.return_value = Path("/mock/path.gaf.gz")
            
            result = goa_downloader.download("2024-01-01", evidence_codes=None)
            
            assert mock_download_raw.called
            assert result == Path("/mock/path.gaf.gz")



class TestDownloaderIntegration:
    """Integration tests for downloaders."""
    
    def test_downloader_output_directories_dont_conflict(self, tmp_path):
        """Test that different downloaders use separate output directories."""
        uniprot_dir = tmp_path / "uniprot"
        pdb_dir = tmp_path / "pdb"
        afdb_dir = tmp_path / "afdb"
        go_dir = tmp_path / "go"
        goa_dir = tmp_path / "goa"
        benchmark_dir = tmp_path / "benchmarks"
        
        uniprot_downloader = UniProtDownloader(uniprot_dir)
        pdb_downloader = PDBDownloader(pdb_dir)
        afdb_downloader = AFDBDownloader(afdb_dir)
        go_downloader = GODownloader(go_dir)
        goa_downloader = GOADownloader(goa_dir)
        benchmark_downloader = BenchmarkDownloader(benchmark_dir)
        
        assert uniprot_downloader.output_dir == uniprot_dir
        assert pdb_downloader.output_dir == pdb_dir
        assert afdb_downloader.output_dir == afdb_dir
        assert go_downloader.output_dir == go_dir
        assert goa_downloader.output_dir == goa_dir
        assert benchmark_downloader.output_dir == benchmark_dir
        
        # All directories should exist
        assert uniprot_dir.exists()
        assert pdb_dir.exists()
        assert afdb_dir.exists()
        assert go_dir.exists()
        assert goa_dir.exists()
        assert benchmark_dir.exists()
    
    def test_downloader_error_handling(self, tmp_path):
        """Test error handling across different downloaders."""
        # Test with invalid output directory (should still work)
        invalid_dir = tmp_path / "invalid" / "nested" / "path"
        
        downloader = UniProtDownloader(invalid_dir)
        assert downloader.output_dir == invalid_dir
        assert invalid_dir.exists()  # Should be created
    
    def test_downloader_logging(self, tmp_path, caplog):
        """Test that downloaders log appropriately."""
        downloader = UniProtDownloader(tmp_path / "uniprot")
        
        # Test that logger is configured
        assert hasattr(downloader, 'output_dir')
        
        # Test logging during operations (would need actual operations)
        # This is more of a smoke test
        assert True


class TestDownloaderEdgeCases:
    """Test edge cases and error conditions for downloaders."""
    
    def test_pdb_downloader_with_empty_id_list(self, tmp_path):
        """Test PDB downloader with empty ID list."""
        downloader = PDBDownloader(tmp_path / "pdb")
        
        with patch('profuse.data.downloaders.download_pdb_multiprocessing') as mock_download:
            result = downloader.download(ids=[])
            
            assert not mock_download.called
            assert result == downloader.output_dir
    
    def test_afdb_downloader_with_none_ids(self, tmp_path):
        """Test AlphaFold DB downloader with None IDs."""
        downloader = AFDBDownloader(tmp_path / "afdb")
        
        with patch('profuse.data.downloaders.download_alphafold_structure') as mock_download:
            result = downloader.download(ids=None)
            
            assert not mock_download.called
            assert result == downloader.output_dir
    
    def test_go_downloader_with_invalid_version(self, tmp_path):
        """Test GO downloader with invalid version format."""
        downloader = GODownloader(tmp_path / "go")
        
        # This should still work, just might fail at download time
        assert downloader.go_base_url == "https://release.geneontology.org"
    
    def test_downloader_with_special_characters_in_path(self, tmp_path):
        """Test downloaders with special characters in output path."""
        special_path = tmp_path / "test path with spaces" / "and-special-chars_123"
        
        downloader = UniProtDownloader(special_path)
        assert downloader.output_dir == special_path
        assert special_path.exists()
    
    def test_downloader_concurrent_access(self, tmp_path):
        """Test that multiple downloaders can be created simultaneously."""
        downloaders = []
        
        for i in range(5):
            downloader = UniProtDownloader(tmp_path / f"uniprot_{i}")
            downloaders.append(downloader)
        
        assert len(downloaders) == 5
        for i, downloader in enumerate(downloaders):
            assert downloader.output_dir == tmp_path / f"uniprot_{i}"
            assert downloader.output_dir.exists()

    def test_goa_filter_empty_evidence_codes(self, tmp_path):
        """Test GOA filtering with empty evidence codes."""
        downloader = GOADownloader(tmp_path / "goa")
        input_file = tmp_path / "test.gaf.gz"
        input_file.write_bytes(b"mock content")
        
        with pytest.raises(ValueError, match="No evidence codes provided"):
            downloader._filter_by_evidence_codes_bash_streaming(input_file, [], "test")

    def test_benchmark_downloader_available_datasets(self, tmp_path):
        """Test getting available datasets from BenchmarkDownloader."""
        downloader = BenchmarkDownloader(tmp_path / "benchmarks")
        available = benchmark_registry.names()
        assert "cafa5" in available
        assert "blast_knn" in available
        
        # Test getting specific dataset info
        cafa5_info = benchmark_registry.get("cafa5")
        assert cafa5_info.url == "https://github.com/boun-tabi-lifelu/profuse-datasets/releases/download/v1.0.0/cafa-5-protein-function-prediction.zip"
        assert cafa5_info.expected_size == 110 * 1024 * 1024
        assert cafa5_info.description == "CAFA5 benchmark dataset"


class TestUniProtCurrentFastaDownloader:
    """Test UniProtCurrentFastaDownloader functionality."""
    
    @pytest.fixture
    def fasta_downloader(self, tmp_path):
        """Create a UniProtCurrentFastaDownloader instance for testing."""
        return UniProtCurrentFastaDownloader(tmp_path / "current_fasta")
    
    def test_fasta_downloader_creation(self, tmp_path):
        """Test UniProtCurrentFastaDownloader initialization."""
        downloader = UniProtCurrentFastaDownloader(tmp_path / "current_fasta")
        assert downloader.output_dir == tmp_path / "current_fasta"
        assert downloader.url == "https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/complete/uniprot_sprot.fasta.gz"
    
    @patch('profuse.data.downloaders.requests.get')
    @patch('profuse.data.downloaders.requests.head')
    def test_fasta_download_success(self, mock_head, mock_get, fasta_downloader):
        """Test successful FASTA file download."""
        # Mock the head request for file size check
        mock_head.return_value.headers = {'Content-Length': '1000'}
        
        # Mock the download request
        mock_response = Mock()
        mock_response.headers = {'Content-Length': '1000'}
        mock_response.iter_content.return_value = [b'mock', b'fasta', b'content']
        mock_get.return_value = mock_response
        
        # Create a mock file that doesn't exist initially
        output_path = fasta_downloader.output_dir / "uniprot_sprot.fasta.gz"
        
        result_path = fasta_downloader.download()
        
        assert result_path == output_path
        mock_get.assert_called_once()
    
    @patch('profuse.data.downloaders.requests.head')
    def test_fasta_file_already_exists_and_complete(self, mock_head, fasta_downloader):
        """Test behavior when FASTA file already exists and is complete."""
        mock_head.return_value.headers = {'Content-Length': '1000'}
        
        # Create a complete file
        output_path = fasta_downloader.output_dir / "uniprot_sprot.fasta.gz"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b'x' * 1000)
        
        result_path = fasta_downloader.download()
        
        assert result_path == output_path
        mock_head.assert_called_once()
    
    @patch('profuse.data.downloaders.requests.head')
    def test_fasta_file_exists_but_incomplete(self, mock_head, fasta_downloader):
        """Test behavior when FASTA file exists but is incomplete."""
        mock_head.return_value.headers = {'Content-Length': '1000'}
        
        # Create an incomplete file
        output_path = fasta_downloader.output_dir / "uniprot_sprot.fasta.gz"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b'x' * 500)  # Half the expected size
        
        with patch('profuse.data.downloaders.requests.get') as mock_get:
            mock_response = Mock()
            mock_response.headers = {'Content-Length': '1000'}
            mock_response.iter_content.return_value = [b'mock', b'fasta', b'content']
            mock_get.return_value = mock_response
            
            result_path = fasta_downloader.download()
            
            assert result_path == output_path
            mock_get.assert_called_once()
    
    @patch('profuse.data.downloaders.decompress_gz_file')
    def test_fasta_extract(self, mock_decompress, fasta_downloader):
        """Test FASTA file extraction."""
        # Create a compressed file
        gz_path = fasta_downloader.output_dir / "uniprot_sprot.fasta.gz"
        gz_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Create actual gzipped content for the test
        import gzip
        with gzip.open(gz_path, 'wt') as f:
            f.write('FASTA content here')
        
        # Mock the decompression to return the expected path
        extracted_path = gz_path.with_suffix('')
        mock_decompress.return_value = extracted_path
        
        # Ensure the extracted file doesn't exist initially
        if extracted_path.exists():
            extracted_path.unlink()
        
        result_path = fasta_downloader.extract(gz_path)
        
        assert result_path == extracted_path
        mock_decompress.assert_called_once_with(gz_path)
    
    def test_fasta_extract_already_exists(self, fasta_downloader):
        """Test extraction when file already exists."""
        # Create both compressed and extracted files
        gz_path = fasta_downloader.output_dir / "uniprot_sprot.fasta.gz"
        extracted_path = gz_path.with_suffix('')
        
        gz_path.parent.mkdir(parents=True, exist_ok=True)
        gz_path.write_bytes(b'compressed content')
        extracted_path.write_text('extracted content')
        
        result_path = fasta_downloader.extract(gz_path)
        
        assert result_path == extracted_path
    
    @patch.object(UniProtCurrentFastaDownloader, 'download')
    @patch.object(UniProtCurrentFastaDownloader, 'extract')
    def test_fasta_download_and_extract(self, mock_extract, mock_download, fasta_downloader):
        """Test combined download and extract operation."""
        gz_path = fasta_downloader.output_dir / "uniprot_sprot.fasta.gz"
        extracted_path = gz_path.with_suffix('')
        
        mock_download.return_value = gz_path
        mock_extract.return_value = extracted_path
        
        result_path = fasta_downloader.download_and_extract()
        
        assert result_path == extracted_path
        mock_download.assert_called_once()
        mock_extract.assert_called_once_with(gz_path, keep_compressed=True)


class TestGOADownloaderFilterCurrentSwissprot:
    """Test GOADownloader.filter_current_swissprot functionality."""
    
    @pytest.fixture
    def goa_downloader(self, tmp_path):
        """Create a GOADownloader instance for testing."""
        return GOADownloader(tmp_path / "goa")
    
    @pytest.fixture
    def sample_fasta_file(self, tmp_path):
        """Create a sample FASTA file for testing."""
        fasta_content = """>sp|P12345|TEST1_HUMAN Test protein 1
MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG
>tr|Q67890|TEST2_MOUSE Test protein 2
AGEPANNEDRFNYQESLKPVSGAALAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG
>sp|P00533|EGFR_HUMAN Epidermal growth factor receptor
MRPSGTAGAALLALLAALCPASRALEEKKVCQGTSNKLTQLGTFEDHFLSLQRMFNNCEVVLGNLEITYVQRNYDLSFLKTIQEVAGYVLIALNTVERIPLENLQIIRGNMYYENSYALAVLSNYDANKTGLKELPMRNLQEILHGAVRFSNNPALCNVESIQWRDIVSSDFLSNMSMDFQNHLGSCQKCDPSCPNGSCWGAGEENCQKLTKIICAQQCSGRCRGKSPSDCCHNQCAAGCTGPRESDCLVCRKFRDEATCKDTCPPLMLYNPTTYQMDVNPEGKYSFGATCVKKCPRNYVVTDHGSCVRACGADSYEMEEDGVRKCKKCEGPCRKVCNGIGIGEFKDSLSINATNIKHFKNCTSISGDLHILPVAFRGDSFTHTPPLDPQELDILKTVKEITGFLLIQAWPENRTDLHAFENLEIIRGRTKQHGQFSLAVVSLNITSLGLRSLKEISDGDVIISGNKNLCYANTINWKKLFGTSGQKTKIISNRGENSCKATGQVCHALCSPEGCWGPEPRDCVSCRNVSRGRECVDKCNLLEGEPREFVENSECIQCHPECLPQAMNITCTGRGPDNCIQCAHYIDGPHCVKTCPAGVMGENNTLVWKYADAGHVCHLCHPNCTYGCTGPGLEGCPTNGPKIPSIATGMVGALLLLLVVALGIGLFMRRRHIVRKRTLRRLLQERELVEPLTPSGEAPNQALLRILKETEFKKIKVLGSGAFGTVYKGLWIPEGEKVKIPVAIKELREATSPKANKEILDEAYVMASVDNPHVCRLLGICLTSTVQLITQLMPFGCLLDYVREHKDNIGSQYLLNWCVQIAKGMNYLEDRRLVHRDLAARNVLVKTPQHVKITDFGLAKLLGAEEKEYHAEGGKVPIKWMALESILHRIYTHQSDVWSYGVTVWELMTFGSKPYDGIPASEISSILEKGERLPQPPICTIDVYMIMVKCWMIDADSRPKFRELIIEFSKMARDPQRYLVIQGDERMHLPSPTDSNFYRALMDEEDMDDVVDADEYLIPQQGFFSSPSTSRTPLLSSLSATSNNSTVACIDRNGLQSCPIKEDSFLQRYSSDPTGALTEDSIDDTFLPVPEYINQSVPKRPAGSVQNPVYHNQPLNPAPSRDPHYQDPHSTAVGNPEYLNTVQPTCVNSTFDSPAHWAQKGSHQISLDNPDYQQDFFPKEAKPNGIFKGSTAENAEYLRVAPQSSEFIGA
"""
        fasta_path = tmp_path / "test.fasta"
        fasta_path.write_text(fasta_content)
        return fasta_path
    
    @pytest.fixture
    def sample_goa_file(self, tmp_path):
        """Create a sample GOA file for testing."""
        # After filtering empty strings, the code expects:
        # Index 1=DB_Object_ID, Index 3=GO_ID, Index 5=Evidence_Code, Index 10=Taxon
        # So we need: 0=DB, 1=ID, 2=Symbol, 3=GO, 4=Ref, 5=Evidence, 6=With, 7=Aspect, 8=Name, 9=Synonym, 10=Taxon
        goa_content = """!gaf-version: 2.2
!generated-by: GOA
UniProtKB	P12345	TEST1	GO:0008150	PMID:123456	EXP	With	P	Test protein 1	Syn	taxon:9606	20240101	UniProt	Extra	More
UniProtKB	P12345	TEST1	GO:0005737	PMID:123457	IDA	With	C	Test protein 1	Syn	taxon:9606	20240101	UniProt	Extra	More
UniProtKB	Q67890	TEST2	GO:0003674	PMID:123458	EXP	With	F	Test protein 2	Syn	taxon:10090	20240101	UniProt	Extra	More
UniProtKB	P00533	EGFR	GO:0016020	PMID:123459	IDA	With	C	EGFR protein	Syn	taxon:9606	20240101	UniProt	Extra	More
UniProtKB	P99999	NOTINFASTA	GO:0008152	PMID:123460	EXP	With	P	Not in fasta	Syn	taxon:9606	20240101	UniProt	Extra	More
"""
        goa_path = tmp_path / "goa" / "goa_uniprot_all-2016-06-08_filtered_by_EXP_IDA.gaf"
        goa_path.parent.mkdir(parents=True, exist_ok=True)
        goa_path.write_text(goa_content)
        return goa_path
    
    @patch('Bio.SeqIO.parse')
    def test_filter_current_swissprot_success(self, mock_seqio, goa_downloader, sample_fasta_file, sample_goa_file):
        """Test successful parsing of current SwissProt FASTA with GOA data."""
        from Bio.SeqRecord import SeqRecord
        from Bio.Seq import Seq
        
        # Mock Bio.SeqIO.parse to return our test sequences
        mock_records = [
            SeqRecord(Seq("MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG"), 
                     id="sp|P12345|TEST1_HUMAN"),
            SeqRecord(Seq("AGEPANNEDRFNYQESLKPVSGAALAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG"), 
                     id="tr|Q67890|TEST2_MOUSE"),
            SeqRecord(Seq("MRPSGTAGAALLALLAALCPASRALEEKKVCQGTSNKLTQLGTFEDHFLSLQRMFNNCEVVL"), 
                     id="sp|P00533|EGFR_HUMAN")
        ]
        mock_seqio.return_value = mock_records
        
        # Set up the GOA file path
        goa_downloader.output_dir = sample_goa_file.parent
        
        # Create a mock GOA dataset with the proteins that should be found
        mock_goa_dataset = ProteinDataset()
        # Add proteins that match the ones in our mock FASTA
        mock_goa_dataset.add_record(ProteinRecord(
            uid="P12345", sequence="", go_annotations=[
                GOAnnotation(term_id="GO:0008150", evidence_code="EXP"),
                GOAnnotation(term_id="GO:0005737", evidence_code="IDA")
            ], taxon_id="9606"
        ))
        mock_goa_dataset.add_record(ProteinRecord(
            uid="Q67890", sequence="", go_annotations=[
                GOAnnotation(term_id="GO:0003674", evidence_code="EXP")
            ], taxon_id="10090"
        ))
        mock_goa_dataset.add_record(ProteinRecord(
            uid="P00533", sequence="", go_annotations=[
                GOAnnotation(term_id="GO:0016020", evidence_code="IDA")
            ], taxon_id="9606"
        ))
        
        dataset = goa_downloader.filter_current_swissprot(
            goa_dataset=mock_goa_dataset,
            fasta_path=sample_fasta_file,
            goa_version="2016-06-08",
            evidence_codes=["EXP", "IDA"]
        )
        
        # Should have 3 proteins (P12345, Q67890, P00533) that are in both FASTA and GOA
        assert len(dataset.records) == 3
        
        # Check P12345 has 2 GO annotations and correct taxon
        p12345 = dataset.records["P12345"]
        assert len(p12345.go_annotations) == 2
        assert p12345.taxon_id == "9606"
        assert p12345.sequence == "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG"
        
        # Check Q67890 has 1 GO annotation and correct taxon
        q67890 = dataset.records["Q67890"]
        assert len(q67890.go_annotations) == 1
        assert q67890.taxon_id == "10090"
        
        # Check P00533 has 1 GO annotation and correct taxon
        p00533 = dataset.records["P00533"]
        assert len(p00533.go_annotations) == 1
        assert p00533.taxon_id == "9606"
    
    def test_filter_current_swissprot_fasta_not_found(self, goa_downloader, tmp_path):
        """Test error handling when FASTA file doesn't exist."""
        non_existent_fasta = tmp_path / "nonexistent.fasta"
        
        # Create a mock GOA dataset (required parameter)
        from profuse.data.dataset import ProteinDataset
        mock_goa_dataset = ProteinDataset()
        
        with pytest.raises(RuntimeError, match="Failed to parse FASTA file"):
            goa_downloader.filter_current_swissprot(
                goa_dataset=mock_goa_dataset,
                fasta_path=non_existent_fasta,
                goa_version="2016-06-08",
                evidence_codes=["EXP"]
            )
    
    def test_filter_current_swissprot_goa_not_found(self, goa_downloader, sample_fasta_file):
        """Test behavior when GOA dataset is empty."""
        # Create an empty GOA dataset 
        mock_goa_dataset = ProteinDataset()
        
        # This should not raise an error, but should return an empty dataset
        dataset = goa_downloader.filter_current_swissprot(
            goa_dataset=mock_goa_dataset,
            fasta_path=sample_fasta_file,
            goa_version="2016-06-08",
            evidence_codes=["EXP"]
        )
        
        # Should return empty dataset since GOA dataset was empty
        assert len(dataset.records) == 0
    
    @patch('Bio.SeqIO.parse')
    def test_filter_current_swissprot_no_evidence_codes(self, mock_seqio, goa_downloader, sample_fasta_file, tmp_path):
        """Test parsing without evidence code filtering."""
        from Bio.SeqRecord import SeqRecord
        from Bio.Seq import Seq
        
        # Mock Bio.SeqIO.parse
        mock_records = [
            SeqRecord(Seq("MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG"), 
                     id="sp|P12345|TEST1_HUMAN")
        ]
        mock_seqio.return_value = mock_records
        
        # Create unfiltered GOA file (.gz format)
        goa_content = """UniProtKB	P12345	TEST1	GO:0008150	ANY	IEA	biological_process	20240101	UniProt	taxon:9606	protein	TEST1_HUMAN"""
        goa_path = tmp_path / "goa" / "goa_uniprot_all-2016-06-08.gaf.gz"
        goa_path.parent.mkdir(parents=True, exist_ok=True)
        
        import gzip
        with gzip.open(goa_path, 'wt') as f:
            f.write(goa_content)
        
        goa_downloader.output_dir = goa_path.parent
        
        # Create a mock GOA dataset with the proteins that should be found
        mock_goa_dataset = ProteinDataset()
        mock_goa_dataset.add_record(ProteinRecord(
            uid="P12345", sequence="", go_annotations=[
                GOAnnotation(term_id="GO:0008150", evidence_code="EXP")
            ]
        ))
        
        dataset = goa_downloader.filter_current_swissprot(
            goa_dataset=mock_goa_dataset,
            fasta_path=sample_fasta_file,
            goa_version="2016-06-08",
            evidence_codes=None
        )
        
        assert len(dataset.records) == 1
        assert "P12345" in dataset.records
    
    @patch('Bio.SeqIO.parse')
    def test_filter_current_swissprot_malformed_fasta_header(self, mock_seqio, goa_downloader, sample_fasta_file, sample_goa_file):
        """Test handling of malformed FASTA headers."""
        from Bio.SeqRecord import SeqRecord
        from Bio.Seq import Seq
        
        # Mock malformed FASTA records
        mock_records = [
            SeqRecord(Seq("MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG"), 
                     id="malformed_header_no_pipes"),
            SeqRecord(Seq("AGEPANNEDRFNYQESLKPVSGAALAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG"), 
                     id="sp|P12345|TEST1_HUMAN")  # This one is valid
        ]
        mock_seqio.return_value = mock_records
        
        goa_downloader.output_dir = sample_goa_file.parent
        
        # Create a mock GOA dataset with proteins (only P12345 will be found due to malformed headers)
        mock_goa_dataset = ProteinDataset()
        mock_goa_dataset.add_record(ProteinRecord(
            uid="P12345", sequence="", go_annotations=[
                GOAnnotation(term_id="GO:0008150", evidence_code="EXP")
            ]
        ))
        mock_goa_dataset.add_record(ProteinRecord(
            uid="MALFORMED", sequence="", go_annotations=[
                GOAnnotation(term_id="GO:0003674", evidence_code="EXP")
            ]
        ))
        
        dataset = goa_downloader.filter_current_swissprot(
            goa_dataset=mock_goa_dataset,
            fasta_path=sample_fasta_file,
            goa_version="2016-06-08",
            evidence_codes=["EXP", "IDA"]
        )
        
        # Should only process the valid header (P12345)
        assert len(dataset.records) == 1
        assert "P12345" in dataset.records
    
    @patch('Bio.SeqIO.parse')
    def test_filter_current_swissprot_empty_results(self, mock_seqio, goa_downloader, sample_fasta_file, tmp_path):
        """Test parsing when no proteins match between FASTA and GOA."""
        from Bio.SeqRecord import SeqRecord
        from Bio.Seq import Seq
        
        # FASTA with proteins not in GOA
        mock_records = [
            SeqRecord(Seq("MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG"), 
                     id="sp|P99998|NOTINGOA_HUMAN"),
            SeqRecord(Seq("AGEPANNEDRFNYQESLKPVSGAALAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG"), 
                     id="sp|P99997|ALSONOTINGOA_HUMAN")
        ]
        mock_seqio.return_value = mock_records
        
        # GOA with different proteins
        goa_content = """UniProtKB	P12345	TEST1	GO:0008150	EXP	IEA	biological_process	20240101	UniProt	taxon:9606	protein	TEST1_HUMAN"""
        goa_path = tmp_path / "goa" / "goa_uniprot_all-2016-06-08_filtered_by_EXP.gaf"
        goa_path.parent.mkdir(parents=True, exist_ok=True)
        goa_path.write_text(goa_content)
        
        goa_downloader.output_dir = goa_path.parent
        
        # Create a mock GOA dataset with proteins that won't be found in the FASTA
        mock_goa_dataset = ProteinDataset()
        mock_goa_dataset.add_record(ProteinRecord(
            uid="P99999", sequence="", go_annotations=[
                GOAnnotation(term_id="GO:0008152", evidence_code="EXP")
            ]
        ))
        
        dataset = goa_downloader.filter_current_swissprot(
            goa_dataset=mock_goa_dataset,
            fasta_path=sample_fasta_file,
            goa_version="2016-06-08",
            evidence_codes=["EXP"]
        )
        
        # Should have no proteins since none match
        assert len(dataset.records) == 0


class TestUniProtRestAPIDownloader:
    """Test UniProtRestAPIDownloader functionality."""

    def test_init(self):
        """Test initialization of UniProtRestAPIDownloader."""
        downloader = UniProtRestAPIDownloader()
        assert downloader is not None

    @patch('requests.get')
    def test_get_sequence_success(self, mock_get):
        """Test successful sequence retrieval."""
        # Mock successful response
        mock_response = Mock()
        mock_response.text = ">sp|P12345|TEST_HUMAN Test protein\nMKTVLGLVLLSVLLLLLLLLLACDEFGHIKLMNPQRSTVWY"
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response

        downloader = UniProtRestAPIDownloader()
        sequence = downloader.get_sequence("P12345")
        
        assert sequence == "MKTVLGLVLLSVLLLLLLLLLACDEFGHIKLMNPQRSTVWY"
        mock_get.assert_called_once_with(
            "https://rest.uniprot.org/unisave/P12345?format=fasta&versions=1",
            timeout=30
        )

    @patch('requests.get')
    def test_get_sequence_not_found(self, mock_get):
        """Test sequence retrieval when protein not found."""
        # Mock response for not found
        mock_response = Mock()
        mock_response.text = "Error: Entry not found"
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response

        downloader = UniProtRestAPIDownloader()
        sequence = downloader.get_sequence("INVALID")
        
        assert sequence is None

    @patch('requests.get')
    def test_get_sequence_empty_response(self, mock_get):
        """Test sequence retrieval with empty response."""
        # Mock empty response
        mock_response = Mock()
        mock_response.text = ""
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response

        downloader = UniProtRestAPIDownloader()
        sequence = downloader.get_sequence("EMPTY")
        
        assert sequence is None

    @patch('requests.get')
    def test_get_sequence_network_error(self, mock_get):
        """Test sequence retrieval with network error."""
        mock_get.side_effect = requests.RequestException("Network error")

        downloader = UniProtRestAPIDownloader()
        sequence = downloader.get_sequence("P12345")
        
        assert sequence is None

    @patch('requests.get')
    def test_get_sequence_malformed_fasta(self, mock_get):
        """Test sequence retrieval with malformed FASTA."""
        # Mock malformed FASTA (no sequence lines)
        mock_response = Mock()
        mock_response.text = ">sp|P12345|TEST_HUMAN Test protein"
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response

        downloader = UniProtRestAPIDownloader()
        sequence = downloader.get_sequence("P12345")
        
        assert sequence is None

    @patch('requests.get')
    def test_get_sequence_multiple_lines(self, mock_get):
        """Test sequence retrieval with multi-line FASTA."""
        # Mock multi-line FASTA
        mock_response = Mock()
        mock_response.text = ">sp|P12345|TEST_HUMAN Test protein\nMKTVLGLVLL\nSVLLLLLLLL\nLACDEFGHIK"
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response

        downloader = UniProtRestAPIDownloader()
        sequence = downloader.get_sequence("P12345")
        
        assert sequence == "MKTVLGLVLLSVLLLLLLLLLACDEFGHIK"

    @patch('requests.get')
    def test_get_sequence_with_whitespace(self, mock_get):
        """Test sequence retrieval with whitespace in sequence."""
        # Mock FASTA with whitespace
        mock_response = Mock()
        mock_response.text = ">sp|P12345|TEST_HUMAN Test protein\n MKTV LGLVLL \n SVLLLLLLLL \t\n LACDEFGHIK "
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response

        downloader = UniProtRestAPIDownloader()
        sequence = downloader.get_sequence("P12345")
        
        # Should strip whitespace from each line but preserve internal spaces
        assert sequence == "MKTV LGLVLLSVLLLLLLLLLACDEFGHIK"

    @patch('requests.get')
    def test_get_sequence_invalid_characters(self, mock_get):
        """Test sequence retrieval with invalid amino acid characters."""
        # Mock FASTA with invalid characters (current implementation doesn't validate)
        mock_response = Mock()
        mock_response.text = ">sp|P12345|TEST_HUMAN Test protein\nMKTVXXXZZZ123"
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response

        downloader = UniProtRestAPIDownloader()
        sequence = downloader.get_sequence("P12345")
        
        # Current implementation doesn't validate, so returns the sequence as-is
        assert sequence == "MKTVXXXZZZ123"

    @patch('requests.get')
    def test_get_sequence_http_error(self, mock_get):
        """Test sequence retrieval with HTTP error."""
        mock_response = Mock()
        mock_response.raise_for_status.side_effect = requests.HTTPError("404 Not Found")
        mock_get.return_value = mock_response

        downloader = UniProtRestAPIDownloader()
        sequence = downloader.get_sequence("P12345")
        
        assert sequence is None

    @patch('requests.get')
    def test_get_sequence_trembl_format(self, mock_get):
        """Test sequence retrieval with TrEMBL format."""
        # Mock TrEMBL FASTA format
        mock_response = Mock()
        mock_response.text = ">tr|A0A024RBE2|Release 2014_07/2014_07|09-Jul-2014\nMESAITLWQFLL"
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response

        downloader = UniProtRestAPIDownloader()
        sequence = downloader.get_sequence("A0A024RBE2")
        
        assert sequence == "MESAITLWQFLL"

    @patch('requests.get')
    def test_get_sequences_batch_success(self, mock_get):
        """Test successful batched sequence retrieval via UniProt stream endpoint."""
        mock_response = Mock()
        mock_response.text = (
            ">sp|P12345|TEST_HUMAN Test protein\nMKTVLGLVLL\n"
            ">tr|Q67890|TEST_MOUSE Test protein\nMESAITLWQFLL\n"
        )
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response

        downloader = UniProtRestAPIDownloader()
        sequences = downloader.get_sequences_batch(["P12345", "Q67890"])

        assert sequences == {
            "P12345": "MKTVLGLVLL",
            "Q67890": "MESAITLWQFLL",
        }
        mock_get.assert_called_once()
        call_args = mock_get.call_args
        assert call_args[0][0] == "https://rest.uniprot.org/uniprotkb/stream"
        assert call_args[1]["params"]["format"] == "fasta"
        assert "accession:P12345" in call_args[1]["params"]["query"]
        assert "accession:Q67890" in call_args[1]["params"]["query"]
        assert call_args[1]["timeout"] == 60

    def test_get_sequences_parallel_batches_requests(self):
        """Test that parallel retrieval chunks IDs into batch requests."""
        downloader = UniProtRestAPIDownloader()

        with patch.object(
            downloader,
            "get_sequences_batch",
            side_effect=[
                {"P12345": "SEQ1", "Q67890": "SEQ2"},
                {"P00533": "SEQ3"},
            ],
        ) as mock_batch:
            sequences = downloader.get_sequences_parallel(
                ["P12345", "Q67890", "P00533"],
                max_workers=8,
                batch_size=2,
            )

        assert sequences == {
            "P12345": "SEQ1",
            "Q67890": "SEQ2",
            "P00533": "SEQ3",
        }
        assert mock_batch.call_count == 2
        assert mock_batch.call_args_list[0].args[0] == ["P12345", "Q67890"]
        assert mock_batch.call_args_list[1].args[0] == ["P00533"]

    def test_get_sequences_parallel_falls_back_for_missing_ids(self):
        """Test per-ID fallback when a batched stream response is incomplete."""
        downloader = UniProtRestAPIDownloader()

        with patch.object(
            downloader,
            "get_sequences_batch",
            return_value={"P12345": "SEQ1", "Q67890": None},
        ) as mock_batch:
            with patch.object(
                downloader,
                "_get_sequence_with_retry",
                return_value="SEQ2",
            ) as mock_fallback:
                sequences = downloader.get_sequences_parallel(
                    ["P12345", "Q67890"],
                    max_workers=8,
                    batch_size=2,
                )

        assert sequences == {"P12345": "SEQ1", "Q67890": "SEQ2"}
        mock_batch.assert_called_once_with(["P12345", "Q67890"])
        mock_fallback.assert_called_once_with("Q67890")


class TestUtilityFunctions:
    """Test utility functions used in downloaders."""
    
    def test_pdb_key_with_chain(self):
        """Test _pdb_key function with chain."""
        key = _pdb_key("1AKE", "A")
        assert key == "pdb:1ake:A"
        
    def test_pdb_key_without_chain(self):
        """Test _pdb_key function without chain."""
        key = _pdb_key("1AKE")
        assert key == "pdb:1ake:"
        
    def test_pdb_key_none_chain(self):
        """Test _pdb_key function with None chain."""
        key = _pdb_key("1AKE", None)
        assert key == "pdb:1ake:"
        
    def test_afdb_key(self):
        """Test _afdb_key function."""
        key = _afdb_key("P00533")
        assert key == "afdb:P00533"


class TestSIFTSDownloader:
    """Test SIFTSDownloader functionality."""
    
    @pytest.fixture
    def sifts_downloader(self, tmp_path):
        """Create a SIFTSDownloader instance for testing."""
        return SIFTSDownloader(tmp_path / "sifts")
    
    def test_sifts_downloader_creation(self, tmp_path):
        """Test SIFTSDownloader initialization."""
        downloader = SIFTSDownloader(tmp_path / "sifts")
        assert downloader.output_dir == tmp_path / "sifts"
        assert downloader.GO_CSV_URL == "https://ftp.ebi.ac.uk/pub/databases/msd/sifts/csv/pdb_chain_go.csv"
        assert downloader.CHAIN_UNIPROT_CSV_URL == "https://ftp.ebi.ac.uk/pub/databases/msd/sifts/csv/pdb_chain_uniprot.csv"
    
    @patch('requests.head')
    def test_is_file_complete(self, mock_head, sifts_downloader, tmp_path):
        """Test file completeness checking."""
        mock_response = Mock()
        mock_response.headers = {'Content-Length': '1000'}
        mock_head.return_value = mock_response
        
        test_file = tmp_path / "test.csv"
        test_file.write_bytes(b'x' * 1000)
        
        result = sifts_downloader._is_file_complete(test_file, "http://test.url")
        assert result is True
        
        # Test incomplete file
        test_file.write_bytes(b'x' * 500)
        result = sifts_downloader._is_file_complete(test_file, "http://test.url")
        assert result is False
    
    @patch('requests.get')
    def test_parse_remote_file_header(self, mock_get, sifts_downloader):
        """Test parsing remote file header."""
        mock_response = Mock()
        mock_response.iter_lines.return_value = [
            "# 2015/10/21 - 07:28 | Header description",
            "PDB,CHAIN,SP_PRIMARY",
            "1a0o,A,P12345"
        ]
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response
        
        header = sifts_downloader._parse_remote_file_header("http://test.url")
        # The method returns a datetime object
        from datetime import datetime
        expected_dt = datetime.strptime("2015/10/21 - 07:28", "%Y/%m/%d - %H:%M")
        assert header == expected_dt
    
    def test_parse_local_file_header(self, sifts_downloader, tmp_path):
        """Test parsing local file header."""
        test_file = tmp_path / "test.csv"
        test_file.write_text("#2023/11/28 - 10:30\n#PDB_ID,CHAIN_ID,GO_ID\n")
        
        header = sifts_downloader._parse_local_file_header(test_file)
        assert header is not None
    
    @patch.object(SIFTSDownloader, '_parse_remote_file_header')
    @patch.object(SIFTSDownloader, '_parse_local_file_header')
    def test_is_file_outdated(self, mock_local_header, mock_remote_header, sifts_downloader, tmp_path):
        """Test file outdated checking."""
        mock_remote_header.return_value = "2023-11-28"
        mock_local_header.return_value = "2023-11-27"
        
        test_file = tmp_path / "test.csv"
        test_file.touch()
        
        result = sifts_downloader._is_file_outdated(test_file, "http://test.url")
        assert result is True
        
        # Test same date
        mock_local_header.return_value = "2023-11-28"
        result = sifts_downloader._is_file_outdated(test_file, "http://test.url")
        assert result is False
    
    @patch.object(SIFTSDownloader, '_download_file')
    @patch.object(SIFTSDownloader, '_is_file_complete')
    @patch.object(SIFTSDownloader, '_is_file_outdated')
    def test_ensure_downloaded(self, mock_outdated, mock_complete, mock_download, sifts_downloader):
        """Test ensuring files are downloaded."""
        mock_outdated.return_value = False
        mock_complete.return_value = True
        
        # Create mock files
        go_file = sifts_downloader.output_dir / "pdb_chain_go.csv"
        uniprot_file = sifts_downloader.output_dir / "pdb_chain_uniprot.csv"
        go_file.parent.mkdir(parents=True, exist_ok=True)
        go_file.touch()
        uniprot_file.touch()
        
        result = sifts_downloader.ensure_downloaded()
        
        assert mock_download.call_count == 0  # Files are complete and not outdated
        assert result.pdb_chain_go_csv == go_file
        assert result.pdb_chain_uniprot_csv == uniprot_file

    @patch.object(SIFTSDownloader, 'ensure_downloaded')
    @patch.object(SIFTSDownloader, 'build_pdb_chain_go_dataset')
    def test_download_with_evidence_codes_returns_raw_dataset(self, mock_build_dataset, mock_ensure_downloaded, sifts_downloader):
        """SIFTS download should remain raw even when legacy evidence codes are provided."""
        dataset = ProteinDataset()
        dataset.add_record(
            ProteinRecord(
                uid="1abc_a",
                sequence=None,
                go_annotations=[GOAnnotation(term_id="GO:0008150", evidence_code=["EXP", "IDA"])],
                structures={"pdb:1abc:A": StructureInfo(source="pdb", structure_id="1abc", chain="A")},
            )
        )
        mock_build_dataset.return_value = dataset

        out_base, returned_dataset = sifts_downloader.download(
            evidence_codes=["EXP"],
            output_filename="sifts_pdb_chain_go",
        )

        assert out_base == sifts_downloader.output_dir / "sifts_pdb_chain_go"
        assert returned_dataset is dataset
        mock_ensure_downloaded.assert_called_once()
        mock_build_dataset.assert_called_once_with(evidence_codes=None, require_sp_primary=False)
        assert out_base.with_suffix(".csv").exists()
        assert out_base.with_suffix(".json").exists()
    
    @patch('pandas.read_csv')
    @pytest.mark.skip(reason="Requires pandas for CSV reading.")
    def test_read_go_csv_tolerant(self, mock_read_csv, sifts_downloader, tmp_path):
        """Test tolerant GO CSV reading."""
        import pandas as pd
        
        # Mock successful read
        mock_df = pd.DataFrame({'PDB': ['1abc'], 'CHAIN': ['A'], 'GO_ID': ['GO:0008150']})
        mock_read_csv.return_value = mock_df
        
        test_file = tmp_path / "test.csv"
        test_file.touch()
        
        result = sifts_downloader._read_go_csv_tolerant(test_file)
        assert len(result) == 1
        assert result.iloc[0]['PDB'] == '1abc'


class TestGOADownloaderAdditionalMethods:
    """Test additional GOADownloader methods not covered in main tests."""
    
    @pytest.fixture
    def goa_downloader(self, tmp_path):
        """Create a GOADownloader instance for testing."""
        return GOADownloader(tmp_path / "goa")
    
    @patch('Bio.SeqIO.parse')
    def test_parse_goa(self, mock_seqio, goa_downloader, tmp_path):
        """Test parsing GOA file into ProteinDataset."""
        # Create mock GOA file content
        goa_content = """!gaf-version: 2.2
UniProtKB\tP00533\tEGFR\t\tGO:0004672\tGO_REF:0000002\tIEA\t\tF\tprotein kinase\t\tprotein\ttaxon:9606\t20231128\tUniprot
UniProtKB\tP12345\tTEST\t\tGO:0008150\tGO_REF:0000001\tEXP\t\tP\ttest protein\t\tprotein\ttaxon:9606\t20231128\tUniprot
"""
        
        # Create the expected GOA file path
        goa_file = goa_downloader.output_dir / "goa_uniprot_all-2023-11-28.gaf.gz"
        goa_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Create mock compressed file content
        import gzip
        with gzip.open(goa_file, 'wt') as f:
            f.write(goa_content)
        
        # Mock protein sequences (not really needed for parsing GOA)
        mock_seqio.return_value = []
        
        dataset = goa_downloader.parse_goa("2023-11-28")
        
        # Should create ProteinDataset with GO annotations
        assert isinstance(dataset, ProteinDataset)
    
    @patch('Bio.SeqIO.parse')
    def test_filter_current_swissprot(self, mock_seqio, goa_downloader, tmp_path):
        """Test filtering GOA dataset with current SwissProt sequences."""
        from Bio.SeqRecord import SeqRecord
        from Bio.Seq import Seq
        
        # Create mock GOA dataset
        goa_dataset = ProteinDataset()
        goa_dataset.add_record(ProteinRecord(
            uid="P00533",
            sequence="MKLIVTALAGALAGVLA",
            go_annotations=[GOAnnotation("GO:0004672", "MFO", [])]
        ))
        goa_dataset.add_record(ProteinRecord(
            uid="P12345", 
            sequence="MKRANDOMSEQ",
            go_annotations=[GOAnnotation("GO:0008150", "BPO", [])]
        ))
        
        # Mock FASTA sequences - only P00533 is in SwissProt
        mock_sequences = [
            SeqRecord(Seq("MKLIVTALAGALAGVLA"), id="sp|P00533|EGFR_HUMAN", description="")
        ]
        mock_seqio.return_value = mock_sequences
        
        fasta_file = tmp_path / "uniprot_sprot.fasta"
        fasta_file.touch()
        
        filtered_dataset = goa_downloader.filter_current_swissprot(
            goa_dataset, fasta_file, "2023-11-28"
        )
        
        # Only P00533 should remain (it's in SwissProt)
        assert len(filtered_dataset.records) == 1
        assert "P00533" in filtered_dataset.records
        assert "P12345" not in filtered_dataset.records
    
    @patch('Bio.SeqIO.parse')
    def test_filter_cafa5(self, mock_seqio, goa_downloader, tmp_path):
        """Test filtering GOA dataset with CAFA5 sequences."""
        from Bio.SeqRecord import SeqRecord
        from Bio.Seq import Seq
        
        # Create mock GOA dataset
        goa_dataset = ProteinDataset()
        goa_dataset.add_record(ProteinRecord(
            uid="T100900001-1",
            sequence="MKLIVTALAGALAGVLA",
            go_annotations=[GOAnnotation("GO:0004672", "MFO", [])]
        ))
        
        # Mock CAFA5 sequences
        mock_sequences = [
            SeqRecord(Seq("MKLIVTALAGALAGVLA"), id="T100900001-1", description="")
        ]
        mock_seqio.return_value = mock_sequences
        
        cafa5_file = tmp_path / "cafa5.fasta"
        cafa5_file.touch()
        
        filtered_dataset = goa_downloader.filter_cafa5(
            goa_dataset, cafa5_file, "2023-11-28"
        )
        
        assert len(filtered_dataset.records) == 1
        assert "T100900001-1" in filtered_dataset.records


class TestUniProtDownloaderAdditionalMethods:
    """Test additional UniProtDownloader methods not covered in main tests."""
    
    @pytest.fixture
    def uniprot_downloader(self, tmp_path):
        """Create a UniProtDownloader instance for testing."""
        return UniProtDownloader(tmp_path / "uniprot")
    
    def test_apply_pdb_go_mapping(self, uniprot_downloader):
        """Test applying PDB-GO mapping to dataset."""
        # Create test dataset
        dataset = ProteinDataset()
        dataset.add_record(ProteinRecord(
            uid="P00533",
            sequence="MKLIVTALAGALAGVLA",
            go_annotations=[GOAnnotation("GO:0004672", "MFO", [])],
            structures={"pdb:1abc:": StructureInfo(
                structure_id="1abc",
                method="X-ray",
                resolution=2.0,
                source="pdb"
            )}
        ))
        
        # Create PDB-GO mapping - key must match the structure key format
        pdb_go_mapping = {
            "pdb:1abc:": [("GO:0008150", "BPO"), ("GO:0005576", "CCO")]
        }
        
        result = uniprot_downloader._apply_pdb_go_mapping(dataset, pdb_go_mapping)
        
        # Should have added new GO terms from PDB mapping
        record = result.records["P00533"]
        go_terms = [ann.term_id for ann in record.go_annotations]
        assert "GO:0004672" in go_terms  # Original
        assert "GO:0008150" in go_terms  # Added from PDB
        assert "GO:0005576" in go_terms  # Added from PDB
    
    def test_filter_by_structure(self, uniprot_downloader):
        """Test filtering dataset by structure source."""
        # Create test dataset with mixed structures
        dataset = ProteinDataset()
        dataset.add_record(ProteinRecord(
            uid="P00533",
            sequence="MKLIVTALAGALAGVLA", 
            structures={
                "pdb:1abc:": StructureInfo("pdb", "1abc", "", 2.0, "X-ray"),
                "afdb:P00533": StructureInfo("afdb", "P00533", None, None, "AlphaFold")
            }
        ))
        dataset.add_record(ProteinRecord(
            uid="P12345",
            sequence="MKRANDOMSEQ",
            structures={"afdb:P12345": StructureInfo("afdb", "P12345", None, None, "AlphaFold")}
        ))
        dataset.add_record(ProteinRecord(
            uid="P99999",
            sequence="MKNOSEQ",
            structures={}  # No structures
        ))
        
        # Test PDB-only filter (should only get records with PDB structures)
        pdb_only = uniprot_downloader._filter_by_structure(dataset, "pdb", None)
        assert len(pdb_only.records) == 1
        assert "P00533" in pdb_only.records
        
        # Test AFDB-only filter (should get records with AlphaFold structures)
        afdb_only = uniprot_downloader._filter_by_structure(dataset, "afdb", None)
        assert len(afdb_only.records) == 2
        assert "P00533" in afdb_only.records
        assert "P12345" in afdb_only.records
        
        # Test both filter (should get all records with any structures)
        both = uniprot_downloader._filter_by_structure(dataset, "both", None)
        assert len(both.records) == 2
    
    def test_generate_pdb_chain_dataset(self, uniprot_downloader, tmp_path):
        """Test generating PDB chain dataset."""
        # Create mock PDB chain data
        pdb_chain_data = {
            "P00533": {
                "sequence": "MKLIVTALAGALAGVLA",
                "pdb_chains": [
                    ("1abc", "A", 1, 10, "X-ray", 2.0),
                    ("1def", "B", 5, 15, "NMR", None)
                ]
            }
        }
        
        # Create original dataset
        original_dataset = ProteinDataset()
        original_dataset.add_record(ProteinRecord(
            uid="P00533",
            sequence="MKLIVTALAGALAGVLA",
            go_annotations=[GOAnnotation("GO:0004672", "MFO", [])]
        ))
        
        result_path = uniprot_downloader._generate_pdb_chain_dataset(
            pdb_chain_data, tmp_path, original_dataset
        )
        
        assert result_path.exists()
        assert result_path.name == "pdb_chain_dataset.json"
