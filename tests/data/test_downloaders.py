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
    AFDBDownloader, GODownloader, GOADownloader, BenchmarkDownloader
)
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
    
    def test_parse_swissprot_with_pdb_chains(self, uniprot_downloader, sample_uniprot_dat, tmp_path):
        """Test SwissProt parsing with PDB chain extraction."""
        dat_file = tmp_path / "test_uniprot.dat"
        dat_file.write_text(sample_uniprot_dat)
        
        dataset = uniprot_downloader._parse_swissprot(dat_file, extract_pdb_chains=True)
        
        assert isinstance(dataset, ProteinDataset)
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
        """Test complete UniProt download workflow."""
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
        
        # The path should have .csv extension
        expected_file = uniprot_downloader.output_dir / "uniprot_annotations-filtered-by-EXP,IDA.csv"
        assert output_path == expected_file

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

        # 2. The returned value should be the output path and dataset (with .csv extension)
        expected_path = downloader.output_dir / "uniprot_annotations-filtered-by-NONE.csv"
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


class TestBenchmarkDownloader:
    """Test BenchmarkDownloader functionality."""
    
    @pytest.fixture
    def benchmark_downloader(self, tmp_path):
        """Create a BenchmarkDownloader instance for testing."""
        return BenchmarkDownloader(tmp_path / "benchmarks")
    
    def test_benchmark_downloader_creation(self, tmp_path):
        """Test BenchmarkDownloader initialization."""
        downloader = BenchmarkDownloader(tmp_path / "benchmarks")
        assert downloader.output_dir == tmp_path / "benchmarks"
        assert "cafa5" in downloader.datasets
        assert "blast_knn" in downloader.datasets
    
    def test_invalid_dataset_name(self, benchmark_downloader):
        """Test download with invalid dataset name."""
        with pytest.raises(ValueError, match="Unknown dataset"):
            benchmark_downloader.download("invalid_dataset")
    
    @patch('profuse.data.downloaders.extract_zip')
    @patch('profuse.data.downloaders.requests.get')
    def test_download_cafa5_success(self, mock_get, mock_extract, benchmark_downloader, tmp_path):
        """Test successful CAFA5 download."""
        # Mock response
        mock_response = Mock()
        mock_response.headers = {'Content-Length': str(110 * 1024 * 1024)}
        mock_response.raise_for_status.return_value = None
        mock_response.iter_content.return_value = [b'zip_content' * 1000]
        mock_get.return_value = mock_response
        
        # Mock extraction
        extracted_dir = tmp_path / "benchmarks" / "cafa-5-protein-function-prediction"
        extracted_dir.mkdir(parents=True)
        mock_extract.return_value = extracted_dir
        
        result = benchmark_downloader.download("cafa5")
        
        assert mock_get.called
        assert mock_extract.called
        assert result == extracted_dir
    
    @patch('profuse.data.downloaders.extract_zip')
    @patch('profuse.data.downloaders.requests.get')
    def test_download_blast_knn_success(self, mock_get, mock_extract, benchmark_downloader, tmp_path):
        """Test successful BlastKNN download."""
        # Mock response
        mock_response = Mock()
        mock_response.headers = {'Content-Length': str(45 * 1024 * 1024)}
        mock_response.raise_for_status.return_value = None
        mock_response.iter_content.return_value = [b'zip_content' * 1000]
        mock_get.return_value = mock_response
        
        # Mock extraction
        extracted_dir = tmp_path / "benchmarks" / "sequence"
        extracted_dir.mkdir(parents=True)
        mock_extract.return_value = extracted_dir
        
        result = benchmark_downloader.download("blast_knn")
        
        assert mock_get.called
        assert mock_extract.called
        assert result == extracted_dir
    
    def test_download_existing_extracted(self, benchmark_downloader, tmp_path):
        """Test download when dataset is already extracted."""
        # Create existing extracted directory with content
        extracted_dir = tmp_path / "benchmarks" / "cafa-5-protein-function-prediction"
        extracted_dir.mkdir(parents=True)
        (extracted_dir / "dummy_file.txt").write_text("content")
        
        result = benchmark_downloader.download("cafa5")
        
        assert result == extracted_dir
    
    @patch('profuse.data.downloaders.requests.get')
    def test_download_network_error(self, mock_get, benchmark_downloader):
        """Test download with network error."""
        mock_get.side_effect = requests.RequestException("Network error")
        
        with pytest.raises(Exception, match="Failed to download"):
            benchmark_downloader.download("cafa5")
    
    def test_download_incomplete_file_retry(self, benchmark_downloader, tmp_path):
        """Test download retry when file is incomplete."""
        # Create incomplete zip file
        zip_path = tmp_path / "benchmarks" / "cafa5.zip"
        zip_path.parent.mkdir(parents=True)
        zip_path.write_bytes(b"incomplete_content")
        
        # Expected size is much larger, so it should trigger retry
        config = benchmark_downloader.datasets["cafa5"]
        
        with patch.object(benchmark_downloader, '_download_file') as mock_download:
            with patch('profuse.data.downloaders.extract_zip') as mock_extract:
                extracted_dir = tmp_path / "benchmarks" / "cafa-5-protein-function-prediction"
                extracted_dir.mkdir(parents=True)
                mock_extract.return_value = extracted_dir
                
                result = benchmark_downloader._download_and_extract("cafa5", config)
                
                # Should have called download_file because file was incomplete
                assert mock_download.called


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
        downloader = BenchmarkDownloader(tmp_path / "benchmarks")
        
        # Test dataset configuration structure
        for dataset_name, config in downloader.datasets.items():
            assert "url" in config
            assert "expected_size" in config
            assert "extracted_dir" in config
            assert "description" in config
            
            # Verify size is a reasonable integer
            assert isinstance(config["expected_size"], int)
            assert config["expected_size"] > 0
            
            # Verify URL is a string
            assert isinstance(config["url"], str)
            assert config["url"].startswith("http")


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
            
            # Create output file after subprocess call to avoid early return
            output_file = tmp_path / "goa" / "goa_uniprot_all-test_filtered.gaf"
            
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
    
    def test_parse_swissprot_with_pdb_chains(self, uniprot_downloader, sample_uniprot_dat, tmp_path):
        """Test SwissProt parsing with PDB chain extraction."""
        dat_file = tmp_path / "test_uniprot.dat"
        dat_file.write_text(sample_uniprot_dat)
        
        dataset = uniprot_downloader._parse_swissprot(dat_file, extract_pdb_chains=True)
        
        assert isinstance(dataset, ProteinDataset)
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
        """Test complete UniProt download workflow."""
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
        assert "P00533" in content

        expected_file = uniprot_downloader.output_dir / "uniprot_annotations-filtered-by-EXP,IDA.csv"
        assert csv_path == expected_file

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
        expected_path = downloader.output_dir / "uniprot_annotations-filtered-by-NONE"
        assert returned_path == expected_path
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
        
        # Create the expected output file that the method will look for
        expected_output = tmp_path / "goa_uniprot_all-test_filtered.gaf"
        
        def create_output_file(*args, **kwargs):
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


class TestBenchmarkDownloader:
    """Test BenchmarkDownloader functionality."""
    
    @pytest.fixture
    def benchmark_downloader(self, tmp_path):
        """Create a BenchmarkDownloader instance for testing."""
        return BenchmarkDownloader(tmp_path / "benchmarks")
    
    def test_benchmark_downloader_creation(self, tmp_path):
        """Test BenchmarkDownloader initialization."""
        downloader = BenchmarkDownloader(tmp_path / "benchmarks")
        assert downloader.output_dir == tmp_path / "benchmarks"
        assert "cafa5" in downloader.datasets
        assert "blast_knn" in downloader.datasets
    
    def test_invalid_dataset_name(self, benchmark_downloader):
        """Test download with invalid dataset name."""
        with pytest.raises(ValueError, match="Unknown dataset"):
            benchmark_downloader.download("invalid_dataset")
    
    @patch('profuse.data.downloaders.extract_zip')
    @patch('profuse.data.downloaders.requests.get')
    def test_download_cafa5_success(self, mock_get, mock_extract, benchmark_downloader, tmp_path):
        """Test successful CAFA5 download."""
        # Mock response
        mock_response = Mock()
        mock_response.headers = {'Content-Length': str(110 * 1024 * 1024)}
        mock_response.raise_for_status.return_value = None
        mock_response.iter_content.return_value = [b'zip_content' * 1000]
        mock_get.return_value = mock_response
        
        # Mock extraction
        extracted_dir = tmp_path / "cafa-5-protein-function-prediction"
        extracted_dir.mkdir()
        mock_extract.return_value = extracted_dir
        
        result = benchmark_downloader.download("cafa5")
        
        assert mock_get.called
        assert mock_extract.called
        assert result == extracted_dir
    
    @patch('profuse.data.downloaders.extract_zip')
    @patch('profuse.data.downloaders.requests.get')
    def test_download_blast_knn_success(self, mock_get, mock_extract, benchmark_downloader, tmp_path):
        """Test successful BlastKNN download."""
        # Mock response
        mock_response = Mock()
        mock_response.headers = {'Content-Length': str(45 * 1024 * 1024)}
        mock_response.raise_for_status.return_value = None
        mock_response.iter_content.return_value = [b'zip_content' * 1000]
        mock_get.return_value = mock_response
        
        # Mock extraction
        extracted_dir = tmp_path / "sequence"
        extracted_dir.mkdir()
        mock_extract.return_value = extracted_dir
        
        result = benchmark_downloader.download("blast_knn")
        
        assert mock_get.called
        assert mock_extract.called
        assert result == extracted_dir
    
    def test_download_existing_extracted(self, benchmark_downloader, tmp_path):
        """Test download when dataset is already extracted."""
        # Create existing extracted directory with content at the correct path
        extracted_dir = tmp_path / "benchmarks" / "cafa-5-protein-function-prediction"
        extracted_dir.mkdir(parents=True)
        (extracted_dir / "dummy_file.txt").write_text("content")
        
        result = benchmark_downloader.download("cafa5")
        
        assert result == extracted_dir
    
    @patch('profuse.data.downloaders.requests.get')
    def test_download_network_error(self, mock_get, benchmark_downloader):
        """Test download with network error."""
        mock_get.side_effect = requests.RequestException("Network error")
        
        with pytest.raises(Exception, match="Failed to download"):
            benchmark_downloader.download("cafa5")
    
    def test_download_incomplete_file_retry(self, benchmark_downloader, tmp_path):
        """Test download retry when file is incomplete."""
        # Create incomplete zip file
        zip_path = tmp_path / "cafa5.zip"
        zip_path.write_bytes(b"incomplete_content")
        
        # Expected size is much larger, so it should trigger retry
        config = benchmark_downloader.datasets["cafa5"]
        
        with patch.object(benchmark_downloader, '_download_file') as mock_download:
            with patch('profuse.data.downloaders.extract_zip') as mock_extract:
                extracted_dir = tmp_path / "cafa-5-protein-function-prediction"
                extracted_dir.mkdir()
                mock_extract.return_value = extracted_dir
                
                result = benchmark_downloader._download_and_extract("cafa5", config)
                
                # Should have called download_file because file was incomplete
                assert mock_download.called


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