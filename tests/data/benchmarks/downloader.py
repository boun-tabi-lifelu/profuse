from profuse.data.benchmarks.downloader import BenchmarkDownloader
from profuse.data.benchmarks.registry import benchmark_registry
import pytest
from unittest.mock import patch, Mock
import requests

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
        assert "cafa5" in benchmark_registry.names()
        assert "blast_knn" in benchmark_registry.names()
        assert "profuse-blastknn-new" in benchmark_registry.names()
    
    def test_invalid_dataset_name(self, benchmark_downloader):
        """Test download with invalid dataset name."""
        with pytest.raises(ValueError, match="Unknown dataset"):
            benchmark_downloader.download("invalid_dataset")
    
    @patch('profuse.data.benchmarks.downloader.extract_zip')
    @patch('profuse.data.benchmarks.downloader.requests.get')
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
    
    @patch('profuse.data.benchmarks.downloader.extract_zip')
    @patch('profuse.data.benchmarks.downloader.requests.get')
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
        # Create existing extracted directory with content at the correct path
        extracted_dir = tmp_path / "benchmarks" / "cafa-5-protein-function-prediction"
        extracted_dir.mkdir(parents=True)
        (extracted_dir / "dummy_file.txt").write_text("content")
        
        result = benchmark_downloader.download("cafa5")
        
        assert result == extracted_dir
    
    @patch('profuse.data.benchmarks.downloader.requests.get')
    def test_download_network_error(self, mock_get, benchmark_downloader):
        """Test download with network error."""
        mock_get.side_effect = requests.RequestException("Network error")
        
        with pytest.raises(Exception, match="Failed to download"):
            benchmark_downloader.download("cafa5")
    
    def test_download_incomplete_file_retry(self, benchmark_downloader, tmp_path):
        """Test download retry when file is incomplete."""
        # The benchmark_downloader fixture already creates the benchmarks directory
        benchmarks_dir = benchmark_downloader.output_dir
        
        # Create incomplete zip file
        zip_path = benchmarks_dir / "cafa5.zip"
        zip_path.write_bytes(b"incomplete_content")
        
        # Expected size is much larger, so it should trigger retry
        config = benchmark_registry.get("cafa5")
        
        with patch.object(benchmark_downloader, '_download_file') as mock_download:
            with patch('profuse.data.benchmarks.downloader.extract_zip') as mock_extract:
                extracted_dir = benchmarks_dir / "cafa-5-protein-function-prediction"
                extracted_dir.mkdir(parents=True)
                mock_extract.return_value = extracted_dir
                
                result = benchmark_downloader._download_and_extract("cafa5", config)
                
                # Should have called download_file because file was incomplete
                assert mock_download.called
                assert result == extracted_dir
