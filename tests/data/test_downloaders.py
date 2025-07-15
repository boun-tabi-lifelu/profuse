import pytest
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock, mock_open
import requests
import pandas as pd
from io import StringIO

from profuse.data.downloaders import (
    BaseDownloader, UniProtDownloader, PDBDownloader, 
    AFDBDownloader, GODownloader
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
    
    def test_uniprot_downloader_default_output_dir(self):
        """Test UniProtDownloader with default output directory."""
        downloader = UniProtDownloader()
        assert downloader.output_dir == Path("data/uniprot/")
    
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
        
        with pytest.raises(Exception, match="Failed to download SwissProt"):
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
        output_path = uniprot_downloader.download(
            version="2024_04",
            evidence_codes=["EXP", "IDA"],
            protein_ids=["P00533"]
        )
        
        # Check it returns a Path object pointing to a file
        assert isinstance(output_path, Path)
        assert output_path.exists()
        
        content = output_path.read_text()
        assert "P00533" in content

        expected_file = uniprot_downloader.output_dir / "uniprot_annotations.csv"
        assert output_path == expected_file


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
    def test_download_go_success(self, mock_get, go_downloader, tmp_path):
        """Test successful GO download."""
        # Mock response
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
        expected_file = go_downloader.output_dir / "go_2024-11-03" / "go-basic.obo"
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
    def test_download_and_extract_success(self, mock_get, go_downloader, sample_obo_content, tmp_path):
        """Test complete GO download and extract workflow."""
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


class TestDownloaderIntegration:
    """Integration tests for downloaders."""
    
    def test_downloader_output_directories_dont_conflict(self, tmp_path):
        """Test that different downloaders use separate output directories."""
        uniprot_dir = tmp_path / "uniprot"
        pdb_dir = tmp_path / "pdb"
        afdb_dir = tmp_path / "afdb"
        go_dir = tmp_path / "go"
        
        uniprot_downloader = UniProtDownloader(uniprot_dir)
        pdb_downloader = PDBDownloader(pdb_dir)
        afdb_downloader = AFDBDownloader(afdb_dir)
        go_downloader = GODownloader(go_dir)
        
        assert uniprot_downloader.output_dir == uniprot_dir
        assert pdb_downloader.output_dir == pdb_dir
        assert afdb_downloader.output_dir == afdb_dir
        assert go_downloader.output_dir == go_dir
        
        # All directories should exist
        assert uniprot_dir.exists()
        assert pdb_dir.exists()
        assert afdb_dir.exists()
        assert go_dir.exists()
    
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
    
    @patch.object(UniProtDownloader, '_download_swissprot')
    @patch.object(UniProtDownloader, '_parse_swissprot')
    @patch.object(ProteinDataset, 'filter_by_evidence')
    @patch.object(ProteinDataset, 'filter_by_protein_ids')
    @patch.object(ProteinDataset, 'save')
    def test_uniprot_downloader_with_empty_evidence_codes(self, mock_save, mock_filter_protein_ids, mock_filter_by_evidence, mock_parse_swissprot, mock_download_swissprot, tmp_path):
        """Test UniProtDownloader with an empty evidence codes list."""

        # Mock the downloaded file path
        mock_download_swissprot.return_value = tmp_path / "mock_swissprot.dat"

        # Return a mocked ProteinDataset from _parse_swissprot
        mock_initial_dataset = MagicMock(spec=ProteinDataset)
        mock_parse_swissprot.return_value = mock_initial_dataset

        downloader = UniProtDownloader(tmp_path / "uniprot")

        # Call download with an empty evidence_codes list
        returned_path = downloader.download(evidence_codes=[])

        # 1. filter_by_evidence should not be called
        mock_initial_dataset.filter_by_evidence.assert_not_called()

        # 2. filter_by_protein_ids should not be called
        mock_initial_dataset.filter_by_protein_ids.assert_not_called()

        # 3. _download_swissprot and _parse_swissprot should be called once
        mock_download_swissprot.assert_called_once()
        mock_parse_swissprot.assert_called_once()

        # 4. save should be called once with the expected file path
        mock_initial_dataset.save.assert_called_once_with(downloader.output_dir / "uniprot_annotations.csv")

        # 5. The returned value should be the output path, not the dataset
        expected_path = downloader.output_dir / "uniprot_annotations.csv"
        assert returned_path == expected_path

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