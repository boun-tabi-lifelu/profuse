import pytest
from pathlib import Path
import pandas as pd
from profuse.data.download import (
    download_uniprot_release,
    filter_proteins_by_evidence,
    parse_uniprot_dat_to_dataframe,
    fetch_dataset
)

@pytest.fixture
def sample_dat_content():
    """Sample UniProt dat file content for testing"""
    return """ID   TEST1_HUMAN             Reviewed;         123 AA.
AC   P12345; Q67890;
DR   GO; GO:0003674; F:molecular_function; IEA:InterPro.
DR   GO; GO:0005575; C:cellular_component; EXP:UniProtKB.
DR   PDB; 1ABC; X-ray; 2.00 A; A=1-123.
DR   AlphaFoldDB; P12345;
SQ   SEQUENCE   123 AA;
     MAAAVLGLWG LLALLGPHAA GLAQPAMAQD LKLLRSQLQQ AGKGFVGRVS LFACHRRGGY
     AAAAAAAAAA AAAAAAAAAA AAAAAAAAAA
//
ID   TEST2_HUMAN             Reviewed;         456 AA.
AC   P67890;
DR   GO; GO:0003674; F:molecular_function; IDA:UniProtKB.
DR   GO; GO:0005575; C:cellular_component; IEA:InterPro.
SQ   SEQUENCE   456 AA;
     MKLLLLLLLC LLLLLLLVLS LLLLQLQQQS GQVLESTPPQ KLQVSWEKLQ QLKPFKYLSI
     BBBBBBBBBB BBBBBBBBBB BBBBBBBBBB
//"""

@pytest.fixture
def sample_dat_file(tmp_path, sample_dat_content):
    """Creates a temporary dat file with sample content"""
    dat_file = tmp_path / "test_uniprot.dat"
    dat_file.write_text(sample_dat_content)
    return dat_file

def test_filter_proteins_by_evidence(tmp_path, sample_dat_file):
    """Test filtering proteins by evidence codes"""
    output_file = tmp_path / "filtered.dat"
    evidence_codes = {"EXP", "IDA"}
    
    filter_proteins_by_evidence(sample_dat_file, output_file, evidence_codes)
    
    # Both proteins should be in output as they have either EXP or IDA
    filtered_content = output_file.read_text()
    assert "TEST1_HUMAN" in filtered_content
    assert "TEST2_HUMAN" in filtered_content
    
    # Test with more restrictive evidence codes
    output_file2 = tmp_path / "filtered2.dat"
    filter_proteins_by_evidence(sample_dat_file, output_file2, {"IDA"})
    filtered_content2 = output_file2.read_text()
    assert "TEST1_HUMAN" not in filtered_content2
    assert "TEST2_HUMAN" in filtered_content2

def test_parse_uniprot_dat_to_dataframe(sample_dat_file):
    """Test parsing dat file to DataFrame"""
    df = parse_uniprot_dat_to_dataframe(sample_dat_file)
    
    assert len(df) == 2
    assert list(df.columns) == ["ID", "AFDB", "PDB", "GO ANNOTATIONS", "EVIDENCE CODES", "SEQUENCE"]
    
    # Check first entry
    assert df.iloc[0]["ID"] == "P12345"
    assert df.iloc[0]["AFDB"] == "P12345"
    assert df.iloc[0]["PDB"] == "1ABC"
    assert "GO:0003674" in df.iloc[0]["GO ANNOTATIONS"]
    assert "IEA" in df.iloc[0]["EVIDENCE CODES"]
    assert df.iloc[0]["SEQUENCE"].startswith("MAAAVLGLWG")
    
    # Check second entry
    assert df.iloc[1]["ID"] == "P67890"
    assert pd.isna(df.iloc[1]["AFDB"])
    assert pd.isna(df.iloc[1]["PDB"])
    assert "GO:0003674" in df.iloc[1]["GO ANNOTATIONS"]
    assert df.iloc[1]["SEQUENCE"].startswith("MKLLLLLLLC")

@pytest.mark.integration
def test_download_uniprot_release(tmp_path):
    """Integration test for UniProt download"""
    release_date = "2024_01"  # Use a known release date
    
    # Mock the download and extraction for testing
    def mock_download(url, filename):
        Path(filename).touch()
    
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("urllib.request.urlretrieve", mock_download)
        
        result = download_uniprot_release(release_date, base_path=tmp_path)
        
        assert result.exists()
        assert result.name == f"uniprot_sprot_{release_date}.dat.gz"
        assert result.parent.name == f"uniprot_release_{release_date}"

@pytest.mark.integration
def test_fetch_dataset(tmp_path, sample_dat_file):
    """Integration test for the complete dataset fetch workflow"""
    with pytest.MonkeyPatch.context() as mp:
        def mock_download(release_date, base_path=None):
            return sample_dat_file
        
        mp.setattr("profuse.data.download.download_uniprot_release", mock_download)
        
        result = fetch_dataset("2024_01", ["EXP", "IDA"])
        
        assert result.exists()
        assert result.name == "filtered_go_annotations.csv"
        
        # Verify the output CSV
        df = pd.read_csv(result)
        assert len(df) > 0
        assert "ID" in df.columns
        assert "GO ANNOTATIONS" in df.columns 