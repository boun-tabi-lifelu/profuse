import pytest
from pathlib import Path
import pandas as pd
from profuse.data.GOAnnotationLoader import GOAnnotationLoader

@pytest.fixture
def loaded_cafa5_loader_from_file(sample_cafa5_tsv):
    """
    Fixture that creates and returns a GOAnnotationLoader instance
    initialized with sample_cafa5_tsv in CAFA5 format.
    """
    return GOAnnotationLoader(format="cafa5", path=sample_cafa5_tsv)

@pytest.fixture
def loaded_pdbch_loader_from_file(sample_pdbch_tsv):
    """
    Fixture that creates and returns a GOAnnotationLoader instance
    initialized with sample_pdbch_tsv in PDBCH format.
    """
    return GOAnnotationLoader(format="pdbch", path=sample_pdbch_tsv)

def test_cafa5_loader(sample_cafa5_tsv):
    """
    Tests loading of GOAnnotationLoader with CAFA5 data.
    """
    loader = GOAnnotationLoader(format="cafa5", path=sample_cafa5_tsv)
    expected_data = {
        'A0A009IHW8': {'BPO': ['GO:0008152'], 'MFO': ['GO:0016799'], 'CCO': []},
        'X6RM59': {'BPO': [], 'MFO': [], 'CCO': ['GO:0005622']}
    }
    assert loader.data == expected_data

def test_pdbch_loader(sample_pdbch_tsv):
    """
    Tests loading of GOAnnotationLoader with PDBCH data.
    """
    loader = GOAnnotationLoader(format="pdbch", path=sample_pdbch_tsv)
    expected_data = {
        '11AS-A': {
            'MFO': [
                'GO:0097367', 'GO:0042802', 'GO:0016879', 'GO:0032559',
                'GO:0016874', 'GO:0017076', 'GO:0032555', 'GO:0005524',
                'GO:0035639', 'GO:0030554', 'GO:0032553'
            ], 
            'BPO': [
                'GO:0016053', 'GO:1901607', 'GO:0006950', 'GO:0032787',
                'GO:0072330', 'GO:0044283', 'GO:0033554', 'GO:0009066',
                'GO:1901605', 'GO:0009067', 'GO:0006974', 'GO:0019752',
                'GO:0006520', 'GO:0008652', 'GO:0043604', 'GO:0006082',
                'GO:0043436', 'GO:0043603', 'GO:0046394', 'GO:0051716'
            ], 
            'CCO': ['GO:0005829']
        }
    }
    assert loader.data == expected_data

def test_get_all_terms_cafa5(loaded_cafa5_loader_from_file):
    """
    Tests get_all_terms() with valid protein ID in CAFA5 data.
    """
    result = loaded_cafa5_loader_from_file.get_all_terms("A0A009IHW8")
    expected = {'BPO': ['GO:0008152'], 'MFO': ['GO:0016799'], 'CCO': []}
    assert result == expected

def test_get_all_terms_cafa5_invalid(loaded_cafa5_loader_from_file):
    """
    Tests get_all_terms() with invalid protein ID in CAFA5 data.
    """
    result = loaded_cafa5_loader_from_file.get_all_terms("A0A009IHWX8")
    assert result is None

def test_get_all_terms_pdbch(loaded_pdbch_loader_from_file):
    """
    Tests get_all_terms() with valid protein ID in PDBCH data.
    """
    result = loaded_pdbch_loader_from_file.get_all_terms("11AS-A")
    expected = {
        'MFO': [
            'GO:0097367', 'GO:0042802', 'GO:0016879', 'GO:0032559',
            'GO:0016874', 'GO:0017076', 'GO:0032555', 'GO:0005524',
            'GO:0035639', 'GO:0030554', 'GO:0032553'
        ], 
        'BPO': [
            'GO:0016053', 'GO:1901607', 'GO:0006950', 'GO:0032787',
            'GO:0072330', 'GO:0044283', 'GO:0033554', 'GO:0009066',
            'GO:1901605', 'GO:0009067', 'GO:0006974', 'GO:0019752',
            'GO:0006520', 'GO:0008652', 'GO:0043604', 'GO:0006082',
            'GO:0043436', 'GO:0043603', 'GO:0046394', 'GO:0051716'
        ], 
        'CCO': ['GO:0005829']
    }
    assert result == expected

def test_get_all_terms_pdbch_invalid(loaded_pdbch_loader_from_file):
    """
    Tests get_all_terms() with invalid protein ID in PDBCH data.
    """
    result = loaded_pdbch_loader_from_file.get_all_terms("11AS-Ax")
    assert result is None

def test_get_specific_go_terms_cafa5(loaded_cafa5_loader_from_file):
    """
    Tests get_specific_go_terms() with valid protein ID and aspect in CAFA5 data.
    """
    result = loaded_cafa5_loader_from_file.get_specific_go_terms("A0A009IHW8", "BPO")
    assert result == ['GO:0008152']

def test_get_specific_go_terms_cafa5_invalid_id(loaded_cafa5_loader_from_file):
    """
    Tests get_specific_go_terms() with invalid protein ID in CAFA5 data.
    """
    result = loaded_cafa5_loader_from_file.get_specific_go_terms("A0A009IHW8x", "BPO")
    assert result is None

def test_get_specific_go_terms_cafa5_invalid_aspect(loaded_cafa5_loader_from_file):
    """
    Tests get_specific_go_terms() with unsupported aspect in CAFA5 data.
    """
    with pytest.raises(ValueError, match="Unsupported aspect: 'BPsO'"):
        loaded_cafa5_loader_from_file.get_specific_go_terms("P12345", "BPsO")

def test_get_specific_go_terms_pdbch(loaded_pdbch_loader_from_file):
    """
    Tests get_specific_go_terms() with valid protein ID and aspect in PDBCH data.
    """
    result = loaded_pdbch_loader_from_file.get_specific_go_terms("11AS-A", "BPO")
    assert result == [
        'GO:0016053', 'GO:1901607', 'GO:0006950', 'GO:0032787',
        'GO:0072330', 'GO:0044283', 'GO:0033554', 'GO:0009066',
        'GO:1901605', 'GO:0009067', 'GO:0006974', 'GO:0019752',
        'GO:0006520', 'GO:0008652', 'GO:0043604', 'GO:0006082',
        'GO:0043436', 'GO:0043603', 'GO:0046394', 'GO:0051716'
    ]

def test_get_specific_go_terms_pdbch_invalid_id(loaded_pdbch_loader_from_file):
    """
    Tests get_specific_go_terms() with invalid protein ID in PDBCH data.
    """
    result = loaded_pdbch_loader_from_file.get_specific_go_terms("A0A009IHW8x", "BPO")
    assert result is None

def test_get_specific_go_terms_pdbch_invalid_aspect(loaded_pdbch_loader_from_file):
    """
    Tests get_specific_go_terms() with unsupported aspect in PDBCH data.
    """
    with pytest.raises(ValueError, match="Unsupported aspect: 'BPsO'"):
        loaded_pdbch_loader_from_file.get_specific_go_terms("P12345", "BPsO")

def test_get_number_of_go_terms_bpo_cafa5(loaded_cafa5_loader_from_file):
    """Test that BPO GO term count is correctly returned for a valid CAFA5 protein."""
    assert loaded_cafa5_loader_from_file.get_number_of_go_terms("A0A009IHW8", "BPO") == 1

def test_get_number_of_go_terms_bpo_zero_cafa5(loaded_cafa5_loader_from_file):
    """Test that BPO GO term count is zero for a CAFA5 protein with no BPO annotations."""
    assert loaded_cafa5_loader_from_file.get_number_of_go_terms("X6RM59", "BPO") == 0

def test_get_number_of_go_terms_bpo_invalid_cafa5(loaded_cafa5_loader_from_file):
    """Test that None is returned for an invalid protein ID in CAFA5 for BPO."""
    assert loaded_cafa5_loader_from_file.get_number_of_go_terms("A0A009IHW8x", "BPO") is None

def test_get_number_of_go_terms_bpo_pdbch(loaded_pdbch_loader_from_file):
    """Test BPO GO term count for a valid PDB-CH protein."""
    assert loaded_pdbch_loader_from_file.get_number_of_go_terms("11AS-A", "BPO") == 20

def test_get_number_of_go_terms_bpo_invalid_pdbch(loaded_pdbch_loader_from_file):
    """Test that None is returned for an invalid protein ID in PDB-CH for BPO."""
    assert loaded_pdbch_loader_from_file.get_number_of_go_terms("A0A009IHW8x", "BPO") is None

def test_get_number_of_go_terms_cco_cafa5(loaded_cafa5_loader_from_file):
    """Test that CCO GO term count is correctly returned for a valid CAFA5 protein."""
    assert loaded_cafa5_loader_from_file.get_number_of_go_terms("X6RM59", "CCO") == 1

def test_get_number_of_go_terms_cco_zero_cafa5(loaded_cafa5_loader_from_file):
    """Test that CCO GO term count is zero for a CAFA5 protein with no CCO annotations."""
    assert loaded_cafa5_loader_from_file.get_number_of_go_terms("A0A009IHW8", "CCO") == 0

def test_get_number_of_go_terms_cco_invalid_cafa5(loaded_cafa5_loader_from_file):
    """Test that None is returned for an invalid protein ID in CAFA5 for CCO."""
    assert loaded_cafa5_loader_from_file.get_number_of_go_terms("A0A009IHW8x", "CCO") is None

def test_get_number_of_go_terms_cco_pdbch(loaded_pdbch_loader_from_file):
    """Test CCO GO term count for a valid PDB-CH protein."""
    assert loaded_pdbch_loader_from_file.get_number_of_go_terms("11AS-A", "CCO") == 1

def test_get_number_of_go_terms_cco_invalid_pdbch(loaded_pdbch_loader_from_file):
    """Test that None is returned for an invalid protein ID in PDB-CH for CCO."""
    assert loaded_pdbch_loader_from_file.get_number_of_go_terms("A0A009IHW8x", "CCO") is None

def test_get_number_of_go_terms_mfo_cafa5(loaded_cafa5_loader_from_file):
    """Test that MFO GO term count is correctly returned for a valid CAFA5 protein."""
    assert loaded_cafa5_loader_from_file.get_number_of_go_terms("A0A009IHW8", "MFO") == 1

def test_get_number_of_go_terms_mfo_zero_cafa5(loaded_cafa5_loader_from_file):
    """Test that MFO GO term count is zero for a CAFA5 protein with no MFO annotations."""
    assert loaded_cafa5_loader_from_file.get_number_of_go_terms("X6RM59", "MFO") == 0

def test_get_number_of_go_terms_mfo_invalid_cafa5(loaded_cafa5_loader_from_file):
    """Test that None is returned for an invalid protein ID in CAFA5 for MFO."""
    assert loaded_cafa5_loader_from_file.get_number_of_go_terms("A0A009IHW8x", "MFO") is None

def test_get_number_of_go_terms_mfo_pdbch(loaded_pdbch_loader_from_file):
    """Test MFO GO term count for a valid PDB-CH protein."""
    assert loaded_pdbch_loader_from_file.get_number_of_go_terms("11AS-A", "MFO") == 11

def test_get_number_of_go_terms_mfo_invalid_pdbch(loaded_pdbch_loader_from_file):
    """Test that None is returned for an invalid protein ID in PDB-CH for MFO."""
    assert loaded_pdbch_loader_from_file.get_number_of_go_terms("A0A009IHW8x", "MFO") is None

def test_get_number_of_go_terms_invalid_aspect(loaded_cafa5_loader_from_file):
    """Test that passing an invalid GO aspect raises a ValueError."""
    with pytest.raises(ValueError):
        loaded_cafa5_loader_from_file.get_number_of_go_terms("A0A009IHW8", "INVALID")


def test_get_total_ids_pdbch(loaded_pdbch_loader_from_file):
    """
    Tests get_total_ids() returns correct count of protein IDs in PDBCH data.
    """
    assert loaded_pdbch_loader_from_file.get_total_ids() == 1

def test_file_not_found_error():
    """
    Tests that FileNotFoundError is raised when path does not exist.
    """
    with pytest.raises(FileNotFoundError):
        GOAnnotationLoader("cafa5", "nonexistent.tsv")

def test_unsupported_format(sample_cafa5_tsv, caplog):
    """
    Tests that ValueError is raised for unsupported format.
    """
    with pytest.raises(ValueError, match="Unsupported format: 'unsupported'. Supported formats:"):
        GOAnnotationLoader(format="unsupported", path=sample_cafa5_tsv)
    assert "Unsupported format: 'unsupported'. Supported formats: ['cafa5', 'pdbch']" in caplog.text
