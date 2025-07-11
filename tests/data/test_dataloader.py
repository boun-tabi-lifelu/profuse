import pytest
from pathlib import Path
import pandas as pd
from profuse.data.dataloader import ProteinDataLoader
from profuse.data.dataset import ProteinDataset, ProteinRecord, GOAnnotation


@pytest.fixture
def protein_data_loader_cafa5(sample_cafa5_tsv):
    """
    Fixture that creates and returns a ProteinDataLoader instance
    initialized with sample_cafa5_tsv in CAFA5 format.
    """
    return ProteinDataLoader(format="cafa5", path=sample_cafa5_tsv)

@pytest.fixture
def protein_data_loader_pdbch(sample_pdbch_tsv):
    """
    Fixture that creates and returns a ProteinDataLoader instance
    initialized with sample_pdbch_tsv in PDBCH format.
    """
    return ProteinDataLoader(format="pdbch", path=sample_pdbch_tsv)

# Tests for the new ProteinDataLoader class
def test_protein_data_loader_cafa5_initialization(sample_cafa5_tsv):
    """Test initialization of ProteinDataLoader with CAFA5 data."""
    loader = ProteinDataLoader(format="cafa5", path=sample_cafa5_tsv)
    assert isinstance(loader.dataset, ProteinDataset)
    print(loader.dataset)
    assert len(loader.dataset.records) == 2
    assert "A0A009IHW8" in loader.dataset.records
    assert "X6RM59" in loader.dataset.records

def test_protein_data_loader_pdbch_initialization(sample_pdbch_tsv):
    """Test initialization of ProteinDataLoader with PDBCH data."""
    loader = ProteinDataLoader(format="pdbch", path=sample_pdbch_tsv)
    assert isinstance(loader.dataset, ProteinDataset)
    print(loader.dataset)
    assert len(loader.dataset.records) == 1
    assert "11AS-A" in loader.dataset.records

def test_protein_data_loader_get_protein_record(protein_data_loader_cafa5):
    """Test getting a specific protein record."""
    record = protein_data_loader_cafa5.get_protein_record("A0A009IHW8")
    assert isinstance(record, ProteinRecord)
    assert record.uid == "A0A009IHW8"
    assert len(record.go_annotations) == 2

def test_protein_data_loader_get_protein_record_not_found(protein_data_loader_cafa5):
    """Test getting a protein record that doesn't exist."""
    record = protein_data_loader_cafa5.get_protein_record("NONEXISTENT")
    assert record is None

def test_protein_data_loader_get_go_terms(protein_data_loader_cafa5):
    """Test getting GO terms for a specific protein."""
    terms = protein_data_loader_cafa5.get_go_terms("A0A009IHW8")
    assert len(terms) == 2
    assert "GO:0008152" in terms
    assert "GO:0016799" in terms

def test_protein_data_loader_get_go_terms_by_aspect(protein_data_loader_cafa5):
    """Test getting GO terms filtered by aspect."""
    bpo_terms = protein_data_loader_cafa5.get_go_terms("A0A009IHW8", "BPO")
    assert bpo_terms == ["GO:0008152"]
    
    mfo_terms = protein_data_loader_cafa5.get_go_terms("A0A009IHW8", "MFO")
    assert mfo_terms == ["GO:0016799"]
    
    cco_terms = protein_data_loader_cafa5.get_go_terms("A0A009IHW8", "CCO")
    assert cco_terms == []

def test_protein_data_loader_get_go_terms_invalid_aspect(protein_data_loader_cafa5):
    """Test getting GO terms with invalid aspect raises ValueError."""
    with pytest.raises(ValueError, match="Unsupported aspect: 'INVALID'"):
        protein_data_loader_cafa5.get_go_terms("A0A009IHW8", "INVALID")

def test_protein_data_loader_get_all_go_terms(protein_data_loader_cafa5):
    """Test getting all GO terms organized by aspect."""
    all_terms = protein_data_loader_cafa5.get_all_go_terms("A0A009IHW8")
    assert all_terms["BPO"] == ["GO:0008152"]
    assert all_terms["MFO"] == ["GO:0016799"]
    assert all_terms["CCO"] == []

def test_protein_data_loader_get_all_go_terms_not_found(protein_data_loader_cafa5):
    """Test getting all GO terms for non-existent protein."""
    all_terms = protein_data_loader_cafa5.get_all_go_terms("NONEXISTENT")
    assert all_terms == None

def test_protein_data_loader_get_annotations(protein_data_loader_cafa5):
    """Test getting all annotations."""
    annotations = protein_data_loader_cafa5.get_annotations()
    assert isinstance(annotations, dict)
    assert "A0A009IHW8" in annotations
    assert len(annotations["A0A009IHW8"]) == 2

def test_protein_data_loader_get_annotations_by_aspect(protein_data_loader_cafa5):
    """Test getting annotations filtered by aspect."""
    bpo_annotations = protein_data_loader_cafa5.get_annotations("BPO")
    assert "A0A009IHW8" in bpo_annotations
    assert bpo_annotations["A0A009IHW8"] == ["GO:0008152"]

def test_protein_data_loader_get_protein_ids(protein_data_loader_cafa5):
    """Test getting all protein IDs."""
    protein_ids = protein_data_loader_cafa5.get_protein_ids()
    assert isinstance(protein_ids, list)
    assert len(protein_ids) == 2
    assert "A0A009IHW8" in protein_ids
    assert "X6RM59" in protein_ids

def test_protein_data_loader_get_total_proteins(protein_data_loader_cafa5):
    """Test getting total number of proteins."""
    total = protein_data_loader_cafa5.get_total_proteins()
    assert total == 2

def test_protein_data_loader_get_go_term_count(protein_data_loader_cafa5):
    """Test getting GO term count."""
    count = protein_data_loader_cafa5.get_number_of_go_terms("A0A009IHW8")
    assert count == 2
    
    bpo_count = protein_data_loader_cafa5.get_number_of_go_terms("A0A009IHW8", "BPO")
    assert bpo_count == 1

def test_protein_data_loader_filter_by_aspect(protein_data_loader_cafa5):
    """Test filtering dataset by aspect."""
    bpo_loader = protein_data_loader_cafa5.filter_by_aspect("BPO")
    assert isinstance(bpo_loader, ProteinDataLoader)
    assert bpo_loader.get_total_proteins() == 1
    assert "A0A009IHW8" in bpo_loader.get_protein_ids()
    assert "X6RM59" not in bpo_loader.get_protein_ids()

def test_protein_data_loader_save(tmp_path, protein_data_loader_cafa5):
    """Test saving dataset to file."""
    output_path = tmp_path / "test_output.tsv"
    protein_data_loader_cafa5.save(output_path, "cafa5")
    assert output_path.exists()
    
    # Verify the saved file can be loaded back
    new_loader = ProteinDataLoader("cafa5", output_path)
    assert new_loader.get_total_proteins() == 2

def test_protein_data_loader_save_different_format(tmp_path, protein_data_loader_cafa5):
    """Test saving dataset in different format."""
    output_path = tmp_path / "test_output_pdbch.tsv"
    protein_data_loader_cafa5.save(output_path, "pdbch")
    assert output_path.exists()
    
    # Verify the saved file can be loaded back
    new_loader = ProteinDataLoader("pdbch", output_path)
    assert new_loader.get_total_proteins() == 2

def test_protein_data_loader_save_invalid_format(tmp_path, protein_data_loader_cafa5):
    """Test saving with invalid format raises error."""
    output_path = tmp_path / "test_output.tsv"
    with pytest.raises(ValueError, match="Unsupported save format: 'invalid'"):
        protein_data_loader_cafa5.save(output_path, "invalid")

def test_protein_data_loader_file_not_found():
    """Test that FileNotFoundError is raised when path does not exist."""
    with pytest.raises(FileNotFoundError):
        ProteinDataLoader("cafa5", "nonexistent.tsv")

def test_protein_data_loader_unsupported_format(sample_cafa5_tsv):
    """Test that ValueError is raised for unsupported format."""
    with pytest.raises(ValueError, match="Unsupported format: 'unsupported'"):
        ProteinDataLoader(format="unsupported", path=sample_cafa5_tsv)

def test_get_all_terms_cafa5(protein_data_loader_cafa5):
    """
    Tests get_all_terms() with valid protein ID in CAFA5 data.
    """
    result = protein_data_loader_cafa5.get_all_go_terms("A0A009IHW8")
    expected = {'BPO': ['GO:0008152'], 'MFO': ['GO:0016799'], 'CCO': []}
    assert result == expected
      
def test_get_all_terms_cafa5_invalid(protein_data_loader_cafa5):
    """
    Tests get_all_terms() with invalid protein ID in CAFA5 data.
    """
    result = protein_data_loader_cafa5.get_all_go_terms("A0A009IHWX8")
    assert result is None

def test_get_all_terms_pdbch(protein_data_loader_pdbch):
    """
    Tests get_all_terms() with valid protein ID in PDBCH data.
    """
    result = protein_data_loader_pdbch.get_all_go_terms("11AS-A")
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

def test_get_all_terms_pdbch_invalid(protein_data_loader_pdbch):
    """
    Tests get_all_terms() with invalid protein ID in PDBCH data.
    """
    result = protein_data_loader_pdbch.get_all_go_terms("11AS-Ax")
    assert result is None

def test_get_specific_go_terms_cafa5(protein_data_loader_cafa5):
    """
    Tests get_specific_go_terms() with valid protein ID and aspect in CAFA5 data.
    """
    result = protein_data_loader_cafa5.get_go_terms("A0A009IHW8", "BPO")
    assert result == ['GO:0008152']

def test_get_specific_go_terms_cafa5_invalid_id(protein_data_loader_cafa5):
    """
    Tests get_specific_go_terms() with invalid protein ID in CAFA5 data.
    """
    result = protein_data_loader_cafa5.get_go_terms("A0A009IHW8x", "BPO")
    assert result == []

def test_get_specific_go_terms_cafa5_invalid_aspect(protein_data_loader_cafa5):
    """
    Tests get_specific_go_terms() with unsupported aspect in CAFA5 data.
    """
    with pytest.raises(ValueError, match="Unsupported aspect: 'BPsO'"):
        protein_data_loader_cafa5.get_go_terms("P12345", "BPsO")

def test_get_specific_go_terms_pdbch(protein_data_loader_pdbch):
    """
    Tests get_specific_go_terms() with valid protein ID and aspect in PDBCH data.
    """
    result = protein_data_loader_pdbch.get_go_terms("11AS-A", "BPO")
    assert result == [
        'GO:0016053', 'GO:1901607', 'GO:0006950', 'GO:0032787',
        'GO:0072330', 'GO:0044283', 'GO:0033554', 'GO:0009066',
        'GO:1901605', 'GO:0009067', 'GO:0006974', 'GO:0019752',
        'GO:0006520', 'GO:0008652', 'GO:0043604', 'GO:0006082',
        'GO:0043436', 'GO:0043603', 'GO:0046394', 'GO:0051716'
    ]

def test_get_specific_go_terms_pdbch_invalid_id(protein_data_loader_pdbch):
    """
    Tests get_specific_go_terms() with invalid protein ID in PDBCH data.
    """
    result = protein_data_loader_pdbch.get_go_terms("A0A009IHW8x", "BPO")
    assert result == []

def test_get_specific_go_terms_pdbch_invalid_aspect(protein_data_loader_pdbch):
    """
    Tests get_specific_go_terms() with unsupported aspect in PDBCH data.
    """
    with pytest.raises(ValueError, match="Unsupported aspect: 'BPsO'"):
        protein_data_loader_pdbch.get_go_terms("P12345", "BPsO")

def test_get_number_of_go_terms_bpo_cafa5(protein_data_loader_cafa5):
    """Test that BPO GO term count is correctly returned for a valid CAFA5 protein."""
    assert protein_data_loader_cafa5.get_number_of_go_terms("A0A009IHW8", "BPO") == 1

def test_get_number_of_go_terms_bpo_zero_cafa5(protein_data_loader_cafa5):
    """Test that BPO GO term count is zero for a CAFA5 protein with no BPO annotations."""
    assert protein_data_loader_cafa5.get_number_of_go_terms("X6RM59", "BPO") == 0

def test_get_number_of_go_terms_bpo_invalid_cafa5(protein_data_loader_cafa5):
    """Test that None is returned for an invalid protein ID in CAFA5 for BPO."""
    assert protein_data_loader_cafa5.get_number_of_go_terms("A0A009IHW8x", "BPO") is None

def test_get_number_of_go_terms_bpo_pdbch(protein_data_loader_pdbch):
    """Test BPO GO term count for a valid PDB-CH protein."""
    assert protein_data_loader_pdbch.get_number_of_go_terms("11AS-A", "BPO") == 20

def test_get_number_of_go_terms_bpo_invalid_pdbch(protein_data_loader_pdbch):
    """Test that None is returned for an invalid protein ID in PDB-CH for BPO."""
    assert protein_data_loader_pdbch.get_number_of_go_terms("A0A009IHW8x", "BPO") is None

def test_get_number_of_go_terms_cco_cafa5(protein_data_loader_cafa5):
    """Test that CCO GO term count is correctly returned for a valid CAFA5 protein."""
    assert protein_data_loader_cafa5.get_number_of_go_terms("X6RM59", "CCO") == 1

def test_get_number_of_go_terms_cco_zero_cafa5(protein_data_loader_cafa5):
    """Test that CCO GO term count is zero for a CAFA5 protein with no CCO annotations."""
    assert protein_data_loader_cafa5.get_number_of_go_terms("A0A009IHW8", "CCO") == 0

def test_get_number_of_go_terms_cco_invalid_cafa5(protein_data_loader_cafa5):
    """Test that None is returned for an invalid protein ID in CAFA5 for CCO."""
    assert protein_data_loader_cafa5.get_number_of_go_terms("A0A009IHW8x", "CCO") is None

def test_get_number_of_go_terms_cco_pdbch(protein_data_loader_pdbch):
    """Test CCO GO term count for a valid PDB-CH protein."""
    assert protein_data_loader_pdbch.get_number_of_go_terms("11AS-A", "CCO") == 1

def test_get_number_of_go_terms_cco_invalid_pdbch(protein_data_loader_pdbch):
    """Test that None is returned for an invalid protein ID in PDB-CH for CCO."""
    assert protein_data_loader_pdbch.get_number_of_go_terms("A0A009IHW8x", "CCO") is None

def test_get_number_of_go_terms_mfo_cafa5(protein_data_loader_cafa5):
    """Test that MFO GO term count is correctly returned for a valid CAFA5 protein."""
    assert protein_data_loader_cafa5.get_number_of_go_terms("A0A009IHW8", "MFO") == 1

def test_get_number_of_go_terms_mfo_zero_cafa5(protein_data_loader_cafa5):
    """Test that MFO GO term count is zero for a CAFA5 protein with no MFO annotations."""
    assert protein_data_loader_cafa5.get_number_of_go_terms("X6RM59", "MFO") == 0

def test_get_number_of_go_terms_mfo_invalid_cafa5(protein_data_loader_cafa5):
    """Test that None is returned for an invalid protein ID in CAFA5 for MFO."""
    assert protein_data_loader_cafa5.get_number_of_go_terms("A0A009IHW8x", "MFO") is None

def test_get_number_of_go_terms_mfo_pdbch(protein_data_loader_pdbch):
    """Test MFO GO term count for a valid PDB-CH protein."""
    assert protein_data_loader_pdbch.get_number_of_go_terms("11AS-A", "MFO") == 11

def test_get_number_of_go_terms_mfo_invalid_pdbch(protein_data_loader_pdbch):
    """Test that None is returned for an invalid protein ID in PDB-CH for MFO."""
    assert protein_data_loader_pdbch.get_number_of_go_terms("A0A009IHW8x", "MFO") is None

def test_get_number_of_go_terms_invalid_aspect(protein_data_loader_cafa5):
    """Test that passing an invalid GO aspect raises a ValueError."""
    with pytest.raises(ValueError):
        protein_data_loader_cafa5.get_number_of_go_terms("A0A009IHW8", "INVALID")

def test_get_total_ids_pdbch(protein_data_loader_pdbch):
    """
    Tests get_total_ids() returns correct count of protein IDs in PDBCH data.
    """
    assert protein_data_loader_pdbch.get_total_proteins() == 1
