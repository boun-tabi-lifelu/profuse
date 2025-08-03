import pytest
import logging
from pathlib import Path
import pandas as pd

@pytest.fixture(autouse=True)
def setup_logging():
    """Configure logging for tests"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    ) 

@pytest.fixture
def sample_dat_content():
    """Returns the contents of the static sample_uniprot.dat file"""
    file_path = Path(__file__).parent / "test_data" / "sample_uniprot.dat"
    return file_path.read_text()

@pytest.fixture
def sample_dat_file(tmp_path, sample_dat_content):
    """Creates a temporary .dat file with test content from sample_uniprot.dat"""
    dat_file = tmp_path / "test_uniprot.dat"
    dat_file.write_text(sample_dat_content)
    return dat_file

@pytest.fixture
def sample_go_annotations_content():
    """Returns the contents of the static sample_go_annotations.csv file"""
    file_path = Path(__file__).parent / "test_data" / "sample_go_annotations.csv"
    return file_path.read_text()

@pytest.fixture
def sample_go_annotations_file(tmp_path, sample_go_annotations_content):
    """Creates a temporary .csv file with test content from sample_go_annotations.csv"""
    csv_file = tmp_path / "sample_go_annotations.csv"
    csv_file.write_text(sample_go_annotations_content)
    return csv_file

@pytest.fixture
def sample_sequences_content():
    """Returns the contents of the static sample_sequences.csv file"""
    file_path = Path(__file__).parent / "test_data" / "sample_sequences.csv"
    return file_path.read_text()

@pytest.fixture
def sample_sequences_file(tmp_path, sample_sequences_content):
    """Creates a temporary .csv file with test content from sample_sequences.csv"""
    csv_file = tmp_path / "sample_sequences.csv"
    csv_file.write_text(sample_sequences_content)
    return csv_file

@pytest.fixture
def sample_obo_content():
    """Raw text of sample_go_terms.obo shipped in tests/test_data/"""
    return (Path(__file__).parent / "test_data" / "sample_go_terms.obo").read_text()


@pytest.fixture
def sample_obo_file(tmp_path, sample_obo_content):
    """Write a temporary copy of the sample OBO file for safe editing."""
    obo = tmp_path / "sample_go_terms.obo"
    obo.write_text(sample_obo_content)
    return obo

@pytest.fixture
def sample_cafa5_tsv(tmp_path):
    """Create cafa5 TSV for testing"""
    data = {
        'EntryID': ['A0A009IHW8', 'A0A009IHW8', 'X6RM59'],
        'term': ['GO:0008152', 'GO:0016799', 'GO:0005622'],
        'aspect': ['BPO', 'MFO', 'CCO']
    }
    df = pd.DataFrame(data)
    file_path = tmp_path / "sample_cafa5.tsv"
    df.to_csv(file_path, index=False, sep='\t')
    return file_path

@pytest.fixture
def sample_pdbch_tsv(tmp_path):

    """Create pdbch TSV for testing with proper header structure"""
    file_path = tmp_path / "sample_pdbch.tsv"
    
    with open(file_path, "w") as f:
        # Write GO-terms headers
        f.write("### GO-terms (molecular_function)\n")
        f.write("GO:0097367\tGO:0042802\tGO:0016879\tGO:0032559\tGO:0016874\tGO:0017076\tGO:0032555\tGO:0005524\tGO:0035639\tGO:0030554\tGO:0032553\n")
        
        f.write("### GO-names (molecular_function)\n")
        f.write("molecular_function\tmolecular_function\tmolecular_function\tmolecular_function\tmolecular_function\tmolecular_function\tmolecular_function\tmolecular_function\tmolecular_function\tmolecular_function\tmolecular_function\n")
        
        f.write("### GO-terms (biological_process)\n")
        f.write("GO:0016053\tGO:1901607\tGO:0006950\tGO:0032787\tGO:0072330\tGO:0044283\tGO:0033554\tGO:0009066\tGO:1901605\tGO:0009067\tGO:0006974\tGO:0019752\tGO:0006520\tGO:0008652\tGO:0043604\tGO:0006082\tGO:0043436\tGO:0043603\tGO:0046394\tGO:0051716\n")
        
        f.write("### GO-names (biological_process)\n")
        f.write("biological_process\tbiological_process\tbiological_process\tbiological_process\tbiological_process\tbiological_process\tbiological_process\tbiological_process\tbiological_process\tbiological_process\tbiological_process\tbiological_process\tbiological_process\tbiological_process\tbiological_process\tbiological_process\tbiological_process\tbiological_process\tbiological_process\tbiological_process\n")
        
        f.write("### GO-terms (cellular_component)\n")
        f.write("GO:0005829\n")
        
        f.write("### GO-names (cellular_component)\n")
        f.write("cellular_component\n")
        
        # Write data header
        f.write("### PDB-chain\tGO-terms (molecular_function)\tGO-terms (biological_process)\tGO-terms (cellular_component)\n")
        
        # Write protein data
        f.write("11AS-A\tGO:0097367,GO:0042802,GO:0016879,GO:0032559,GO:0016874,GO:0017076,GO:0032555,GO:0005524,GO:0035639,GO:0030554,GO:0032553\tGO:0016053,GO:1901607,GO:0006950,GO:0032787,GO:0072330,GO:0044283,GO:0033554,GO:0009066,GO:1901605,GO:0009067,GO:0006974,GO:0019752,GO:0006520,GO:0008652,GO:0043604,GO:0006082,GO:0043436,GO:0043603,GO:0046394,GO:0051716\tGO:0005829\n")
    
    return file_path

@pytest.fixture
def sample_ground_truth(tmp_path):
    """Fixture providing a sample ground truth file for CAFA evaluation tests."""
    import pandas as pd
    data = {
        'Protein': ['P12345', 'Q67890'],
        'GO': ['GO:0008150', 'GO:0003674']
    }
    df = pd.DataFrame(data)
    file_path = tmp_path / "sample_ground_truth.tsv"
    df.to_csv(file_path, sep='\t', index=False)
    return file_path

@pytest.fixture
def temp_ground_truth_file(tmp_path):
    """Create a temporary ground truth file."""
    sample_ground_truth = pd.DataFrame({
        'protein_id': ['P00533', 'P00533', 'A0A009IHW8'],
        'go_term_id': ['GO:0003674', 'GO:0008150', 'GO:0005622']
    })
    gt_file = tmp_path / "ground_truth.csv"
    sample_ground_truth.to_csv(gt_file, index=False)
    return gt_file