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
    """Create pdbch TSV for testing"""
    data = {
        '### PDB-chain': ['11AS-A'],
        'GO-terms (molecular_function)': ['GO:0097367,GO:0042802,GO:0016879,GO:0032559,GO:0016874,GO:0017076,GO:0032555,GO:0005524,GO:0035639,GO:0030554,GO:0032553'],
        'GO-terms (biological_process)': ['GO:0016053,GO:1901607,GO:0006950,GO:0032787,GO:0072330,GO:0044283,GO:0033554,GO:0009066,GO:1901605,GO:0009067,GO:0006974,GO:0019752,GO:0006520,GO:0008652,GO:0043604,GO:0006082,GO:0043436,GO:0043603,GO:0046394,GO:0051716'],
        'GO-terms (cellular_component)': ['GO:0005829']
    }
    df = pd.DataFrame(data)
    file_path = tmp_path / "sample_pdbch.tsv"
    df.to_csv(file_path, index=False, sep='\t')
    return file_path

