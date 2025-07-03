import pytest
import logging
from pathlib import Path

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
