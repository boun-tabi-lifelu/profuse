import pytest
import logging
import pandas as pd

@pytest.fixture(autouse=True)
def setup_logging():
    """Configure logging for tests"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    ) 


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

