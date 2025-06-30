import pytest
from pathlib import Path
import pandas as pd
from profuse.data.GOAnnotationLoader import GOAnnotationLoader

@pytest.fixture
def loaded_cafa5_loader_from_file(sample_cafa5_tsv):
    """
    Creates and returns a GOAnnotationLoader instance loaded with sample_cafa5_tsv.
    """
    return GOAnnotationLoader(format="cafa5", path=sample_cafa5_tsv)

@pytest.fixture
def loaded_pdbch_loader_from_file(sample_pdbch_tsv):
    """
    Creates and returns a GOAnnotationLoader instance loaded with sample_pdbch_tsv.
    """
    return GOAnnotationLoader(format="pdbch", path=sample_pdbch_tsv)

def test_cafa5_loader(sample_cafa5_tsv):
    """
    Tests GOAnnotationLoader with sample_cafa5_tsv fixture.
    """
    loader = GOAnnotationLoader(format="cafa5", path=sample_cafa5_tsv)

    expected_data = {
        'A0A009IHW8': {'BPO': ['GO:0008152'], 'MFO': ['GO:0016799'], 'CCO': []},
        'X6RM59': {'BPO': [], 'MFO': [], 'CCO': ['GO:0005622']}
    }
    
    assert loader.data == expected_data

def test_pdbch_loader(sample_pdbch_tsv):
    """
    Tests GOAnnotationLoader with sample_pdbch_tsv fixture.
    """
    loader = GOAnnotationLoader(format="pdbch", path=sample_pdbch_tsv)
    
    expected_data = {
        '11AS-A': {
            'MFO': ['GO:0097367', 'GO:0042802', 'GO:0016879', 'GO:0032559', 'GO:0016874', 'GO:0017076', 'GO:0032555', 'GO:0005524', 'GO:0035639', 'GO:0030554', 'GO:0032553'], 
            'BPO': ['GO:0016053', 'GO:1901607', 'GO:0006950', 'GO:0032787', 'GO:0072330', 'GO:0044283', 'GO:0033554', 'GO:0009066', 'GO:1901605', 'GO:0009067', 'GO:0006974', 'GO:0019752', 'GO:0006520', 'GO:0008652', 'GO:0043604', 'GO:0006082', 'GO:0043436', 'GO:0043603', 'GO:0046394', 'GO:0051716'], 
            'CCO': ['GO:0005829']
        }
    }

    assert loader.data == expected_data

def test_get_allterms_cafa5(loaded_cafa5_loader_from_file):
    """
    Tests get_all_terms with sample_cafa5_tsv fixture.
    """
    loader = loaded_cafa5_loader_from_file
    result = loader.get_allterms("A0A009IHW8")
    expected_result = {'BPO': ['GO:0008152'], 'MFO': ['GO:0016799'], 'CCO': []}

    assert result == expected_result

def test_get_allterms_cafa5_false(loaded_cafa5_loader_from_file):
    """
    Tests get_all_terms with sample_cafa5_tsv fixture with non-existent protein ID.
    """
    loader = loaded_cafa5_loader_from_file
    result = loader.get_allterms("A0A009IHWX8")

    assert result == None

def test_get_allterms_pdbch(loaded_pdbch_loader_from_file):
    """
    Tests get_all_terms with sample_pdbch_tsv fixture.
    """
    loader = loaded_pdbch_loader_from_file
    result = loader.get_allterms("11AS-A")
    expected_result = {
            'MFO': ['GO:0097367', 'GO:0042802', 'GO:0016879', 'GO:0032559', 'GO:0016874', 'GO:0017076', 'GO:0032555', 'GO:0005524', 'GO:0035639', 'GO:0030554', 'GO:0032553'], 
            'BPO': ['GO:0016053', 'GO:1901607', 'GO:0006950', 'GO:0032787', 'GO:0072330', 'GO:0044283', 'GO:0033554', 'GO:0009066', 'GO:1901605', 'GO:0009067', 'GO:0006974', 'GO:0019752', 'GO:0006520', 'GO:0008652', 'GO:0043604', 'GO:0006082', 'GO:0043436', 'GO:0043603', 'GO:0046394', 'GO:0051716'], 
            'CCO': ['GO:0005829']
        }

    assert result == expected_result

def test_get_allterms_pdbch_false(loaded_pdbch_loader_from_file):
    """
    Tests get_all_terms with sample_pdbch_tsv fixture with non-existent protein ID.
    """
    loader = loaded_pdbch_loader_from_file
    result = loader.get_allterms("11AS-Ax")

    assert result == None

def test_get_specific_goterms_cafa5(loaded_cafa5_loader_from_file):
    """
    Tests get_specific_goterms with sample_cafa5_tsv fixture.
    """
    loader = loaded_cafa5_loader_from_file
    result = loader.get_specific_goterms("A0A009IHW8", "BPO")
    expected_result = ['GO:0008152']

    assert result == expected_result

def test_get_specific_goterms_cafa5_false(loaded_cafa5_loader_from_file):
    """
    Tests get_specific_goterms with sample_cafa5_tsv fixture with non-existent protein ID.
    """
    loader = loaded_cafa5_loader_from_file
    result = loader.get_specific_goterms("A0A009IHW8x", "BPO")
    expected_result = None

    assert result == expected_result

def test_get_specific_goterms_cafa5_falseaspect(loaded_cafa5_loader_from_file):
    """
    Tests get_specific_goterms with sample_cafa5_tsv fixture with unsupported aspect.
    """
    loader = loaded_cafa5_loader_from_file
    with pytest.raises(ValueError, match="Unsupported aspect: 'BPsO'"):
        result = loader.get_specific_goterms(protein_id="P12345", aspect="BPsO")

def test_get_specific_goterms_pdbch(loaded_pdbch_loader_from_file):
    """
    Tests get_specific_goterms with sample_pdbch_tsv fixture.
    """
    loader = loaded_pdbch_loader_from_file
    result = loader.get_specific_goterms('11AS-A', "BPO")
    expected_result =  ['GO:0016053', 'GO:1901607', 'GO:0006950', 'GO:0032787', 'GO:0072330', 'GO:0044283', 'GO:0033554', 'GO:0009066', 'GO:1901605', 'GO:0009067', 'GO:0006974', 'GO:0019752', 'GO:0006520', 'GO:0008652', 'GO:0043604', 'GO:0006082', 'GO:0043436', 'GO:0043603', 'GO:0046394', 'GO:0051716']

    assert result == expected_result

def test_get_specific_goterms_pdbch_false(loaded_pdbch_loader_from_file):
    """
    Tests get_specific_goterms with sample_pdbch_tsv fixture with non-existent protein ID.
    """
    loader = loaded_pdbch_loader_from_file
    result = loader.get_specific_goterms("A0A009IHW8x", "BPO")
    expected_result = None

    assert result == expected_result

def test_get_specific_goterms_pdbch_falseaspect(loaded_pdbch_loader_from_file):
    """
    Tests get_specific_goterms with sample_pdbch_tsv fixture with unsupported aspect.
    """
    loader = loaded_pdbch_loader_from_file
    with pytest.raises(ValueError, match="Unsupported aspect: 'BPsO'"):
        result = loader.get_specific_goterms(protein_id="P12345", aspect="BPsO")

def test_get_numOf_BPO(loaded_cafa5_loader_from_file):
    """
    Tests get_numOf_BPO with sample_cafa5_tsv fixture.
    """
    loader = loaded_cafa5_loader_from_file
    result = loader.get_numberOf_BPO("A0A009IHW8")

    assert result == 1

def test_get_numOf_BPO_0(loaded_cafa5_loader_from_file):
    """
    Tests get_numOf_BPO with sample_cafa5_tsv fixture with zero return.
    """
    loader = loaded_cafa5_loader_from_file
    result = loader.get_numberOf_BPO("X6RM59")

    assert result == 0

def test_get_numOf_BPO_falseID(loaded_cafa5_loader_from_file):
    """
    Tests get_numOf_BPO with sample_cafa5_tsv fixture with non-existent protein ID.
    """
    loader = loaded_cafa5_loader_from_file
    result = loader.get_numberOf_BPO("A0A009IHW8x")

    assert result == None

def test_get_numOf_BPO_pdbch(loaded_pdbch_loader_from_file):
    """
    Tests get_numOf_BPO with sample_pdbch_tsv fixture.
    """
    loader = loaded_pdbch_loader_from_file
    result = loader.get_numberOf_BPO('11AS-A')

    assert result == 20

def test_get_numOf_BPO_falseID_pdbch(loaded_pdbch_loader_from_file):
    """
    Tests get_numOf_BPO with sample_pdbch_tsv fixture with non-existent protein ID.
    """
    loader = loaded_pdbch_loader_from_file
    result = loader.get_numberOf_BPO("A0A009IHW8x")

    assert result == None

def test_get_numOf_CCO(loaded_cafa5_loader_from_file):
    """
    Tests get_numOf_CCO with sample_cafa5_tsv fixture.
    """
    loader = loaded_cafa5_loader_from_file
    result = loader.get_numberOf_CCO('X6RM59')

    assert result == 1

def test_get_numOf_CCO_0(loaded_cafa5_loader_from_file):
    """
    Tests get_numOf_CCO with sample_cafa5_tsv fixture with zero return.
    """
    loader = loaded_cafa5_loader_from_file
    result = loader.get_numberOf_CCO('A0A009IHW8')

    assert result == 0

def test_get_numOf_CCO_falseID(loaded_cafa5_loader_from_file):
    """
    Tests get_numOf_CCO with sample_cafa5_tsv fixture with non-existent protein ID.
    """
    loader = loaded_cafa5_loader_from_file
    result = loader.get_numberOf_CCO("A0A009IHW8x")

    assert result == None

def test_get_numOf_CCO_pdbch(loaded_pdbch_loader_from_file):
    """
    Tests get_numOf_CCO with sample_pdbch_tsv fixture.
    """
    loader = loaded_pdbch_loader_from_file
    result = loader.get_numberOf_CCO('11AS-A')

    assert result == 1

def test_get_numOf_CCO_falseID_pdbch(loaded_pdbch_loader_from_file):
    """
    Tests get_numOf_CCO with sample_pdbch_tsv fixture with non-existent protein ID.
    """
    loader = loaded_pdbch_loader_from_file
    result = loader.get_numberOf_CCO("A0A009IHW8x")

    assert result == None

def test_get_numOf_MFO(loaded_cafa5_loader_from_file):
    """
    Tests get_numOf_MFO with sample_cafa5_tsv fixture.
    """
    loader = loaded_cafa5_loader_from_file
    result = loader.get_numberOf_MFO('A0A009IHW8')

    assert result == 1

def test_get_numOf_MFO_0(loaded_cafa5_loader_from_file):
    """
    Tests get_numOf_MFO with sample_cafa5_tsv fixture.
    """
    loader = loaded_cafa5_loader_from_file
    result = loader.get_numberOf_MFO('X6RM59')

    assert result == 0

def test_get_numOf_MFO_falseID(loaded_cafa5_loader_from_file):
    """
    Tests get_numOf_MFO with sample_cafa5_tsv fixture with non-existent protein ID.
    """
    loader = loaded_cafa5_loader_from_file
    result = loader.get_numberOf_MFO("A0A009IHW8x")

    assert result == None

def test_get_numOf_MFO_pdbch(loaded_pdbch_loader_from_file):
    """
    Tests get_numOf_MFO with sample_pdbch_tsv fixture.
    """
    loader = loaded_pdbch_loader_from_file
    result = loader.get_numberOf_MFO('11AS-A')

    assert result == 11

def test_get_numOf_MFO_falseID_pdbch(loaded_pdbch_loader_from_file):
    """
    Tests get_numOf_MFO with sample_pdbch_tsv fixture with non-existent protein ID.
    """
    loader = loaded_pdbch_loader_from_file
    result = loader.get_numberOf_MFO("A0A009IHW8x")

    assert result == None

def test_get_totalIDs_pdbch(loaded_pdbch_loader_from_file):
    """
    Tests get_totalIDs with sample_pdbch_tsv fixture with non-existent protein ID.
    """
    loader = loaded_pdbch_loader_from_file
    result = loader.get_total_IDs()

    assert result == 1

# TODO: GET TOTAL IDS
# TODO: BOŞ LİSTEEEELERRRR




def test_file_not_found_error_message1():
    with pytest.raises(FileNotFoundError) as exc_info:
        GOAnnotationLoader("cafa5", "dummy.tsv")

    assert "No such file or directory" in str(exc_info.value)


def test_unsupported_format(sample_cafa5_tsv, caplog):
    with pytest.raises(ValueError, match="Unsupported format: 'unsupported'. Supported formats: \\['cafa5', 'pdbch'\\]"):
        GOAnnotationLoader(format="unsupported", path=sample_cafa5_tsv)
    
    assert "Unsupported format: 'unsupported'. Supported formats: ['cafa5', 'pdbch']" in caplog.text



