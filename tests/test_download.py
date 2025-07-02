import pytest
from pathlib import Path
import pandas as pd
import requests
from unittest.mock import MagicMock, patch, mock_open
from profuse.data.download import (
    download_uniprot_release,
    filter_proteins_by_evidence,
    parse_uniprot_dat_to_dataframe,
    fetch_uniprot,
    fetch_afdb,
    fetch_pdb,
    fetch_go,
    filter_redundant_sequences,
    cdhit_wrapper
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

def test_filter_proteins_by_evidence(tmp_path, sample_dat_file):
    """Test filtering proteins by evidence codes from sample_uniprot.dat"""
    # First output file with EXP and IDA evidence codes
    output_file = tmp_path / "filtered.dat"
    evidence_codes = {"EXP", "IDA"}
    
    filter_proteins_by_evidence(sample_dat_file, output_file, evidence_codes)
    
    # TEST1_HUMAN and TEST2_HUMAN proteins should be in output as they have either EXP or IDA
    # TEST3_HUMAN has no matching go evidence
    filtered_content = output_file.read_text()
    assert "TEST1_HUMAN" in filtered_content
    assert "TEST2_HUMAN" in filtered_content
    assert "TEST3_HUMAN" not in filtered_content
    
    # Test with more restrictive evidence codes (e.g., just search for IDA)
    output_file2 = tmp_path / "filtered2.dat"
    filter_proteins_by_evidence(sample_dat_file, output_file2, {"IDA"})
    filtered_content2 = output_file2.read_text()
    assert "TEST1_HUMAN" not in filtered_content2
    assert "TEST2_HUMAN" in filtered_content2
    assert "TEST3_HUMAN" not in filtered_content

def test_parse_uniprot_dat_to_dataframe(sample_dat_file):
    """Test parsing dat file to DataFrame"""
    df = parse_uniprot_dat_to_dataframe(sample_dat_file)
    print(df)

    assert len(df) == 3
    assert list(df.columns) == ["ID", "AFDB", "PDB", "TAXONOMY", "GO ANNOTATIONS", "EVIDENCE CODES", "SEQUENCE"]
    
    # Check first entry
    assert df.iloc[0]["ID"] == "P12345"
    assert df.iloc[0]["AFDB"] == "P12345"
    assert df.iloc[0]["PDB"] == "1ABC"
    assert "GO:0003674" in df.iloc[0]["GO ANNOTATIONS"]
    assert "GO:0005575" in df.iloc[0]["GO ANNOTATIONS"]
    assert "IEA" in df.iloc[0]["EVIDENCE CODES"]
    assert "EXP" in df.iloc[0]["EVIDENCE CODES"]
    assert df.iloc[0]["SEQUENCE"].startswith("MAAAVLGLWG")
    
    # Check second entry
    assert df.iloc[1]["ID"] == "P67890"
    assert pd.isna(df.iloc[1]["AFDB"])
    assert pd.isna(df.iloc[1]["PDB"])
    assert "GO:0003674" in df.iloc[1]["GO ANNOTATIONS"]
    assert "GO:0005575" in df.iloc[1]["GO ANNOTATIONS"]
    assert "IDA" in df.iloc[1]["EVIDENCE CODES"]
    assert "IEA" in df.iloc[1]["EVIDENCE CODES"]
    assert "EXP" not in df.iloc[1]["EVIDENCE CODES"]
    assert df.iloc[1]["SEQUENCE"].startswith("MKLLLLLLLC")

    # Check third entry
    assert df.iloc[2]["ID"] == "P99999"
    assert pd.isna(df.iloc[2]["AFDB"])
    assert pd.isna(df.iloc[2]["PDB"])
    assert df.iloc[2]["SEQUENCE"].startswith("MGLSDGEWQLV")


@pytest.mark.unit
def test_download_uniprot_release(tmp_path):
    release_date = "2024_01"

    # Mock requests.get
    mock_response = MagicMock()
    mock_response.iter_content = lambda chunk_size: [b'data'] * 3
    mock_response.headers = {"Content-Length": "12"}
    mock_response.raise_for_status = lambda: None

    # Mock tarfile object
    mock_member = MagicMock()
    mock_member.name = "some/path/uniprot_sprot.dat.gz"

    mock_tar = MagicMock()
    mock_tar.getmembers.return_value = [mock_member]

    mock_tarfile_open = MagicMock()
    mock_tarfile_open.__enter__.return_value = mock_tar
    mock_tarfile_open.__exit__.return_value = None

    with patch("requests.get", return_value=mock_response), \
         patch("tarfile.open", return_value=mock_tarfile_open), \
         patch("os.rename"), \
         patch("subprocess.run"), \
         patch("pathlib.Path.unlink"):

        result = download_uniprot_release(release_date, base_path=tmp_path)

        assert isinstance(result, Path)
        assert result.name == f"uniprot_sprot_{release_date}.dat"
        assert result.parent.name == f"uniprot_release_{release_date}"


@pytest.mark.unit
def test_fetch_uniprot_valid(monkeypatch, tmp_path):
    version = "2024_01"
    evidence_codes = ["EXP", "IDA"]

    # Prepare dummy paths and DataFrame
    dummy_dat = tmp_path / "uniprot_sprot_2024_01.dat"
    dummy_csv = tmp_path / "filtered_go_annotations.csv"
    dummy_df = MagicMock()

    # Patch all dependent functions
    monkeypatch.setattr("profuse.data.download.download_uniprot_release", lambda v: dummy_dat)
    monkeypatch.setattr("profuse.data.download.filter_proteins_by_evidence", MagicMock())
    monkeypatch.setattr("profuse.data.download.parse_uniprot_dat_to_dataframe", lambda f: dummy_df)
    dummy_df.to_csv = MagicMock()

    result = fetch_uniprot(version, evidence_codes)

    # Assertions
    dummy_df.to_csv.assert_called_once_with(dummy_csv, index=False)
    assert isinstance(result, Path)
    assert result.name == "filtered_go_annotations.csv"

@pytest.mark.unit
def test_fetch_uniprot_empty_evidence(monkeypatch, tmp_path):
    version = "2024_01"
    evidence_codes = []

    dummy_dat = tmp_path / "uniprot_sprot_2024_01.dat"
    dummy_df = MagicMock()

    monkeypatch.setattr("profuse.data.download.download_uniprot_release", lambda v: dummy_dat)
    monkeypatch.setattr("profuse.data.download.filter_proteins_by_evidence", MagicMock())
    monkeypatch.setattr("profuse.data.download.parse_uniprot_dat_to_dataframe", lambda f: dummy_df)
    dummy_df.to_csv = MagicMock()

    result = fetch_uniprot(version, evidence_codes)

    dummy_df.to_csv.assert_called_once()
    assert result.name == "filtered_go_annotations.csv"

@pytest.mark.unit
def test_fetch_uniprot_download_failure(monkeypatch):
    monkeypatch.setattr("profuse.data.download.download_uniprot_release", lambda v: (_ for _ in ()).throw(Exception("Download failed")))
    
    with pytest.raises(Exception, match="Download failed"):
        fetch_uniprot("bad_version", ["EXP"])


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

@pytest.mark.unit
def test_fetch_afdb_valid_ids(monkeypatch, sample_go_annotations_file, tmp_path):
    """Test fetch_afdb with valid UniProt IDs from sample CSV"""
    mock_pgds = MagicMock()
    monkeypatch.setattr("profuse.data.download.ProteinGraphDataset", mock_pgds)
    out_dir = tmp_path / "afdb_out"
    fetch_afdb(sample_go_annotations_file, out_dir)

    # Check that the mock was called with correct IDs
    mock_pgds.assert_called_once()
    args = mock_pgds.call_args[1]
    assert args["root"] == out_dir
    # Read expected IDs from CSV
    df = pd.read_csv(sample_go_annotations_file)
    expected_ids = df['ID'].dropna().unique().tolist()
    assert sorted(args["uniprot_ids"]) == sorted(expected_ids)

@pytest.mark.unit
def test_fetch_afdb_empty(monkeypatch, tmp_path):
    """Should skip gracefully with an empty CSV"""
    df = pd.DataFrame({"ID": []})
    path = tmp_path / "empty.csv"
    df.to_csv(path, index=False)

    mock_pgds = MagicMock()
    monkeypatch.setattr("profuse.data.download.ProteinGraphDataset", mock_pgds)

    fetch_afdb(path, tmp_path / "afdb_empty")

    # Assert that it was NOT called
    mock_pgds.assert_not_called()

@pytest.mark.unit
def test_fetch_afdb_only_null(monkeypatch, tmp_path):
    """Should skip when all UniProt IDs are null"""
    df = pd.DataFrame({"ID": [None, None, None]})
    path = tmp_path / "nulls.csv"
    df.to_csv(path, index=False)

    mock_pgds = MagicMock()
    monkeypatch.setattr("profuse.data.download.ProteinGraphDataset", mock_pgds)

    fetch_afdb(path, tmp_path / "afdb_nulls")

    mock_pgds.assert_not_called()

@pytest.mark.unit
def test_fetch_pdb_valid(monkeypatch, sample_go_annotations_file, tmp_path):
    mock_pgds = MagicMock()
    monkeypatch.setattr("profuse.data.download.ProteinGraphDataset", mock_pgds)

    output_dir = tmp_path / "pdb_structures"
    fetch_pdb(sample_go_annotations_file, output_dir)

    mock_pgds.assert_called_once()
    args = mock_pgds.call_args[1]
    assert args["root"] == output_dir
    df = pd.read_csv(sample_go_annotations_file)
    expected_pdb_codes = (
    df["PDB"]
    .str.replace(" ", "", regex=True)
    .str.split(";")
    .explode()
    .dropna()
    .loc[lambda x: x != "nan"]  # remove literal "nan"
    .unique()
    .tolist()
    )
    assert sorted(args["pdb_codes"]) == sorted(expected_pdb_codes)

@pytest.mark.unit
def test_fetch_pdb_empty(monkeypatch, tmp_path):
    df = pd.DataFrame({"PDB": []})
    path = tmp_path / "pdb_empty.csv"
    df.to_csv(path, index=False)

    mock_pgds = MagicMock()
    monkeypatch.setattr("profuse.data.download.ProteinGraphDataset", mock_pgds)

    fetch_pdb(path, tmp_path / "pdb_empty_out")
    mock_pgds.assert_not_called()

@pytest.mark.unit
def test_fetch_pdb_only_nulls(monkeypatch, tmp_path):
    df = pd.DataFrame({"PDB": [None, None]})
    path = tmp_path / "pdb_nulls.csv"
    df.to_csv(path, index=False)

    mock_pgds = MagicMock()
    monkeypatch.setattr("profuse.data.download.ProteinGraphDataset", mock_pgds)

    fetch_pdb(path, tmp_path / "pdb_nulls_out")
    mock_pgds.assert_not_called()

@pytest.mark.unit
def test_fetch_go_valid(monkeypatch, tmp_path):
    # Mock response
    mock_response = MagicMock()
    mock_response.iter_content = lambda chunk_size: [b"dummy GO content"]
    mock_response.headers = {"Content-Length": str(len(b"dummy GO content"))}
    mock_response.raise_for_status = lambda: None

    monkeypatch.setattr(requests, "get", lambda url: mock_response)

    # Call function
    version = "2024-11-03"
    result_path = fetch_go(version, base_path=tmp_path)

    # Assertions
    assert result_path.exists()
    assert result_path.read_bytes() == b"dummy GO content"
    assert result_path.name == "go-basic.obo"
    assert f"go_{version}" in str(result_path.parent)


@pytest.mark.unit
def test_fetch_go_invalid_version(monkeypatch):
    # Simulate HTTP 404
    mock_response = MagicMock()
    mock_response.raise_for_status.side_effect = requests.HTTPError("404 Not Found")
    monkeypatch.setattr(requests, "get", lambda url: mock_response)

    with pytest.raises(requests.HTTPError):
        fetch_go("9999-99-99")


@pytest.mark.unit
def test_fetch_go_network_error(monkeypatch):
    # Simulate connection error
    monkeypatch.setattr(requests, "get", lambda url: (_ for _ in ()).throw(requests.ConnectionError("Network down")))

    with pytest.raises(requests.ConnectionError):
        fetch_go("2024-11-03")


@pytest.mark.unit
def test_fetch_go_creates_output_dir(monkeypatch, tmp_path):
    # Mock response
    mock_response = MagicMock()
    mock_response.iter_content = lambda chunk_size: [b"content"]
    mock_response.headers = {"Content-Length": str(len(b"content"))}
    mock_response.raise_for_status = lambda: None

    monkeypatch.setattr(requests, "get", lambda url: mock_response)

    # Directory should not exist beforehand
    version = "2024-11-03"
    out_dir = tmp_path / f"go_{version}"
    assert not out_dir.exists()

    fetch_go(version, base_path=tmp_path)

    assert out_dir.exists()
    assert (out_dir / "go-basic.obo").exists()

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



@pytest.mark.unit
def test_sequences_clustered(sample_sequences_file, tmp_path):
    """Should retain one representative per similar sequence group"""

    def mock_cdhit(ids, seqs, sim_thresh, n_jobs):
        return {
            "1A00A": 0,
            "1A00B": 0,
            "1B00A": 1,
            "1C00A": 1
        }, {
            0: ["1A00A", "1A00B"],
            1: ["1B00A", "1C00A"]
        }

    output_file = tmp_path / "clustered.csv"
    with patch("profuse.data.download.cdhit_wrapper", side_effect=mock_cdhit):
        df = filter_redundant_sequences(sample_sequences_file, output_file, sim_thresh=0.95)

    assert output_file.exists()
    assert len(df) == 2
    assert sorted(df["PDB-CHAIN"]) == ["1A00A", "1B00A"]


@pytest.mark.unit
def test_sequences_unique(sample_sequences_file, tmp_path):
    """Should retain all sequences if no redundancy"""

    def mock_cdhit(ids, seqs, sim_thresh, n_jobs):
        return {id_: i for i, id_ in enumerate(ids)}, {i: [id_] for i, id_ in enumerate(ids)}

    output_file = tmp_path / "unique.csv"
    with patch("profuse.data.download.cdhit_wrapper", side_effect=mock_cdhit):
        df = filter_redundant_sequences(sample_sequences_file, output_file, sim_thresh=0.95)

    assert output_file.exists()
    assert len(df) == 4


@pytest.mark.unit
def test_single_sequence(tmp_path):
    """Should return single-row dataframe if only one sequence is provided"""

    csv_path = tmp_path / "single.csv"
    csv_path.write_text("ID,PDB-CHAIN,PDB-SEQUENCE\nA,1X00A,MKQLTWILFLFGLAGTVTA")

    def mock_cdhit(ids, seqs, sim_thresh, n_jobs):
        return {"1X00A": 0}, {0: ["1X00A"]}

    output_file = tmp_path / "single_out.csv"
    with patch("profuse.data.download.cdhit_wrapper", side_effect=mock_cdhit):
        df = filter_redundant_sequences(csv_path, output_file)

    assert output_file.exists()
    assert len(df) == 1
    assert df.iloc[0]["PDB-CHAIN"] == "1X00A"


@pytest.mark.unit
def test_cdhit_failure(sample_sequences_file, tmp_path):
    """Should raise exception if CD-HIT call fails"""

    def mock_cdhit(ids, seqs, sim_thresh, n_jobs):
        raise RuntimeError("CD-HIT failed")

    output_file = tmp_path / "fail.csv"
    with patch("profuse.data.download.cdhit_wrapper", side_effect=mock_cdhit):
        with pytest.raises(RuntimeError, match="CD-HIT failed"):
            filter_redundant_sequences(sample_sequences_file, output_file)

# valid execution test
@pytest.mark.unit
def test_cdhit_valid_parameters():
    ids = ["1A", "2B"]
    seqs = ["MKQL", "MKQL"]

    mock_clstr_content = """>Cluster 0
0   100aa, >1A... *
1   100aa, >2B... at 99%
"""

    with patch("shutil.which", return_value="/usr/bin/cd-hit"), \
         patch("subprocess.run") as mock_run, \
         patch("builtins.open", mock_open(read_data=mock_clstr_content)), \
         patch("tempfile.TemporaryDirectory") as tmp_dir:

        mock_run.return_value = MagicMock(stdout=b"", stderr=b"")
        tmp_dir.return_value.__enter__.return_value = "/tmp/fake"

        pdb2cluster, cluster2pdb = cdhit_wrapper(ids, seqs, sim_thresh=0.9, n_jobs=1)

        assert pdb2cluster == {"1A": 0, "2B": 0}
        assert cluster2pdb == {0: ["1A", "2B"]}

# invalid parameters
@pytest.mark.unit
def test_cdhit_invalid_threshold_low():
    with pytest.raises(AssertionError, match="Similarity threshold must be in"):
        cdhit_wrapper(["1A"], ["MKQL"], sim_thresh=0.3)

@pytest.mark.unit
def test_cdhit_invalid_threshold_high():
    with pytest.raises(AssertionError, match="Similarity threshold must be in"):
        cdhit_wrapper(["1A"], ["MKQL"], sim_thresh=1.5)

@pytest.mark.unit
def test_cdhit_missing_binary():
    with patch("shutil.which", return_value=None):
        with pytest.raises(AssertionError, match="CD-HIT is not installed"):
            cdhit_wrapper(["1A"], ["MKQL"], sim_thresh=0.95)

# output format check
@pytest.mark.unit
def test_cdhit_return_format():
    ids = ["A", "B"]
    seqs = ["AAAC", "AAAD"]

    mock_clstr = """>Cluster 0
0   100aa, >A... *
>Cluster 1
0   100aa, >B... *
"""

    with patch("shutil.which", return_value="/usr/bin/cd-hit"), \
         patch("subprocess.run") as mock_run, \
         patch("builtins.open", mock_open(read_data=mock_clstr)), \
         patch("tempfile.TemporaryDirectory") as tmp_dir:

        mock_run.return_value = MagicMock(stdout=b"", stderr=b"")
        tmp_dir.return_value.__enter__.return_value = "/tmp/fake"

        pdb2cluster, cluster2pdb = cdhit_wrapper(ids, seqs)

        assert isinstance(pdb2cluster, dict)
        assert isinstance(cluster2pdb, dict)
        assert set(pdb2cluster.keys()) == {"A", "B"}
        assert set(cluster2pdb.keys()) == {0, 1}

