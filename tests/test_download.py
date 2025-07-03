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
    cdhit_wrapper,
    extract_pdb_chain_sequences,
    create_final_df,
    extract_go_terms
)

@pytest.mark.unit
def test_filter_proteins_by_evidence(tmp_path, sample_dat_file):
    """Tests filter_proteins_by_evidence keeps only protein entries whose GO evidence codes match the supplied set."""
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
    assert "TEST3_HUMAN" not in filtered_content2

@pytest.mark.unit
def test_parse_uniprot_dat_to_dataframe(sample_dat_file):
    """Tests the .dat parser returns the correct shape, column order and content."""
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
    """Test download_uniprot_release without real network traffic or file extraction"""
    release_date = "2024_01"
    tar_file_name = f"uniprot_sprot-only{release_date}.tar.gz"
    dat_file_name = "uniprot_sprot.dat.gz"
    renamed_dat_file_name = f"uniprot_sprot_{release_date}.dat.gz"
    extracted_dat_file_name = f"uniprot_sprot_{release_date}.dat"

    # Construct expected paths
    release_dir = tmp_path / f"uniprot_release_{release_date}"
    expected_path = release_dir / extracted_dat_file_name

    # --- Mock requests.get ---
    mock_response = MagicMock()
    mock_response.iter_content = lambda chunk_size: [b'data'] * 3
    mock_response.headers = {"Content-Length": "12"}
    mock_response.raise_for_status = lambda: None

    # --- Mock tarfile ---
    mock_member = MagicMock()
    mock_member.name = f"some/path/{dat_file_name}"

    mock_tar = MagicMock()
    mock_tar.getmembers.return_value = [mock_member]

    mock_tarfile_open = MagicMock()
    mock_tarfile_open.__enter__.return_value = mock_tar
    mock_tarfile_open.__exit__.return_value = None

    with patch("requests.get", return_value=mock_response), \
         patch("tarfile.open", return_value=mock_tarfile_open), \
         patch("os.rename"), \
         patch("subprocess.run"), \
         patch("pathlib.Path.unlink"), \
         patch("profuse.data.download.decompress_gz_file", return_value=expected_path):

        result = download_uniprot_release(release_date, base_path=tmp_path)

        assert isinstance(result, Path)
        assert result.name == extracted_dat_file_name
        assert result.parent.name == f"uniprot_release_{release_date}"

@pytest.mark.unit
def test_fetch_uniprot_valid(monkeypatch, tmp_path):
    """Tests the composite fetch_uniprot helper under normal(valid) call"""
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
    """Tests the composite fetch_uniprot helper under call with empty evidence list"""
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
    """Tests the composite fetch_uniprot helper under call with download failure"""
    monkeypatch.setattr("profuse.data.download.download_uniprot_release", lambda v: (_ for _ in ()).throw(Exception("Download failed")))
    
    with pytest.raises(Exception, match="Download failed"):
        fetch_uniprot("bad_version", ["EXP"])

@pytest.mark.unit
def test_fetch_afdb_valid_ids(monkeypatch, sample_go_annotations_file, tmp_path):
    """Tests fetch_afdb with valid UniProt IDs from sample CSV"""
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
    """Tests fetch_afdb with empty UniProt IDs"""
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
    """Tests fetch_afdb with null-only UniProt IDs"""
    df = pd.DataFrame({"ID": [None, None, None]})
    path = tmp_path / "nulls.csv"
    df.to_csv(path, index=False)

    mock_pgds = MagicMock()
    monkeypatch.setattr("profuse.data.download.ProteinGraphDataset", mock_pgds)

    fetch_afdb(path, tmp_path / "afdb_nulls")

    mock_pgds.assert_not_called()

@pytest.mark.unit
def test_fetch_pdb_valid(monkeypatch, sample_go_annotations_file, tmp_path):
    """Tests fetch_pdb() passes the expected PDB-code list to ProteinGraphDataset."""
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
    """Tests fetch_pdb() passes the CSV with no PDB column values."""
    df = pd.DataFrame({"PDB": []})
    path = tmp_path / "pdb_empty.csv"
    df.to_csv(path, index=False)

    mock_pgds = MagicMock()
    monkeypatch.setattr("profuse.data.download.ProteinGraphDataset", mock_pgds)

    fetch_pdb(path, tmp_path / "pdb_empty_out")
    mock_pgds.assert_not_called()

@pytest.mark.unit
def test_fetch_pdb_only_nulls(monkeypatch, tmp_path):
    """Tests fetch_pdb() passes the CSV with NaN/None; verify call is skipped."""
    df = pd.DataFrame({"PDB": [None, None]})
    path = tmp_path / "pdb_nulls.csv"
    df.to_csv(path, index=False)

    mock_pgds = MagicMock()
    monkeypatch.setattr("profuse.data.download.ProteinGraphDataset", mock_pgds)

    fetch_pdb(path, tmp_path / "pdb_nulls_out")
    mock_pgds.assert_not_called()

@pytest.mark.unit
def test_fetch_go_valid(monkeypatch, tmp_path):
    """Tests fetch_go helper on a successful download and file write."""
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
    """Tests fetch_go helper propagates HTTP-error for an invalid release."""
    # Simulate HTTP 404
    mock_response = MagicMock()
    mock_response.raise_for_status.side_effect = requests.HTTPError("404 Not Found")
    monkeypatch.setattr(requests, "get", lambda url: mock_response)

    with pytest.raises(requests.HTTPError):
        fetch_go("9999-99-99")


@pytest.mark.unit
def test_fetch_go_network_error(monkeypatch):
    """Tests fetch_go helper propagates ConnectionError when network fails."""
    # Simulate connection error
    monkeypatch.setattr(requests, "get", lambda url: (_ for _ in ()).throw(requests.ConnectionError("Network down")))

    with pytest.raises(requests.ConnectionError):
        fetch_go("2024-11-03")


@pytest.mark.unit
def test_fetch_go_creates_output_dir(monkeypatch, tmp_path):
    """Tests fetch_go helper auto-creates the release output directory."""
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

@pytest.mark.unit
def test_sequences_clustered(sample_sequences_file, tmp_path):
    """Tests filter_redundant_sequences keeps one entry per mock cluster."""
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
    """Tests filter_redundant_sequences keeps all rows when no clustering."""
    def mock_cdhit(ids, seqs, sim_thresh, n_jobs):
        return {id_: i for i, id_ in enumerate(ids)}, {i: [id_] for i, id_ in enumerate(ids)}

    output_file = tmp_path / "unique.csv"
    with patch("profuse.data.download.cdhit_wrapper", side_effect=mock_cdhit):
        df = filter_redundant_sequences(sample_sequences_file, output_file, sim_thresh=0.95)

    assert output_file.exists()
    assert len(df) == 4


@pytest.mark.unit
def test_single_sequence(tmp_path):
    """Tests filter_redundant_sequences handles a single-sequence edge case."""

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
    """Tests filter_redundant_sequences surfaces RuntimeError from CD-HIT."""

    def mock_cdhit(ids, seqs, sim_thresh, n_jobs):
        raise RuntimeError("CD-HIT failed")

    output_file = tmp_path / "fail.csv"
    with patch("profuse.data.download.cdhit_wrapper", side_effect=mock_cdhit):
        with pytest.raises(RuntimeError, match="CD-HIT failed"):
            filter_redundant_sequences(sample_sequences_file, output_file)

# valid execution test
@pytest.mark.unit
def test_cdhit_valid_parameters():
    """Tests cdhit_wrapper correctly parses a minimal .clstr into mappings."""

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
    """Tests cdhit_wrapper rejects similarity threshold below allowed range."""

    with pytest.raises(AssertionError, match="Similarity threshold must be in"):
        cdhit_wrapper(["1A"], ["MKQL"], sim_thresh=0.3)

@pytest.mark.unit
def test_cdhit_invalid_threshold_high():
    """Tests cdhit_wrapper rejects similarity threshold above allowed range."""

    with pytest.raises(AssertionError, match="Similarity threshold must be in"):
        cdhit_wrapper(["1A"], ["MKQL"], sim_thresh=1.5)

@pytest.mark.unit
def test_cdhit_missing_binary():
    """Tests cdhit_wrapper raises when cd-hit binary is missing from PATH."""

    with patch("shutil.which", return_value=None):
        with pytest.raises(AssertionError, match="CD-HIT is not installed"):
            cdhit_wrapper(["1A"], ["MKQL"], sim_thresh=0.95)

# output format check
@pytest.mark.unit
def test_cdhit_return_format():
    """Tests cdhit_wrapper returns proper dict types for ID/cluster mappings."""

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

@pytest.mark.unit
def test_extract_pdb_chain_sequences_valid(tmp_path):
    """Tests extract_pdb_chain_sequences writes one row for a valid DR PDB block."""

    dat_content = """ID   TEST1_HUMAN             Reviewed;         123 AA.
AC   P12345; Q67890;
DR   PDB; 1ABC; X-ray; 2.00 A; A=1-123.
SQ   SEQUENCE   123 AA;
     MAAAVLGLWG LLALLGPHAA GLAQPAMAQD LKLLRSQLQQ AGKGFVGRVS LFACHRRGGY
     AAAAAAAAAA AAAAAAAAAA AAAAAAAAAA
//
"""
    file = tmp_path / "sample.dat"
    file.write_text(dat_content)

    output = extract_pdb_chain_sequences(file)
    df = pd.read_csv(output)

    assert len(df) == 1
    assert df.columns.tolist() == ["ID", "PDB-CHAIN", "PDB-SEQUENCE"]
    assert df.iloc[0]["ID"] == "P12345"
    assert df.iloc[0]["PDB-CHAIN"] == "1ABC-A"
    assert df.iloc[0]["PDB-SEQUENCE"].startswith("MAAAVLGLWG")
    assert len(df.iloc[0]["PDB-SEQUENCE"]) == 90

@pytest.mark.unit
def test_extract_pdb_chain_sequences_no_pdb(tmp_path):
    """Tests extract_pdb_chain_sequences returns empty DataFrame when no PDB lines."""

    dat_content = """ID   TEST2_HUMAN             Reviewed;         456 AA.
AC   P67890;
SQ   SEQUENCE   456 AA;
     MKLLLLLLLC LLLLLLLVLS LLLLQLQQQS GQVLESTPPQ KLQVSWEKLQ QLKPFKYLSI
     BBBBBBBBBB BBBBBBBBBB BBBBBBBBBB
//
"""
    file = tmp_path / "no_pdb.dat"
    file.write_text(dat_content)

    output = extract_pdb_chain_sequences(file)
    df = pd.read_csv(output)

    assert df.empty

@pytest.mark.unit
def test_extract_pdb_chain_sequences_malformed_pdb_line(tmp_path):
    """Tests extract_pdb_chain_sequences ignores malformed DR PDB lines."""

    dat_content = """ID   TEST3_HUMAN             Reviewed;         300 AA.
AC   P99999;
DR   PDB; BAD; FORMAT; ONLY
SQ   SEQUENCE   300 AA;
     MGLSDGEWQL VLNVWGKVEA DIPGHGQEVL IRLFKGHPET LEKFDKFKHL KSEDEMKASE
     DLKKHGATVL TALGGILKKK GHHEAELKPL AQSHATKHKI PVKYLEFISE AIIHVLHSRH
     PPPPPPPPPP PPPPPPPPPP PPPPPPPPPP
//
"""
    file = tmp_path / "malformed.dat"
    file.write_text(dat_content)

    output = extract_pdb_chain_sequences(file)
    df = pd.read_csv(output)

    assert df.empty

@pytest.mark.unit
def test_create_final_df_valid(tmp_path):
    """Tests create_final_df merges GO and PDB CSVs into the 7-column final file."""

    go = tmp_path / "go.csv"
    pdb = tmp_path / "pdb.csv"
    out = tmp_path / "merged.csv"

    # minimal but valid GO-annotation file
    pd.DataFrame({
        "ID": ["P12345", "P67890"],
        "AFDB": ["P12345", "P67890"],
        "TAXONOMY": ["9606", "9606"],
        "GO ANNOTATIONS": ["GO:0001", "GO:0002"],
        "EVIDENCE CODES": ["EXP", "IDA"]
    }).to_csv(go, index=False)

    # PDB-chain file (only one overlapping ID to show filtering)
    pd.DataFrame({
        "ID": ["P12345"],
        "PDB-CHAIN": ["1ABC-A"],
        "PDB-SEQUENCE": ["MAAAVLGLWG"]
    }).to_csv(pdb, index=False)

    # run & verify
    create_final_df(go, pdb, out)
    df = pd.read_csv(out)

    assert df.shape == (1, 7)             # one merged row, 7 columns
    assert df.loc[0, "ID"] == "P12345"
    assert list(df.columns) == [
        "ID", "AFDB", "PDB-CHAIN", "TAXONOMY",
        "GO ANNOTATIONS", "EVIDENCE CODES", "PDB-SEQUENCE"
    ]

# Mismatched column names should raise KeyError
@pytest.mark.unit
def test_create_final_df_bad_columns(tmp_path):
    """Tests create_final_df raises KeyError when required GO columns are missing."""

    go = tmp_path / "go_bad.csv"
    pdb = tmp_path / "pdb.csv"
    out = tmp_path / "merged_bad.csv"

    # AFDB column intentionally missing
    pd.DataFrame({
        "ID": ["P1"],
        "TAXONOMY": ["9606"],
        "GO ANNOTATIONS": ["GO:0001"],
        "EVIDENCE CODES": ["EXP"]
    }).to_csv(go, index=False)

    pd.DataFrame({
        "ID": ["P1"],
        "PDB-CHAIN": ["X-A"],
        "PDB-SEQUENCE": ["AAAA"]
    }).to_csv(pdb, index=False)

    with pytest.raises(KeyError):
        create_final_df(go, pdb, out)


@pytest.mark.unit
def test_create_final_df_empty_inputs(tmp_path):
    """Tests create_final_df writes an empty CSV when both inputs are empty."""

    go = tmp_path / "empty_go.csv"
    pdb = tmp_path / "empty_pdb.csv"
    out = tmp_path / "empty_out.csv"

    pd.DataFrame(columns=["ID","AFDB","TAXONOMY","GO ANNOTATIONS","EVIDENCE CODES"]).to_csv(go, index=False)
    pd.DataFrame(columns=["ID","PDB-CHAIN","PDB-SEQUENCE"]).to_csv(pdb, index=False)

    create_final_df(go, pdb, out)
    df = pd.read_csv(out)

    assert df.empty

@pytest.mark.unit
def test_create_final_df_column_order(tmp_path):
    """Tests create_final_df preserves the prescribed column ordering."""

    go = tmp_path / "go_cols.csv"
    pdb = tmp_path / "pdb_cols.csv"
    out = tmp_path / "cols_out.csv"

    pd.DataFrame({
        "ID": ["P99999"],
        "AFDB": ["P99999"],
        "TAXONOMY": ["9606"],
        "GO ANNOTATIONS": ["GO:1234"],
        "EVIDENCE CODES": ["EXP"]
    }).to_csv(go, index=False)

    pd.DataFrame({
        "ID": ["P99999"],
        "PDB-CHAIN": ["9XYZ-B"],
        "PDB-SEQUENCE": ["ACDEFG"]
    }).to_csv(pdb, index=False)

    create_final_df(go, pdb, out)
    df = pd.read_csv(out)

    expected_order = [
        "ID", "AFDB", "PDB-CHAIN", "TAXONOMY",
        "GO ANNOTATIONS", "EVIDENCE CODES", "PDB-SEQUENCE"
    ]
    assert list(df.columns) == expected_order

@pytest.mark.unit
def test_extract_go_terms_valid(sample_obo_file):
    """Tests extract_go_terms parses sample OBO and writes expected records."""

    # ---------- run extraction ----------
    csv_path = extract_go_terms(sample_obo_file)
    assert csv_path.exists(), "CSV file was not created"

    df = pd.read_csv(csv_path)

    assert list(df.columns) == ["GO_ID", "Name", "Namespace"]
    assert len(df) >= 4, "Expected at least the four GO terms from the sample"

    # helper for cleaner assertions
    def row(go_id: str):
        """Return the single row (as a Series) for a given GO_ID."""
        sub = df.loc[df["GO_ID"] == go_id]
        # every ID in the sample is unique → exactly one row
        assert len(sub) == 1, f"GO term {go_id} missing or duplicated"
        return sub.iloc[0]

    # GO:0000001
    r = row("GO:0000001")
    assert r["Name"] == "mitochondrion inheritance"
    assert r["Namespace"] == "biological_process"

    # GO:0000002
    r = row("GO:0000002")
    assert r["Name"] == "mitochondrial genome maintenance"
    assert r["Namespace"] == "biological_process"

    # GO:0000003 - obsolete term
    r = row("GO:0000003")
    assert r["Name"] == "obsolete reproduction"
    assert r["Namespace"] == "biological_process"

    # GO:0000005
    r = row("GO:0000005")
    assert r["Name"] == "obsolete ribosomal chaperone activity"
    assert r["Namespace"] == "molecular_function"

    assert df["Name"].str.len().min() > 0, "Found empty Name"
    assert df["Namespace"].str.len().min() > 0, "Found empty Namespace"

@pytest.mark.unit
def test_extract_go_terms_malformed(tmp_path):
    """Tests extract_go_terms returns empty DataFrame for malformed OBO term."""

    bad_obo = tmp_path / "bad.obo"
    bad_obo.write_text(
        """format-version: 1.2

        [Term]
        id: GO:1234567
        name: will_fail_because_namespace_is_missing
        """
    )

    csv_path = extract_go_terms(bad_obo)
    df = pd.read_csv(csv_path)

    # Because the one term is incomplete, parser should return an *empty* DataFrame
    assert df.empty

@pytest.mark.unit
def test_extract_go_terms_csv_format(sample_obo_file):
    """Tests extract_go_terms CSV omits Pandas index column."""

    csv_path = extract_go_terms(sample_obo_file)
    text = csv_path.read_text()

    # Should *not* contain an extra index column because we wrote with index=False
    # Quick heuristic: first line must start with "GO:" not "0,"
    first_line = text.splitlines()[1]
    assert first_line.startswith("GO:")

@pytest.mark.unit
def test_extract_go_terms_specific(sample_obo_file):
    """Tests extract_go_terms maps GO:0000001 to correct name and namespace."""
    
    csv_path = extract_go_terms(sample_obo_file)
    df = pd.read_csv(csv_path).set_index("GO_ID")

    row = df.loc["GO:0000001"]
    assert row["Name"] == "mitochondrion inheritance"
    assert row["Namespace"] == "biological_process"