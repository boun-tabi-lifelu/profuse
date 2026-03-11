import pytest
import shutil
from unittest.mock import patch, MagicMock, mock_open
from profuse.data.sequence_utils import (
    _cdhit_word_size,
    cdhit_wrapper,
    filter_by_similarity,
    compute_max_identity_to_train,
    _cdhit_2d_wrapper,
)


class TestCdhitWrapper:
    """Test the cdhit_wrapper function."""

    @pytest.fixture
    def sample_sequences(self):
        return {
            "P00533": "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
            "P12345": "MKLIVTALAGALAGVLA",
            "Q98765": "MKRANDOMSEQUENCE",
        }

    def test_invalid_threshold_too_low(self, sample_sequences):
        with pytest.raises(AssertionError, match="Threshold must be in"):
            cdhit_wrapper(list(sample_sequences.keys()), list(sample_sequences.values()), threshold=0.2)

    def test_invalid_threshold_too_high(self, sample_sequences):
        with pytest.raises(AssertionError, match="Threshold must be in"):
            cdhit_wrapper(list(sample_sequences.keys()), list(sample_sequences.values()), threshold=1.1)

    @patch("shutil.which")
    def test_cd_hit_not_installed(self, mock_which, sample_sequences):
        mock_which.return_value = None
        with pytest.raises(AssertionError, match="CD-HIT must be installed"):
            cdhit_wrapper(list(sample_sequences.keys()), list(sample_sequences.values()), threshold=0.95)

    @patch("shutil.which")
    @patch("subprocess.run")
    @patch("tempfile.TemporaryDirectory")
    def test_cdhit_wrapper_success(self, mock_tempdir, mock_run, mock_which, tmp_path, sample_sequences):
        """
        cdhit_wrapper now writes integer indices (>0, >1, >2) as FASTA IDs.
        The .clstr mock must use those integer IDs.
        ids_list order: P00533=0, P12345=1, Q98765=2
        """
        mock_which.return_value = "/usr/bin/cd-hit"
        mock_run.return_value = MagicMock()

        # cdhit_wrapper uses TemporaryDirectory as context manager
        mock_tempdir.return_value.__enter__.return_value = str(tmp_path)

        # .clstr uses integer indices matching the ids_list ordering
        # P00533(0) and P12345(1) in cluster 0, Q98765(2) in cluster 1
        clstr_content = (
            ">Cluster 0\n"
            "0\t64aa, >0... *\n"
            "1\t17aa, >1... at 95.00%\n"
            ">Cluster 1\n"
            "0\t16aa, >2... *\n"
        )

        # cdhit_wrapper opens: in_file (write), out_file.clstr (read)
        # We need write to succeed and read to return clstr_content.
        import builtins
        real_open = builtins.open

        def selective_open(path, mode="r", *args, **kwargs):
            path_str = str(path)
            if path_str.endswith(".clstr"):
                return mock_open(read_data=clstr_content)()
            # For write calls (input.fasta), use real open on tmp_path
            return real_open(path, mode, *args, **kwargs)

        with patch("builtins.open", side_effect=selective_open):
            ids = list(sample_sequences.keys())
            sequences = list(sample_sequences.values())
            pdb2cluster, cluster2pdb = cdhit_wrapper(ids, sequences, threshold=0.95)

        assert pdb2cluster["P00533"] == 0
        assert pdb2cluster["P12345"] == 0
        assert pdb2cluster["Q98765"] == 1
        assert set(cluster2pdb[0]) == {"P00533", "P12345"}
        assert cluster2pdb[1] == ["Q98765"]

        mock_run.assert_called_once()
        call_args = mock_run.call_args[0][0]
        assert "cd-hit" in call_args
        assert "-c" in call_args
        assert "0.95" in call_args


class TestFilterBySimilarity:
    """Test the filter_by_similarity function."""

    @pytest.fixture
    def train_sequences(self):
        return {
            "P00533": "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
            "P12345": "MKLIVTALAGALAGVLA",
        }

    @pytest.fixture
    def test_sequences(self):
        return {
            "Q98765": "MKRANDOMSEQUENCE",
            "X12345": "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
            "Y67890": "COMPLETELYDIFFERENTSEQUENCE",
        }

    def test_filter_by_similarity_empty_test(self, train_sequences):
        result = filter_by_similarity(train_sequences, {}, threshold=0.5)
        assert result == []

    def test_filter_by_similarity_empty_train(self, test_sequences):
        result = filter_by_similarity({}, test_sequences, threshold=0.5)
        assert set(result) == set(test_sequences.keys())

    @patch("profuse.data.sequence_utils._cdhit_2d_wrapper")
    def test_filter_by_similarity_no_matches(self, mock_2d, train_sequences, test_sequences):
        """
        filter_by_similarity uses _cdhit_2d_wrapper internally.
        _cdhit_2d_wrapper returns query IDs that have NO match in db.
        Mock: all test IDs survive (no train match).
        """
        mock_2d.return_value = ["Q98765", "X12345", "Y67890"]

        filtered = filter_by_similarity(train_sequences, test_sequences, threshold=0.5)

        assert set(filtered) == {"Q98765", "X12345", "Y67890"}
        mock_2d.assert_called_once()

    @patch("profuse.data.sequence_utils._cdhit_2d_wrapper")
    def test_filter_by_similarity_with_matches(self, mock_2d, train_sequences, test_sequences):
        """
        X12345 is similar to P00533 → _cdhit_2d_wrapper does NOT return it
        (it matched the db, so it is excluded from survivors).
        """
        mock_2d.return_value = ["Q98765", "Y67890"]

        filtered = filter_by_similarity(train_sequences, test_sequences, threshold=0.5)

        assert set(filtered) == {"Q98765", "Y67890"}
        assert "X12345" not in filtered
        mock_2d.assert_called_once()

    @patch("profuse.data.sequence_utils._cdhit_2d_wrapper")
    def test_filter_by_similarity_all_match_train(self, mock_2d, train_sequences, test_sequences):
        """All test proteins match train → empty result."""
        mock_2d.return_value = []

        filtered = filter_by_similarity(train_sequences, test_sequences, threshold=0.9)

        assert filtered == []
        mock_2d.assert_called_once()


class TestCdhit2dWrapper:
    """Unit tests for _cdhit_2d_wrapper."""

    @patch("shutil.which")
    def test_cd_hit_2d_not_installed(self, mock_which):
        mock_which.return_value = None
        with pytest.raises(AssertionError, match="cd-hit-2d must be installed"):
            _cdhit_2d_wrapper(
                db_ids=["A"], db_seqs=["MKTVRQ"],
                query_ids=["B"], query_seqs=["MKLIVT"],
                threshold=0.5,
            )

    @patch("shutil.which")
    @patch("subprocess.run")
    @patch("tempfile.TemporaryDirectory")
    def test_cdhit_2d_returns_survivors(self, mock_tempdir, mock_run, mock_which, tmp_path):
        """
        _cdhit_2d_wrapper reads output FASTA (NOT .clstr).
        Output FASTA contains query sequences with NO db match.
        Integer indices used: query B=0, C=1.  Only B survives.
        """
        mock_which.return_value = "/usr/bin/cd-hit-2d"
        mock_run.return_value = MagicMock()
        mock_tempdir.return_value.__enter__.return_value = str(tmp_path)

        # Output FASTA: only query index 0 (B) has no db match
        output_fasta_content = ">0\nMKLIVTALAGALAGVLA\n"

        import builtins
        real_open = builtins.open

        def selective_open(path, mode="r", *args, **kwargs):
            # The output file (no suffix) is read as FASTA
            if str(path).endswith("output") and "w" not in str(mode):
                return mock_open(read_data=output_fasta_content)()
            return real_open(path, mode, *args, **kwargs)

        with patch("builtins.open", side_effect=selective_open):
            # Also patch Path.exists to return True for output file
            with patch("pathlib.Path.exists", return_value=True):
                survivors = _cdhit_2d_wrapper(
                    db_ids=["A"],
                    db_seqs=["MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG"],
                    query_ids=["B", "C"],
                    query_seqs=["MKLIVTALAGALAGVLA", "COMPLETELYDIFFERENT"],
                    threshold=0.5,
                )

        assert survivors == ["B"]
        mock_run.assert_called_once()
        call_args = mock_run.call_args[0][0]
        assert "cd-hit-2d" in call_args


class TestIntegration:
    """Integration tests requiring actual CD-HIT installation."""

    @pytest.mark.skipif(not shutil.which("cd-hit"), reason="CD-HIT not installed")
    def test_cdhit_wrapper_integration(self):
        ids = ["P00533", "P12345", "Q98765"]
        sequences = [
            "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
            "MKLIVTALAGALAGVLA",
            "MKRANDOMSEQUENCE",
        ]
        pdb2cluster, cluster2pdb = cdhit_wrapper(ids, sequences, threshold=0.95)

        assert isinstance(pdb2cluster, dict)
        assert isinstance(cluster2pdb, dict)
        assert len(pdb2cluster) == len(ids)
        for id_ in ids:
            assert id_ in pdb2cluster

    @pytest.mark.skipif(not shutil.which("cd-hit"), reason="CD-HIT not installed")
    @pytest.mark.skipif(not shutil.which("cd-hit-2d"), reason="cd-hit-2d not installed")
    def test_filter_by_similarity_integration(self):
        train_seqs = {
            "P00533": "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
            "P12345": "MKLIVTALAGALAGVLA",
        }
        test_seqs = {
            "Q98765": "MKRANDOMSEQUENCE",
            "X12345": "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
            "Y67890": "COMPLETELYDIFFERENTSEQUENCE",
        }
        filtered = filter_by_similarity(train_seqs, test_seqs, threshold=0.9)

        assert "X12345" not in filtered   # identical to P00533
        assert "Q98765" in filtered
        assert "Y67890" in filtered


class TestCdhitWordSize:
    def test_threshold_above_0_7(self):
        assert _cdhit_word_size(0.7) == 5
        assert _cdhit_word_size(1.0) == 5

    def test_threshold_0_6_range(self):
        assert _cdhit_word_size(0.6) == 4
        assert _cdhit_word_size(0.69) == 4

    def test_threshold_0_5_range(self):
        assert _cdhit_word_size(0.5) == 3
        assert _cdhit_word_size(0.59) == 3

    def test_threshold_below_0_5(self):
        assert _cdhit_word_size(0.3) == 2
        assert _cdhit_word_size(0.49) == 2


class TestComputeMaxIdentityToTrain:

    def test_empty_test_returns_empty(self):
        result = compute_max_identity_to_train(
            train_seqs={"A": "MKTVRQ"},
            test_seqs={},
            threshold=0.9,
        )
        assert result == {}

    def test_empty_train_returns_all_zero(self):
        result = compute_max_identity_to_train(
            train_seqs={},
            test_seqs={"Q1": "MKTVRQ", "Q2": "MKLIVT"},
            threshold=0.9,
        )
        assert result == {"Q1": 0.0, "Q2": 0.0}

    @patch("profuse.data.sequence_utils._cdhit_2d_wrapper")
    def test_no_train_matches_returns_zero_for_all(self, mock_2d):
        # All test proteins survive → no match to train → all 0.0
        mock_2d.return_value = ["Q1", "Q2"]
        result = compute_max_identity_to_train(
            train_seqs={"A": "MKTVRQ"},
            test_seqs={"Q1": "AAAA", "Q2": "BBBB"},
            threshold=0.9,
        )
        assert result == {"Q1": 0.0, "Q2": 0.0}

    @patch("profuse.data.sequence_utils._cdhit_2d_wrapper")
    def test_all_train_matches_returns_threshold_for_all(self, mock_2d):
        # No test proteins survive → all match train → all get threshold value
        mock_2d.return_value = []
        result = compute_max_identity_to_train(
            train_seqs={"A": "MKTVRQ"},
            test_seqs={"Q1": "MKTVRQ", "Q2": "MKTVRQ"},
            threshold=0.9,
        )
        assert result == {"Q1": 0.9, "Q2": 0.9}

    @patch("profuse.data.sequence_utils._cdhit_2d_wrapper")
    def test_partial_matches(self, mock_2d):
        # Q2 has no train match (survives), Q1 matched train
        mock_2d.return_value = ["Q2"]
        result = compute_max_identity_to_train(
            train_seqs={"A": "MKTVRQ"},
            test_seqs={"Q1": "MKTVRQ", "Q2": "COMPLETELY_DIFFERENT"},
            threshold=0.7,
        )
        assert result["Q1"] == 0.7   # matched train
        assert result["Q2"] == 0.0   # no match → survived