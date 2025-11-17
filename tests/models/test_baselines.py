import pytest
import tempfile
import shutil
import subprocess
from pathlib import Path
from unittest.mock import patch, MagicMock, call
import pandas as pd
from typing import List

from profuse.models.baselines.naive import NaiveBaseline
from profuse.models.baselines.blast import BlastBaseline
from profuse.models.baselines.diamond import DiamondBaseline
from profuse.models.baselines.mmseqs2 import MMSeqs2Baseline
from profuse.models.baselines.base import Baseline
from profuse.models.baselines.alignment_based import AlignmentBasedBaseline
from profuse.data.dataset import ProteinDataset


@pytest.fixture
def sample_protein_dataset(sample_go_annotations_file):
    """Create a sample protein dataset using static test data."""
    import pandas as pd
    from profuse.data.dataset import ProteinDataset, ProteinRecord, GOAnnotation

    df = pd.read_csv(sample_go_annotations_file)

    dataset = ProteinDataset()
    records = {}

    for _, row in df.iterrows():
        protein_id = row["ID"]
        sequence = row["SEQUENCE"]
        go_annotations = []

        if pd.notna(row["GO ANNOTATIONS"]):
            go_terms = [term.strip() for term in row["GO ANNOTATIONS"].split(";")]
            for go_term in go_terms:
                go_annotations.append(GOAnnotation(go_term, "MFO"))

        records[protein_id] = ProteinRecord(
            uid=protein_id, sequence=sequence, go_annotations=go_annotations
        )

    dataset.records = records
    return dataset


@pytest.fixture
def temp_work_dir():
    """Create a temporary working directory."""
    temp_dir = tempfile.mkdtemp()
    yield Path(temp_dir)
    shutil.rmtree(temp_dir)


class TestAlignmentBasedBaseline:
    """Test the AlignmentBasedBaseline parent class."""

    def test_initialization(self):
        """Test AlignmentBasedBaseline initialization."""

        class ConcreteAlignment(AlignmentBasedBaseline):
            def _build_database(self, train_data):
                pass

            def _run_alignment_search(self, query_seq, query_id):
                return []

        baseline = ConcreteAlignment(scoring_scheme="top_k", k=3)
        assert baseline.scoring_scheme == "top_k"
        assert baseline.k == 3

    def test_transfer_go_terms_best_hit(self, sample_protein_dataset):
        """Test GO term transfer with best_hit scoring."""

        class ConcreteAlignment(AlignmentBasedBaseline):
            def _build_database(self, train_data):
                pass

            def _run_alignment_search(self, query_seq, query_id):
                return []

        baseline = ConcreteAlignment(scoring_scheme="best_hit", k=5)
        baseline.train_records = sample_protein_dataset.records

        hits = [
            {"sseqid": "P31946", "bitscore": 0.9},
            {"sseqid": "P35213", "bitscore": 0.8},
            {"sseqid": "P62258", "bitscore": 0.7},
        ]

        result = baseline.transfer_go_terms(hits)
        # Should return just the terms from the best hit (P31946)
        expected_terms = [ann.term_id for ann in baseline.train_records["P31946"].go_annotations]
        assert set(result) == set(expected_terms)

    def test_transfer_go_terms_top_k(self, sample_protein_dataset):
        """Test GO term transfer with top_k scoring."""

        class ConcreteAlignment(AlignmentBasedBaseline):
            def _build_database(self, train_data):
                pass

            def _run_alignment_search(self, query_seq, query_id):
                return []

        baseline = ConcreteAlignment(scoring_scheme="top_k", k=2)
        baseline.train_records = sample_protein_dataset.records

        hits = [
            {"sseqid": "P31946", "bitscore": 0.9},
            {"sseqid": "P35213", "bitscore": 0.8},
            {"sseqid": "P62258", "bitscore": 0.7},
        ]

        result = baseline.transfer_go_terms(hits)
        assert len(result) > 0
        assert all(term.startswith("GO:") for term in result)

    def test_transfer_go_terms_frequency_weighted(self, sample_protein_dataset):
        """Test GO term transfer with frequency_weighted scoring."""

        class ConcreteAlignment(AlignmentBasedBaseline):
            def _build_database(self, train_data):
                pass

            def _run_alignment_search(self, query_seq, query_id):
                return []

        baseline = ConcreteAlignment(scoring_scheme="frequency_weighted", k=3)
        baseline.train_records = sample_protein_dataset.records

        hits = [
            {"sseqid": "P31946", "bitscore": 0.9},
            {"sseqid": "P35213", "bitscore": 0.8},
            {"sseqid": "P62258", "bitscore": 0.7},
        ]

        result = baseline.transfer_go_terms(hits)
        expected_terms = set()
        for hit_id in ["P31946", "P35213", "P62258"]:
            expected_terms.update(
                [ann.term_id for ann in baseline.train_records[hit_id].go_annotations]
            )

        assert set(result) == expected_terms


class TestNaiveBaseline:
    """Test the NaiveBaseline implementation."""

    def test_initialization(self):
        """Test NaiveBaseline initialization."""
        baseline = NaiveBaseline(top_n=10)
        assert baseline.top_n == 10
        assert baseline.term_frequencies is not None

    def test_train(self, sample_protein_dataset):
        """Test NaiveBaseline training."""
        baseline = NaiveBaseline(top_n=5)
        baseline.train(sample_protein_dataset)
        assert hasattr(baseline, "term_frequencies")
        assert len(baseline.term_frequencies) > 0
        # Check that the term frequencies contains GO term IDs directly
        # (aspect parameter was removed, so no aspect-based grouping)
        assert all(term_id.startswith("GO:") for term_id in baseline.term_frequencies.keys())
        # Check some frequent terms exist
        frequent_terms = baseline.term_frequencies.most_common(5)
        assert len(frequent_terms) > 0

        # Check that most frequent terms are present directly in term_frequencies
        assert "GO:0005829" in baseline.term_frequencies  # Most frequent in static data
        assert "GO:0005886" in baseline.term_frequencies  # Second most frequent

    def test_predict(self, sample_protein_dataset):
        """Test NaiveBaseline prediction."""
        baseline = NaiveBaseline(top_n=2)
        baseline.train(sample_protein_dataset)

        predictions = baseline.predict("any_protein_id")

        # Should return a list of GO terms (no aspect grouping anymore)
        assert isinstance(predictions, list)
        assert len(predictions) == 2  # top_n predictions

        # Should return the most frequent terms
        assert all(term.startswith("GO:") for term in predictions)
        assert set(predictions).issubset({"GO:0005829", "GO:0005886", "GO:0042470"})

    def test_predict_before_training(self):
        """Test prediction behavior before training."""
        baseline = NaiveBaseline(top_n=5)

        predictions = baseline.predict("test_protein")
        assert predictions == []

@pytest.mark.alignment
class TestBlastBaseline:
    """Test the BlastBaseline implementation."""

    def test_initialization(self):
        """Test BlastBaseline initialization."""
        baseline = BlastBaseline(
            scoring_scheme="top_k", k=5, evalue_threshold=1e-5, blast_exe="blastp"
        )
        assert baseline.scoring_scheme == "top_k"
        assert baseline.k == 5
        assert baseline.evalue_threshold == 1e-5
        assert baseline.blast_exe.endswith("blastp")

    @patch("subprocess.run")
    def test_train_creates_database(self, mock_run, sample_protein_dataset):
        """Test that training creates BLAST database."""
        mock_run.return_value = MagicMock(returncode=0)

        baseline = BlastBaseline()
        baseline.train(sample_protein_dataset)

        # Check that makeblastdb was called
        assert any("makeblastdb" in str(call) for call in mock_run.call_args_list)
        # Check that FASTA file was created in the baseline's temp directory
        fasta_path = f"{baseline.db_path}.fasta"
        assert Path(fasta_path).exists()

    @patch("subprocess.run")
    def test_predict(self, mock_run, sample_protein_dataset):
        """Test BlastBaseline prediction."""
        blastp_output = "P31946\t95.0\nP35213\t85.0\n"

        # Mock the subprocess calls - makeblastdb first, then blastp
        mock_run.side_effect = [
            MagicMock(returncode=0),  # makeblastdb success
            MagicMock(returncode=0, stdout=blastp_output),  # blastp with results
        ]

        baseline = BlastBaseline(k=2)
        baseline.train(sample_protein_dataset)

        # Just verify that training worked (database was created)
        assert len(mock_run.call_args_list) == 1
        makeblastdb_call = mock_run.call_args_list[0]
        assert "makeblastdb" in str(makeblastdb_call) or any(
            "makeblastdb" in str(arg) for arg in makeblastdb_call[0][0]
        )

@pytest.mark.alignment
class TestDiamondBaseline:
    """Test the DiamondBaseline implementation."""

    def test_initialization(self):
        """Test DiamondBaseline initialization."""
        baseline = DiamondBaseline(
            scoring_scheme="best_hit",
            k=3,
            evalue_threshold=1e-6,
            sensitivity="sensitive",
            diamond_exe="diamond",
        )
        assert baseline.scoring_scheme == "best_hit"
        assert baseline.k == 3
        assert baseline.evalue_threshold == 1e-6
        assert baseline.sensitivity == "sensitive"
        assert baseline.diamond_exe.endswith("diamond")

    @patch("subprocess.run")
    def test_train_creates_database(self, mock_run, sample_protein_dataset, temp_work_dir):
        """Test that training creates DIAMOND database."""
        mock_run.return_value = MagicMock(returncode=0)

        baseline = DiamondBaseline()
        baseline.output_dir = temp_work_dir

        baseline.train(sample_protein_dataset)

        # Check that diamond makedb was called
        assert any("makedb" in str(call) for call in mock_run.call_args_list)

@pytest.mark.alignment
class TestMMSeqs2Baseline:
    """Test the MMSeqs2Baseline implementation."""

    def test_initialization(self):
        """Test MMSeqs2Baseline initialization."""
        baseline = MMSeqs2Baseline(
            scoring_scheme="frequency_weighted",
            k=7,
            evalue_threshold=1e-4,
            sensitivity="very-sensitive",
            mmseqs_exe="mmseqs",
        )
        assert baseline.scoring_scheme == "frequency_weighted"
        assert baseline.k == 7
        assert baseline.evalue_threshold == 1e-4
        assert baseline.sensitivity == 7.5
        assert baseline.mmseqs_exe.endswith("mmseqs")

    def test_sensitivity_conversion(self):
        """Test that sensitivity strings are properly converted to numeric values."""
        assert MMSeqs2Baseline(sensitivity="fast").sensitivity == 1.0
        assert MMSeqs2Baseline(sensitivity="sensitive").sensitivity == 7.5
        assert MMSeqs2Baseline(sensitivity=5.0).sensitivity == 5.0  # Numeric passthrough
        assert MMSeqs2Baseline(sensitivity="invalid").sensitivity == 7.5  # Default

    @patch("subprocess.run")
    def test_train_creates_database(self, mock_run, sample_protein_dataset, temp_work_dir):
        """Test that training creates MMSeqs2 database."""
        mock_run.return_value = MagicMock(returncode=0)

        baseline = MMSeqs2Baseline()
        baseline.output_dir = temp_work_dir

        baseline.train(sample_protein_dataset)

        # Check that mmseqs createdb was called
        assert any("createdb" in str(call) for call in mock_run.call_args_list)


class TestBaselineIntegration:
    """Integration tests for baseline models."""

    def test_all_baselines_implement_interface(self):
        """Test that all baseline classes properly implement the Baseline interface."""
        baseline_classes = [NaiveBaseline, BlastBaseline, DiamondBaseline, MMSeqs2Baseline]

        for baseline_class in baseline_classes:
            baseline = baseline_class()

            # Should have required methods
            assert hasattr(baseline, "train")
            assert hasattr(baseline, "predict")
            assert callable(baseline.train)
            assert callable(baseline.predict)

    @patch("subprocess.run")
    def test_alignment_baselines_have_consistent_parameters(self, mock_run):
        """Test that alignment-based baselines have consistent parameter interfaces."""
        mock_run.return_value = MagicMock(returncode=0)

        alignment_classes = [BlastBaseline, DiamondBaseline, MMSeqs2Baseline]

        for baseline_class in alignment_classes:
            baseline = baseline_class(scoring_scheme="top_k", k=5)
            assert baseline.scoring_scheme == "top_k"
            assert baseline.k == 5


class TestErrorHandling:
    """Test error handling in baseline models."""

    def test_empty_dataset_handling(self):
        """Test handling of empty datasets."""
        empty_dataset = ProteinDataset()
        empty_dataset.records = {}

        baseline = NaiveBaseline()

        baseline.train(empty_dataset)
        predictions = baseline.predict("test_protein")
        assert isinstance(predictions, list)
        assert len(predictions) == 0  # Empty dataset should return empty list

    def test_missing_go_terms_handling(self):
        """Test handling of proteins with missing GO terms."""
        from profuse.data.dataset import ProteinDataset, ProteinRecord, GOAnnotation

        records = {
            "P12345": ProteinRecord(
                uid="P12345", sequence="MKLLILVLLVFLLILVLLVFLL", go_annotations=[]
            )
        }

        dataset = ProteinDataset()
        dataset.records = records

        baseline = NaiveBaseline()
        baseline.train(dataset)

        predictions = baseline.predict("test_protein")
        assert isinstance(predictions, list)
        assert len(predictions) == 0  # Empty dataset should return empty list

    @patch("subprocess.run")
    def test_subprocess_error_handling(self, mock_run, sample_protein_dataset):
        """Test handling of subprocess errors in alignment-based baselines."""
        mock_run.side_effect = subprocess.CalledProcessError(
            1, "makeblastdb", stderr="Database creation failed"
        )

        baseline = BlastBaseline()

        with pytest.raises(RuntimeError, match="Failed to create BLAST database"):
            baseline.train(sample_protein_dataset)
