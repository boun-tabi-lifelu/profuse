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
from profuse.models.baselines.foldseek import FoldseekBaseline
from profuse.models.baselines.mmseqs2 import MMSeqs2Baseline
from profuse.models.baselines.base import Baseline
from profuse.models.baselines.alignment_based import AlignmentBasedBaseline
from profuse.data.dataset import ProteinDataset, ProteinRecord, GOAnnotation, StructureInfo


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

        baseline = ConcreteAlignment(scoring_scheme="bitscore", k=3)
        assert baseline.scoring_scheme_name == "bitscore"
        assert baseline.k == 3

    def test_predict_best_hit(self, sample_protein_dataset):
        """Test prediction with best_hit scoring."""

        class ConcreteAlignment(AlignmentBasedBaseline):
            def _build_database(self, train_data):
                pass

            def _run_alignment_search(self, query_seq, query_id):
                # Return mock hits
                return [
                    {"qseqid": query_id, "sseqid": "P31946", "bitscore": 900, "evalue": 1e-100,
                     "pident": 95.0, "qcovs": 98.0, "qlen": 100, "slen": 100, "length": 100},
                    {"qseqid": query_id, "sseqid": "P35213", "bitscore": 800, "evalue": 1e-90,
                     "pident": 85.0, "qcovs": 90.0, "qlen": 100, "slen": 100, "length": 95},
                ]

        baseline = ConcreteAlignment(scoring_scheme="best_hit", k=5)
        baseline.train_records = sample_protein_dataset.records

        # Create a test record
        from profuse.data.dataset import ProteinRecord
        test_record = ProteinRecord(uid="TEST001", sequence="MKTEST")
        
        result = baseline.predict("TEST001", test_record)
        # Should return terms from the best hit (P31946)
        expected_terms = [ann.term_id for ann in baseline.train_records["P31946"].go_annotations]
        assert len(result) > 0
        assert all(term in expected_terms for term in result)

    def test_predict_bitscore_scheme(self, sample_protein_dataset):
        """Test prediction with bitscore scoring scheme."""

        class ConcreteAlignment(AlignmentBasedBaseline):
            def _build_database(self, train_data):
                pass

            def _run_alignment_search(self, query_seq, query_id):
                return [
                    {"qseqid": query_id, "sseqid": "P31946", "bitscore": 900, "evalue": 1e-100,
                     "pident": 95.0, "qcovs": 98.0, "qlen": 100, "slen": 100, "length": 100},
                    {"qseqid": query_id, "sseqid": "P35213", "bitscore": 800, "evalue": 1e-90,
                     "pident": 85.0, "qcovs": 90.0, "qlen": 100, "slen": 100, "length": 95},
                ]

        baseline = ConcreteAlignment(scoring_scheme="bitscore", k=2, max_predictions=5)
        baseline.train_records = sample_protein_dataset.records

        from profuse.data.dataset import ProteinRecord
        test_record = ProteinRecord(uid="TEST001", sequence="MKTEST")
        
        result = baseline.predict("TEST001", test_record)
        assert isinstance(result, list)
        assert all(term.startswith("GO:") for term in result)

    def test_predict_with_scores(self, sample_protein_dataset):
        """Test prediction with scores."""

        class ConcreteAlignment(AlignmentBasedBaseline):
            def _build_database(self, train_data):
                pass

            def _run_alignment_search(self, query_seq, query_id):
                return [
                    {"qseqid": query_id, "sseqid": "P31946", "bitscore": 900, "evalue": 1e-100,
                     "pident": 95.0, "qcovs": 98.0, "qlen": 100, "slen": 100, "length": 100},
                    {"qseqid": query_id, "sseqid": "P35213", "bitscore": 800, "evalue": 1e-90,
                     "pident": 85.0, "qcovs": 90.0, "qlen": 100, "slen": 100, "length": 95},
                ]

        baseline = ConcreteAlignment(scoring_scheme="bitscore", k=3, max_predictions=10)
        baseline.train_records = sample_protein_dataset.records

        from profuse.data.dataset import ProteinRecord
        test_record = ProteinRecord(uid="TEST001", sequence="MKTEST")
        
        result = baseline.predict_with_scores("TEST001", test_record)
        assert isinstance(result, list)
        assert all(isinstance(item, tuple) and len(item) == 2 for item in result)
        assert all(isinstance(item[0], str) and item[0].startswith("GO:") for item in result)
        assert all(isinstance(item[1], float) for item in result)


class TestFoldseekBaseline:
    @patch("profuse.models.baselines.foldseek.check_executable", return_value="foldseek")
    def test_build_search_command_uses_gpu_when_cuda_visible(self, _mock_check, temp_work_dir, monkeypatch):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")

        baseline = FoldseekBaseline(work_dir=str(temp_work_dir))
        cmd = baseline.build_search_command("query_db", "target_db", "aln_db", "tmp_dir", max_seqs=32)

        assert "--gpu" in cmd
        assert cmd[cmd.index("--gpu") + 1] == "1"

    @patch("profuse.models.baselines.foldseek.check_executable", return_value="foldseek")
    def test_prepare_search_target_db_returns_padded_db_when_gpu_enabled(self, _mock_check, temp_work_dir, monkeypatch):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")

        baseline = FoldseekBaseline(work_dir=str(temp_work_dir))

        with patch("profuse.models.baselines.foldseek.run_command_with_error_handling") as mock_run:
            padded = baseline.prepare_search_target_db("/tmp/db", operation_name="pad db")

        assert padded == "/tmp/db_pad"
        mock_run.assert_called_once_with(
            ["foldseek", "makepaddedseqdb", "/tmp/db", "/tmp/db_pad"],
            "pad db",
        )

    @patch("profuse.models.baselines.foldseek.check_executable", return_value="foldseek")
    def test_similarity_metric_maps_to_foldseek_field(self, _mock_check, temp_work_dir):
        baseline = FoldseekBaseline(work_dir=str(temp_work_dir), similarity_metric="qtm_score")

        assert baseline._resolve_similarity_field("qtm_score") == "qtmscore"   # TM-score normalised by the query
        assert baseline._resolve_similarity_field("tm_score") == "alntmscore"
        assert baseline._resolve_similarity_field("pident") == "pident"

    @patch("profuse.models.baselines.foldseek.check_executable", return_value="foldseek")
    def test_qtm_score_requires_qtmscore_in_outfmt(self, _mock_check, temp_work_dir):
        with pytest.raises(ValueError, match="qtmscore"):
            FoldseekBaseline(work_dir=str(temp_work_dir), similarity_metric="qtm_score",
                             outfmt="query,target,evalue,bits,pident,alntmscore")

    @patch("profuse.models.baselines.foldseek.check_executable", return_value="foldseek")
    def test_max_similarity_to_train_raises_for_tm_metric_missing_from_outfmt(self, _mock_check, temp_work_dir):
        from profuse.data.dataset import ProteinRecord

        # Instance metric is pident, so the constructor accepts an outfmt without qtmscore.
        baseline = FoldseekBaseline(work_dir=str(temp_work_dir), similarity_metric="pident",
                                    outfmt="query,target,evalue,bits,qcov,pident,qlen,tlen,alnlen,alntmscore")
        baseline.query_input_dir = str(temp_work_dir)
        baseline.train_records = {"TR1": ProteinRecord(uid="TR1", sequence="AAA")}
        test_dataset = ProteinDataset()
        test_dataset.records["Q1"] = ProteinRecord(uid="Q1", sequence="SEQ")

        with pytest.raises(ValueError, match="qtmscore"):
            baseline.max_similarity_to_train(test_dataset, metric="qtm_score")

    @patch("profuse.models.baselines.foldseek.check_executable", return_value="foldseek")
    def test_is_gpu_runtime_error_ignores_command_gpu_flag_text(self, _mock_check, temp_work_dir):
        baseline = FoldseekBaseline(work_dir=str(temp_work_dir), use_gpu=True)

        exc = RuntimeError(
            "Foldseek search failed\n"
            "Command: foldseek search q t a tmp --gpu 1\n"
            "stderr: failed to open index file"
        )

        assert baseline._is_gpu_runtime_error(exc) is False

    @patch("profuse.models.baselines.foldseek.check_executable", return_value="foldseek")
    def test_is_gpu_runtime_error_matches_cuda_failures(self, _mock_check, temp_work_dir):
        baseline = FoldseekBaseline(work_dir=str(temp_work_dir), use_gpu=True)

        exc = RuntimeError(
            "Foldseek search failed\n"
            "stderr: CUDA error: uncorrectable ECC error encountered"
        )

        assert baseline._is_gpu_runtime_error(exc) is True

    @patch("profuse.models.baselines.foldseek.check_executable", return_value="foldseek")
    def test_run_search_with_gpu_fallback_retries_once_on_gpu_error(self, _mock_check, temp_work_dir):
        baseline = FoldseekBaseline(work_dir=str(temp_work_dir), use_gpu=True)
        baseline.db_path = str(temp_work_dir / "db")
        baseline.search_db_path = str(temp_work_dir / "db_pad")

        calls = []

        def fake_run(cmd, operation_name, success_message=None):
            calls.append((cmd, operation_name))
            if operation_name == "Foldseek batch search":
                raise RuntimeError(
                    "Foldseek failed\n"
                    "stderr: CUDA error: uncorrectable ECC error encountered"
                )
            return MagicMock(returncode=0, stdout="", stderr="")

        with patch("profuse.models.baselines.foldseek.run_command_with_error_handling", side_effect=fake_run):
            baseline._run_search_with_gpu_fallback(
                "query_db",
                "aln_db",
                "tmp_dir",
                max_seqs=32,
                operation_name="Foldseek batch search",
            )

        assert baseline.use_gpu is False
        assert baseline.search_db_path == baseline.db_path
        assert len(calls) == 2
        assert calls[0][1] == "Foldseek batch search"
        assert calls[1][1] == "Foldseek batch search (CPU fallback)"
        assert "--gpu" in calls[0][0]
        assert "--gpu" not in calls[1][0]

    @patch("profuse.models.baselines.foldseek.check_executable", return_value="foldseek")
    def test_run_search_with_gpu_fallback_does_not_retry_on_non_gpu_error(self, _mock_check, temp_work_dir):
        baseline = FoldseekBaseline(work_dir=str(temp_work_dir), use_gpu=True)
        baseline.db_path = str(temp_work_dir / "db")
        baseline.search_db_path = str(temp_work_dir / "db_pad")

        def fake_run(cmd, operation_name, success_message=None):
            raise RuntimeError(
                "Foldseek failed\n"
                "Command: foldseek search q t a tmp --gpu 1\n"
                "stderr: failed to open target index"
            )

        with patch("profuse.models.baselines.foldseek.run_command_with_error_handling", side_effect=fake_run):
            with pytest.raises(RuntimeError, match="failed to open target index"):
                baseline._run_search_with_gpu_fallback(
                    "query_db",
                    "aln_db",
                    "tmp_dir",
                    max_seqs=32,
                    operation_name="Foldseek batch search",
                )

        assert baseline.use_gpu is True
        assert baseline.search_db_path.endswith("db_pad")

    @patch("profuse.models.baselines.foldseek.check_executable", return_value="foldseek")
    def test_max_similarity_to_train_batches_queries(self, _mock_check, temp_work_dir):
        from profuse.data.dataset import ProteinRecord

        query_dir = temp_work_dir / "queries"
        query_dir.mkdir()

        baseline = FoldseekBaseline(work_dir=str(temp_work_dir), use_gpu=False)
        baseline.query_input_dir = str(query_dir)
        baseline.search_db_path = str(temp_work_dir / "train_db")
        baseline.train_records = {
            "TR1": ProteinRecord(uid="TR1", sequence="AAA"),
            "TR2": ProteinRecord(uid="TR2", sequence="BBB"),
        }

        test_dataset = ProteinDataset()
        for uid in ("Q1", "Q2", "Q3"):
            test_dataset.records[uid] = ProteinRecord(uid=uid, sequence="SEQ")

        calls = []

        def fake_run(cmd, operation_name, success_message=None):
            calls.append((cmd, operation_name))
            if operation_name == "Foldseek batch convertalis":
                Path(cmd[5]).write_text(
                    "\n".join([
                        "Q1\tTR1\t1e-10\t100\t90\t42\t100\t110\t95\t0.30\t0.28",
                        "Q1\tTR2\t1e-20\t120\t95\t55\t100\t120\t98\t0.50\t0.45",
                        "Q2\tTR1\t1e-5\t80\t70\t10\t90\t110\t70\t0.20\t0.15",
                    ])
                    + "\n"
                )
            return MagicMock(returncode=0, stdout="", stderr="")

        with patch("profuse.models.baselines.foldseek.run_command_with_error_handling", side_effect=fake_run):
            out = baseline.max_similarity_to_train(test_dataset, metric="pident", num_workers=16, default=0.0)

        assert out == {"Q1": 55.0, "Q2": 10.0, "Q3": 0.0}
        assert [name for _, name in calls] == [
            "create Foldseek batch query DB",
            "Foldseek batch search",
            "Foldseek batch convertalis",
        ]

    @patch("profuse.models.baselines.foldseek.check_executable", return_value="foldseek")
    def test_prepare_dataset_structure_dirs_builds_uid_symlinks(self, _mock_check, temp_work_dir):
        structures_dir = temp_work_dir / "structures"
        structures_dir.mkdir()
        (structures_dir / "train_source.pdb").write_text("ATOM\n")
        (structures_dir / "query_source.pdb").write_text("ATOM\n")

        train_dataset = ProteinDataset.from_records(
            [
                ProteinRecord(
                    uid="TR1",
                    sequence="AAA",
                    structures={
                        "TR1": StructureInfo(
                            source="pdb",
                            structure_id="train_source",
                            path=str(structures_dir / "train_source.pdb"),
                        )
                    },
                    preferred_structure_id="TR1",
                )
            ]
        )
        query_dataset = ProteinDataset.from_records(
            [
                ProteinRecord(
                    uid="Q1",
                    sequence="BBB",
                    structures={
                        "Q1": StructureInfo(
                            source="pdb",
                            structure_id="query_source",
                            path=str(structures_dir / "query_source.pdb"),
                        )
                    },
                    preferred_structure_id="Q1",
                )
            ]
        )

        baseline = FoldseekBaseline(work_dir=str(temp_work_dir), use_gpu=False)
        train_dir, query_dir = baseline.prepare_dataset_structure_dirs(
            train_dataset,
            query_dataset,
            structures_dir=structures_dir,
            structure_suffix=".pdb",
        )

        assert baseline.db_input_dir == train_dir
        assert baseline.query_input_dir == query_dir
        assert (Path(train_dir) / "TR1.pdb").is_symlink()
        assert (Path(query_dir) / "Q1.pdb").is_symlink()

    @patch("profuse.models.baselines.foldseek.check_executable", return_value="foldseek")
    def test_predict_batch_with_scores_runs_single_foldseek_batch(self, _mock_check, temp_work_dir):
        query_dir = temp_work_dir / "queries"
        query_dir.mkdir()
        (query_dir / "Q1.pdb").write_text("ATOM\n")
        (query_dir / "Q2.pdb").write_text("ATOM\n")

        baseline = FoldseekBaseline(
            work_dir=str(temp_work_dir),
            use_gpu=False,
            scoring_scheme="best_hit",
            k=10,
        )
        baseline.query_input_dir = str(query_dir)
        baseline.search_db_path = str(temp_work_dir / "train_db")
        baseline.train_records = {
            "TR1": ProteinRecord(
                uid="TR1",
                sequence="AAA",
                go_annotations=[GOAnnotation("GO:0000001", "MFO")],
            ),
            "TR2": ProteinRecord(
                uid="TR2",
                sequence="BBB",
                go_annotations=[GOAnnotation("GO:0000002", "MFO")],
            ),
        }

        calls = []

        def fake_run(cmd, operation_name, success_message=None):
            calls.append((cmd, operation_name))
            if operation_name == "Foldseek batch convertalis":
                Path(cmd[5]).write_text(
                    "\n".join(
                        [
                            "Q1\tTR1\t1e-10\t100\t90\t50\t100\t110\t95\t0.30\t0.28",
                            "Q2\tTR2\t1e-20\t120\t95\t60\t100\t120\t98\t0.50\t0.45",
                        ]
                    )
                    + "\n"
                )
            return MagicMock(returncode=0, stdout="", stderr="")

        with patch("profuse.models.baselines.foldseek.run_command_with_error_handling", side_effect=fake_run):
            results = baseline.predict_batch_with_scores(
                [
                    ("Q1", ProteinRecord(uid="Q1")),
                    ("Q2", ProteinRecord(uid="Q2")),
                ],
                num_threads=4,
            )

        assert results == [
            ("Q1", "GO:0000001", 1.0),
            ("Q2", "GO:0000002", 1.0),
        ]
        assert [name for _, name in calls] == [
            "create Foldseek batch query DB",
            "Foldseek batch search",
            "Foldseek batch convertalis",
        ]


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

    @patch("profuse.models.baselines.blast.check_executable", return_value="/usr/bin/blastp")
    def test_initialization(self, _mock_check_exec):
        """Test BlastBaseline initialization."""
        baseline = BlastBaseline(
            scoring_scheme="bitscore", k=5, evalue_threshold=1e-5, blast_exe="blastp"
        )
        assert baseline.scoring_scheme_name == "bitscore"
        assert baseline.k == 5
        assert baseline.evalue_threshold == 1e-5
        assert baseline.blast_exe.endswith("blastp")

    @patch("profuse.models.baselines.blast.check_executable", return_value="/usr/bin/blastp")
    @patch("subprocess.run")
    def test_train_creates_database(self, mock_run, _mock_check_exec, sample_protein_dataset):
        """Test that training creates BLAST database."""
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        baseline = BlastBaseline()
        baseline.train(sample_protein_dataset)

        # Check that makeblastdb was called
        assert any("makeblastdb" in str(call) for call in mock_run.call_args_list)
        # Check that FASTA file was created in the baseline's temp directory
        fasta_path = f"{baseline.db_path}.fasta"
        assert Path(fasta_path).exists()

    @patch("profuse.models.baselines.blast.check_executable", return_value="/usr/bin/blastp")
    @patch("subprocess.run")
    def test_predict(self, mock_run, _mock_check_exec, sample_protein_dataset):
        """Test BlastBaseline prediction."""
        # Mock the subprocess calls - makeblastdb first, then blastp
        blastp_output = "TEST001\tP31946\t900\t1e-100\t95.0\t98.0\t100\t100\t100\n"
        
        mock_run.side_effect = [
            MagicMock(returncode=0, stdout="", stderr=""),  # makeblastdb success
            MagicMock(returncode=0, stdout=blastp_output, stderr=""),  # blastp with results
        ]

        baseline = BlastBaseline(k=2)
        baseline.train(sample_protein_dataset)

        # Verify that training worked (database was created)
        assert len(mock_run.call_args_list) == 1
        makeblastdb_call = mock_run.call_args_list[0]
        assert "makeblastdb" in str(makeblastdb_call) or any(
            "makeblastdb" in str(arg) for arg in makeblastdb_call[0][0]
        )
        
        # Now test prediction
        from profuse.data.dataset import ProteinRecord
        test_record = ProteinRecord(uid="TEST001", sequence="MKTEST")
        predictions = baseline.predict("TEST001", test_record)
        
        # Check that predictions is a list
        assert isinstance(predictions, list)

@pytest.mark.alignment
class TestDiamondBaseline:
    """Test the DiamondBaseline implementation."""

    @patch("profuse.models.baselines.utils.check_executable")
    def test_initialization(self, mock_check_exec):
        """Test DiamondBaseline initialization."""
        mock_check_exec.return_value = "/usr/bin/diamond"
        
        baseline = DiamondBaseline(
            scoring_scheme="best_hit",
            k=3,
            evalue_threshold=1e-6,
            sensitivity="sensitive",
            diamond_exe="diamond",
        )
        assert baseline.scoring_scheme_name == "best_hit"
        assert baseline.k == 3
        assert baseline.evalue_threshold == 1e-6
        assert baseline.sensitivity == "sensitive"
        assert baseline.diamond_exe.endswith("diamond")

    @patch("profuse.models.baselines.utils.check_executable")
    @patch("subprocess.run")
    def test_train_creates_database(self, mock_run, mock_check_exec, sample_protein_dataset, temp_work_dir):
        """Test that training creates DIAMOND database."""
        mock_check_exec.return_value = "/usr/bin/diamond"
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        baseline = DiamondBaseline()
        baseline._work_dir = str(temp_work_dir)

        baseline.train(sample_protein_dataset)

        # Check that diamond makedb was called
        assert any("makedb" in str(call) for call in mock_run.call_args_list)

    @patch("profuse.models.baselines.utils.check_executable")
    @pytest.mark.parametrize(
        "sensitivity, expected",
        [("default", []), ("more-sensitive", ["--more-sensitive"]), ("fast", ["--fast"])],
    )
    def test_sensitivity_flag(self, mock_check_exec, sensitivity, expected, temp_work_dir):
        """'default' runs DIAMOND's default mode (no flag), as DeepGOPlus did."""
        mock_check_exec.return_value = "/usr/bin/diamond"
        baseline = DiamondBaseline(sensitivity=sensitivity, work_dir=str(temp_work_dir))
        assert baseline._sensitivity_args() == expected

    @patch("profuse.models.baselines.utils.check_executable")
    def test_invalid_sensitivity_raises(self, mock_check_exec, temp_work_dir):
        mock_check_exec.return_value = "/usr/bin/diamond"
        with pytest.raises(ValueError, match="Invalid DIAMOND sensitivity"):
            DiamondBaseline(sensitivity="turbo", work_dir=str(temp_work_dir))

@pytest.mark.alignment
class TestMMSeqs2Baseline:
    """Test the MMSeqs2Baseline implementation."""

    @patch("profuse.models.baselines.utils.check_executable")
    def test_initialization(self, mock_check_exec):
        """Test MMSeqs2Baseline initialization."""
        mock_check_exec.return_value = "/usr/bin/mmseqs"
        
        baseline = MMSeqs2Baseline(
            scoring_scheme="bitscore",
            k=7,
            evalue_threshold=1e-4,
            sensitivity="sensitive",
            mmseqs_exe="mmseqs",
        )
        assert baseline.scoring_scheme_name == "bitscore"
        assert baseline.k == 7
        assert baseline.evalue_threshold == 1e-4
        assert baseline.sensitivity == 5.7
        assert baseline.mmseqs_exe.endswith("mmseqs")

    @patch("profuse.models.baselines.utils.check_executable")
    def test_sensitivity_conversion(self, mock_check_exec):
        """Test that sensitivity strings are properly converted to numeric values."""
        mock_check_exec.return_value = "/usr/bin/mmseqs"
        
        assert MMSeqs2Baseline(sensitivity="fast").sensitivity == 1.0
        assert MMSeqs2Baseline(sensitivity="sensitive").sensitivity == 5.7
        assert MMSeqs2Baseline(sensitivity=5.0).sensitivity == 5.0  # Numeric passthrough

    @patch("profuse.models.baselines.utils.check_executable")
    @patch("subprocess.run")
    def test_train_creates_database(self, mock_run, mock_check_exec, sample_protein_dataset, temp_work_dir):
        """Test that training creates MMSeqs2 database."""
        mock_check_exec.return_value = "/usr/bin/mmseqs"
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        baseline = MMSeqs2Baseline()
        baseline._work_dir = str(temp_work_dir)

        baseline.train(sample_protein_dataset)

        # Check that mmseqs createdb was called
        assert any("createdb" in str(call) for call in mock_run.call_args_list)

    @patch("profuse.models.baselines.mmseqs2.run_command_with_error_handling")
    @patch("profuse.models.baselines.mmseqs2.check_executable")
    def test_run_alignment_search_preserves_percent_scale(
        self, mock_check_exec, mock_run_command, temp_work_dir
    ):
        """MMSeqs pident/qcov outputs are already percentages and should not be rescaled."""
        mock_check_exec.return_value = "/usr/bin/mmseqs"

        def side_effect(cmd, *_args, **_kwargs):
            if len(cmd) >= 2 and cmd[1] == "convertalis":
                Path(cmd[5]).write_text(
                    "QUERY1\tT1\t1e-20\t120\t85.5\t67.2\t100\t90\t80\n"
                )
            return MagicMock(stdout="")

        mock_run_command.side_effect = side_effect

        baseline = MMSeqs2Baseline(work_dir=str(temp_work_dir))
        hits = baseline._run_alignment_search("M" * 100, "QUERY1")

        assert len(hits) == 1
        assert hits[0]["pident"] == pytest.approx(67.2)
        assert hits[0]["qcovs"] == pytest.approx(85.5)

    @patch("profuse.models.baselines.mmseqs2.run_command_with_error_handling")
    @patch("profuse.models.baselines.mmseqs2.check_executable")
    def test_predict_batch_with_scores_max_identity_stays_in_unit_interval(
        self, mock_check_exec, mock_run_command, temp_work_dir
    ):
        """Identity-derived MMSeqs scores should remain in [0, 1] after batch parsing."""
        from profuse.data.dataset import GOAnnotation, ProteinRecord

        mock_check_exec.return_value = "/usr/bin/mmseqs"

        def side_effect(cmd, *_args, **_kwargs):
            if len(cmd) >= 2 and cmd[1] == "convertalis":
                Path(cmd[5]).write_text(
                    "QUERY1\tT1\t1e-20\t120\t85.5\t67.2\t100\t90\t80\n"
                )
            return MagicMock(stdout="")

        mock_run_command.side_effect = side_effect

        baseline = MMSeqs2Baseline(
            scoring_scheme="max_identity",
            work_dir=str(temp_work_dir),
        )
        baseline.train_records = {
            "T1": ProteinRecord(
                uid="T1",
                sequence="M" * 90,
                go_annotations=[GOAnnotation("GO:0000001", "MFO")],
            )
        }

        results = baseline.predict_batch_with_scores(
            [("QUERY1", ProteinRecord(uid="QUERY1", sequence="M" * 100))],
            num_threads=1,
        )

        assert results == [("QUERY1", "GO:0000001", pytest.approx(0.672))]


class TestBaselineIntegration:
    """Integration tests for baseline models."""

    @patch("profuse.models.baselines.blast.check_executable")
    @patch("profuse.models.baselines.diamond.check_executable")
    @patch("profuse.models.baselines.foldseek.check_executable")
    @patch("profuse.models.baselines.mmseqs2.check_executable")
    def test_all_baselines_implement_interface(self, mock_mmseqs_exec, mock_foldseek_exec, mock_diamond_exec, mock_blast_exec):
        """Test that all baseline classes properly implement the Baseline interface."""
        mock_blast_exec.return_value = "/usr/bin/blastp"
        mock_diamond_exec.return_value = "/usr/bin/diamond"
        mock_foldseek_exec.return_value = "/usr/bin/foldseek"
        mock_mmseqs_exec.return_value = "/usr/bin/mmseqs"
        
        baseline_classes = [NaiveBaseline, BlastBaseline, DiamondBaseline, MMSeqs2Baseline, FoldseekBaseline]

        for baseline_class in baseline_classes:
            baseline = baseline_class(use_gpu=False) if baseline_class is FoldseekBaseline else baseline_class()

            # Should have required methods
            assert hasattr(baseline, "train")
            assert hasattr(baseline, "predict")
            assert callable(baseline.train)
            assert callable(baseline.predict)

    @patch("profuse.models.baselines.blast.check_executable")
    @patch("profuse.models.baselines.diamond.check_executable")
    @patch("profuse.models.baselines.foldseek.check_executable")
    @patch("profuse.models.baselines.mmseqs2.check_executable")
    @patch("subprocess.run")
    def test_alignment_baselines_have_consistent_parameters(self, mock_run, mock_mmseqs_exec, mock_foldseek_exec, mock_diamond_exec, mock_blast_exec):
        """Test that alignment-based baselines have consistent parameter interfaces."""
        mock_blast_exec.return_value = "/usr/bin/blastp"
        mock_diamond_exec.return_value = "/usr/bin/diamond"
        mock_foldseek_exec.return_value = "/usr/bin/foldseek"
        mock_mmseqs_exec.return_value = "/usr/bin/mmseqs"
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        alignment_classes = [BlastBaseline, DiamondBaseline, MMSeqs2Baseline, FoldseekBaseline]

        for baseline_class in alignment_classes:
            kwargs = {"use_gpu": False} if baseline_class is FoldseekBaseline else {}
            baseline = baseline_class(scoring_scheme="bitscore", k=5, **kwargs)
            assert baseline.scoring_scheme_name == "bitscore"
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

    @patch("profuse.models.baselines.blast.check_executable", return_value="/usr/bin/blastp")
    @patch("subprocess.run")
    @pytest.mark.alignment
    def test_subprocess_error_handling(self, mock_run, _mock_check_exec, sample_protein_dataset):
        """Test handling of subprocess errors in alignment-based baselines."""
        mock_run.side_effect = subprocess.CalledProcessError(
            1, "makeblastdb", stderr=b"Database creation failed"
        )

        baseline = BlastBaseline()

        with pytest.raises(RuntimeError, match="create BLAST database"):
            baseline.train(sample_protein_dataset)
