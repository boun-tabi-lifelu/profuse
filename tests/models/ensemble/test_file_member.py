"""
Tests for FilePredictionEnsembleMember.
"""

import pytest
from profuse.models.ensemble.base import FilePredictionEnsembleMember
from profuse.models.schema.inputs import BatchProteinInput


class TestFilePredictionEnsembleMember:
    """Test suite for FilePredictionEnsembleMember class."""
    
    def test_file_member_correct_column_names(self, tmp_path):
        """Verify CSV with correct column names (go_term_id) loads successfully."""
        csv_file = tmp_path / "preds.csv"
        csv_file.write_text(
            "protein_id,go_term_id,score\n"
            "P1,GO:0001,0.9\n"
            "P1,GO:0002,0.5\n"
            "P2,GO:0003,0.8\n"
        )
        
        member = FilePredictionEnsembleMember("baseline", str(csv_file))
        
        # Verify loading succeeded
        assert member._preds is not None
        assert len(member._preds) == 3
    
    def test_file_member_legacy_column_name_fails(self, tmp_path):
        """Verify old 'go_term' column name is rejected."""
        csv_file = tmp_path / "preds.csv"
        csv_file.write_text(
            "protein_id,go_term,score\n"  # OLD column name
            "P1,GO:0001,0.9\n"
        )
        
        with pytest.raises(ValueError, match="must contain columns.*go_term_id"):
            FilePredictionEnsembleMember("baseline", str(csv_file))
    
    def test_file_member_missing_required_column(self, tmp_path):
        """Verify error when required column is missing."""
        csv_file = tmp_path / "preds.csv"
        csv_file.write_text(
            "protein_id,score\n"  # Missing go_term_id
            "P1,0.9\n"
        )
        
        with pytest.raises(ValueError, match="missing=.*go_term_id"):
            FilePredictionEnsembleMember("baseline", str(csv_file))
    
    def test_file_member_tsv_format(self, tmp_path):
        """Verify TSV files are parsed correctly."""
        tsv_file = tmp_path / "preds.tsv"
        tsv_file.write_text(
            "protein_id	go_term_id	score\n"
            "P1	GO:0001	0.9\n"
            "P2	GO:0002	0.5\n"
        )
        
        member = FilePredictionEnsembleMember("baseline", str(tsv_file))
        
        assert member._preds is not None
        assert len(member._preds) == 2
    
    def test_file_member_custom_delimiter(self, tmp_path):
        """Verify custom delimiter works."""
        csv_file = tmp_path / "preds.txt"
        csv_file.write_text(
            "protein_id|go_term_id|score\n"
            "P1|GO:0001|0.9\n"
        )
        
        member = FilePredictionEnsembleMember("baseline", str(csv_file), delimiter="|")
        
        assert member._preds is not None
        assert len(member._preds) == 1
    
    def test_file_member_predict_triples_filtering(self, tmp_path):
        """Verify predict_triples filters by batch protein IDs."""
        csv_file = tmp_path / "preds.csv"
        csv_file.write_text(
            "protein_id,go_term_id,score\n"
            "P1,GO:0001,0.9\n"
            "P1,GO:0002,0.5\n"
            "P2,GO:0003,0.8\n"
            "P3,GO:0001,0.7\n"
        )
        
        member = FilePredictionEnsembleMember("baseline", str(csv_file))
        
        # Request only P1 and P3
        protein_input = BatchProteinInput(
            protein_ids=["P1", "P3"],
            sequences=["AAA", "CCC"],
        )
        
        triples = member.predict_triples(protein_input, go_input=None)
        
        # Should only return predictions for P1 and P3
        protein_ids = {t.protein_id for t in triples}
        assert protein_ids == {"P1", "P3"}
        assert len(triples) == 3  # P1: 2 predictions, P3: 1 prediction
    
    def test_file_member_predict_triples_correct_data(self, tmp_path):
        """Verify predict_triples returns correct MemberPrediction objects."""
        csv_file = tmp_path / "preds.csv"
        csv_file.write_text(
            "protein_id,go_term_id,score\n"
            "P1,GO:0001,0.95\n"
            "P1,GO:0002,0.55\n"
        )
        
        member = FilePredictionEnsembleMember("baseline", str(csv_file))
        
        protein_input = BatchProteinInput(
            protein_ids=["P1"],
            sequences=["AAA"],
        )
        
        triples = member.predict_triples(protein_input, go_input=None)
        
        # Convert to dict for easier assertions
        triple_dict = {t.go_term_id: t.score for t in triples}
        
        assert len(triples) == 2
        assert triple_dict["GO:0001"] == pytest.approx(0.95)
        assert triple_dict["GO:0002"] == pytest.approx(0.55)
    
    def test_file_member_invalid_score_types(self, tmp_path):
        """Verify rows with invalid scores are dropped."""
        csv_file = tmp_path / "preds.csv"
        csv_file.write_text(
            "protein_id,go_term_id,score\n"
            "P1,GO:0001,0.9\n"
            "P2,GO:0002,invalid\n"  # Invalid score
            "P3,GO:0003,0.7\n"
        )
        
        member = FilePredictionEnsembleMember("baseline", str(csv_file))
        
        # Should have dropped the invalid row
        assert len(member._preds) == 2
    
    def test_file_member_file_not_found(self):
        """Verify error when file doesn't exist."""
        with pytest.raises(FileNotFoundError, match="does not exist"):
            FilePredictionEnsembleMember("baseline", "/nonexistent/file.csv")
    
    def test_file_member_extra_columns_ignored(self, tmp_path):
        """Verify extra columns in CSV are ignored."""
        csv_file = tmp_path / "preds.csv"
        csv_file.write_text(
            "protein_id,go_term_id,score,extra_col1,extra_col2\n"
            "P1,GO:0001,0.9,foo,bar\n"
        )
        
        member = FilePredictionEnsembleMember("baseline", str(csv_file))
        
        assert len(member._preds) == 1
    
    def test_file_member_empty_file(self, tmp_path):
        """Verify handling of empty CSV file."""
        csv_file = tmp_path / "preds.csv"
        csv_file.write_text("protein_id,go_term_id,score\n")  # Only header
        
        member = FilePredictionEnsembleMember("baseline", str(csv_file))
        
        assert len(member._preds) == 0
    
    def test_file_member_weight_attribute(self, tmp_path):
        """Verify weight attribute is preserved."""
        csv_file = tmp_path / "preds.csv"
        csv_file.write_text(
            "protein_id,go_term_id,score\n"
            "P1,GO:0001,0.9\n"
        )
        
        member = FilePredictionEnsembleMember("baseline", str(csv_file), weight=0.75)
        
        assert member.weight == 0.75
    
    def test_file_member_name_attribute(self, tmp_path):
        """Verify name attribute is preserved."""
        csv_file = tmp_path / "preds.csv"
        csv_file.write_text(
            "protein_id,go_term_id,score\n"
            "P1,GO:0001,0.9\n"
        )
        
        member = FilePredictionEnsembleMember("my_baseline", str(csv_file))
        
        assert member.name == "my_baseline"


class TestFilePredictionEnsembleMemberRobustness:
    def test_preserves_leading_zero_protein_ids(self, tmp_path):
        csv_file = tmp_path / "preds.csv"
        csv_file.write_text(
            "protein_id,go_term_id,score\n"
            "00123,GO:0001,0.9\n"
        )
        member = FilePredictionEnsembleMember("baseline", str(csv_file))

        triples = member.predict_triples(
            BatchProteinInput(protein_ids=["00123"], sequences=["AAA"]),
            go_input=None,
        )

        assert len(triples) == 1
        assert triples[0].protein_id == "00123"

    def test_matches_numeric_csv_ids_against_string_batch_ids(self, tmp_path):
        csv_file = tmp_path / "preds.csv"
        csv_file.write_text(
            "protein_id,go_term_id,score\n"
            "123,GO:0001,0.9\n"
        )
        member = FilePredictionEnsembleMember("baseline", str(csv_file))

        triples = member.predict_triples(
            BatchProteinInput(protein_ids=["123"], sequences=["AAA"]),
            go_input=None,
        )

        assert len(triples) == 1
        assert triples[0].protein_id == "123"

    def test_drops_rows_missing_ids_terms_or_scores(self, tmp_path):
        csv_file = tmp_path / "preds.csv"
        csv_file.write_text(
            "protein_id,go_term_id,score\n"
            "P1,GO:0001,0.9\n"
            ",GO:0002,0.8\n"
            "P2,,0.7\n"
            "P3,GO:0003,not-a-number\n"
        )
        member = FilePredictionEnsembleMember("baseline", str(csv_file))

        assert len(member._preds) == 1
        assert member._preds.iloc[0]["protein_id"] == "P1"

    def test_predict_triples_sets_member_name(self, tmp_path):
        csv_file = tmp_path / "preds.csv"
        csv_file.write_text(
            "protein_id,go_term_id,score\n"
            "P1,GO:0001,0.9\n"
        )
        member = FilePredictionEnsembleMember("diamond", str(csv_file))

        triples = member.predict_triples(
            BatchProteinInput(protein_ids=["P1"], sequences=["AAA"]),
            go_input=None,
        )

        assert triples[0].member_name == "diamond"

    def test_to_config_preserves_load_parameters(self, tmp_path):
        csv_file = tmp_path / "preds.psv"
        csv_file.write_text(
            "protein_id|go_term_id|score\n"
            "P1|GO:0001|0.9\n"
        )
        member = FilePredictionEnsembleMember(
            "baseline",
            str(csv_file),
            weight=0.25,
            delimiter="|",
        )

        assert member.to_config() == {
            "_target_": "profuse.models.ensemble.base.FilePredictionEnsembleMember",
            "name": "baseline",
            "filepath": str(csv_file),
            "weight": 0.25,
            "delimiter": "|",
        }


def test_batch_lookup_handles_duplicates_missing_and_order(tmp_path):
    csv = tmp_path / "preds.csv"
    csv.write_text(
        "protein_id,go_term_id,score\n"
        "P2,GO:1,0.2\nP1,GO:1,0.9\nP2,GO:3,0.4\nP1,GO:2,0.5\n"
    )
    member = FilePredictionEnsembleMember("m", str(csv))

    triples = member.predict_triples(BatchProteinInput(protein_ids=["P1", "P9", "P2", "P1"]))

    # grouped in batch order (duplicates once, unknown proteins skipped), file order within
    assert [(t.protein_id, t.go_term_id, t.score, t.member_name) for t in triples] == [
        ("P1", "GO:1", 0.9, "m"), ("P1", "GO:2", 0.5, "m"),
        ("P2", "GO:1", 0.2, "m"), ("P2", "GO:3", 0.4, "m"),
    ]


def test_empty_file_predicts_nothing(tmp_path):
    csv = tmp_path / "empty.csv"
    csv.write_text("protein_id,go_term_id,score\n")
    member = FilePredictionEnsembleMember("m", str(csv))
    assert member.predict_triples(BatchProteinInput(protein_ids=["P1"])) == []
