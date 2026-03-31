from pathlib import Path

import pandas as pd
import pytest

from profuse.evaluation.evaluator import Evaluator
from profuse.evaluation.schema import EvaluationResults
from profuse.evaluation.test_subsets import TestSubsetManifest


@pytest.fixture
def minimal_eval_files(tmp_path: Path):
    obo_file = tmp_path / "go.obo"
    obo_file.write_text(
        """format-version: 1.2
data-version: test
default-namespace: gene_ontology
ontology: go

[Term]
id: GO:0003674
name: molecular_function
namespace: molecular_function
"""
    )

    gt_file = tmp_path / "ground_truth.tsv"
    gt_file.write_text(
        "P1\tGO:0003674\n"
        "P2\tGO:0003674\n"
        "P3\tGO:0003674\n"
    )

    pred_file = tmp_path / "predictions.tsv"
    pred_file.write_text(
        "P1\tGO:0003674\t0.9\n"
        "P2\tGO:0003674\t0.8\n"
        "P3\tGO:0003674\t0.7\n"
    )

    manifest_file = tmp_path / "test.csv"
    manifest_file.write_text(
        "uid,seq_40,seq_50\n"
        "P1,true,true\n"
        "P2,false,true\n"
        "P3,false,false\n"
    )

    return {
        "obo": obo_file,
        "ground_truth": gt_file,
        "predictions": pred_file,
        "manifest": manifest_file,
    }


def test_test_subset_manifest_parses_columns_and_membership(minimal_eval_files):
    manifest = TestSubsetManifest.from_csv(minimal_eval_files["manifest"])

    assert manifest.subset_names == ["seq_40", "seq_50"]
    assert manifest.selected_subset_members() == {
        "seq_40": {"P1"},
        "seq_50": {"P1", "P2"},
    }
    assert manifest.selected_subset_names(["seq_50"]) == ["seq_50"]


def test_test_subset_manifest_requires_uid_column(tmp_path: Path):
    manifest_file = tmp_path / "bad_test.csv"
    manifest_file.write_text("seq_40\ntrue\n")

    with pytest.raises(ValueError, match="uid"):
        TestSubsetManifest.from_csv(manifest_file)


def test_evaluator_builds_subset_views_from_test_manifest(minimal_eval_files):
    evaluator = Evaluator(
        obo_file=minimal_eval_files["obo"],
        predictions=minimal_eval_files["predictions"],
        ground_truth=minimal_eval_files["ground_truth"],
        test_subset_manifest=minimal_eval_files["manifest"],
    )

    calls = []

    def fake_evaluate(
        predictions,
        ground_truth,
        go_ontology,
        filename,
        save_dir=None,
        file_prefix="",
        compute_term_metrics=True,
    ):
        rows = len(ground_truth["MFO"].ids) if "MFO" in ground_truth else 0
        calls.append(rows)
        return EvaluationResults(items=[]), None

    evaluator.metrics_calculator.evaluate = fake_evaluate
    results = evaluator.evaluate()

    assert list(results[minimal_eval_files["predictions"]].keys()) == [
        "All",
        "subset:seq_40",
        "subset:seq_50",
    ]
    assert calls == [3, 1, 2]


def test_evaluator_composes_subset_and_term_filter_views(minimal_eval_files, tmp_path: Path):
    evaluator = Evaluator(
        obo_file=minimal_eval_files["obo"],
        predictions=minimal_eval_files["predictions"],
        ground_truth=minimal_eval_files["ground_truth"],
        test_subset_manifest=minimal_eval_files["manifest"],
        test_subsets=["seq_50"],
    )

    df_terms = pd.DataFrame(
        {
            "ns": ["MFO"],
            "term_id": ["GO:0003674"],
            "ia": [1.0],
        }
    )

    calls = []

    def fake_evaluate(
        predictions,
        ground_truth,
        go_ontology,
        filename,
        save_dir=None,
        file_prefix="",
        compute_term_metrics=True,
    ):
        rows = len(ground_truth["MFO"].ids) if "MFO" in ground_truth else 0
        calls.append((rows, None if save_dir is None else Path(save_dir).name))
        return EvaluationResults(items=[]), df_terms

    evaluator.metrics_calculator.evaluate = fake_evaluate
    save_dir = tmp_path / "results"
    results = evaluator.evaluate(save_dir=save_dir, term_filters="ic:0-max")

    assert list(results[minimal_eval_files["predictions"]].keys()) == [
        "All",
        "All|terms:ic_0_max",
        "subset:seq_50",
        "subset:seq_50|terms:ic_0_max",
    ]
    assert calls[0][0] == 3
    assert calls[1][0] == 3
    assert calls[2][0] == 2
    assert calls[3][0] == 2
    assert (save_dir / "All").exists()
    assert (save_dir / "All_terms_ic_0_max").exists()
    assert (save_dir / "subset_seq_50").exists()
    assert (save_dir / "subset_seq_50_terms_ic_0_max").exists()
