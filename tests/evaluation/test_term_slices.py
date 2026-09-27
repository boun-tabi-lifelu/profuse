from pathlib import Path

import pandas as pd
import pytest

from profuse.evaluation.evaluator import Evaluator
from profuse.evaluation.term_slices import (
    build_slices_from_df_terms,
    spec_requires_train_frequency,
)


def _df_terms():
    return pd.DataFrame(
        {
            "ns": ["MFO", "MFO", "MFO"],
            "term_id": ["GO:A", "GO:B", "GO:C"],
            "train_frequency": [15, 150, 40],
            "support": [150, 15, 0],
            "ia": [0.0, 0.5, 3.0],
        }
    )


def test_frequency_filter_uses_training_frequency_not_ground_truth_support():
    (freq_slice,) = build_slices_from_df_terms(_df_terms(), spec="frequency:10-20")
    (support_slice,) = build_slices_from_df_terms(_df_terms(), spec="support:10-20")

    assert freq_slice.keep_terms["MFO"] == {"GO:A"}
    assert support_slice.keep_terms["MFO"] == {"GO:B"}


def test_equal_bounds_select_exact_value():
    zero, low = build_slices_from_df_terms(_df_terms(), spec="ia:0-0;ia:0-1")

    assert zero.keep_terms["MFO"] == {"GO:A"}
    assert low.keep_terms["MFO"] == {"GO:A", "GO:B"}


def test_spec_requires_train_frequency():
    assert spec_requires_train_frequency("depth:0-4;frequency:10-20")
    assert spec_requires_train_frequency("train_frequency:100-max")
    assert not spec_requires_train_frequency("support:10-20;ia:0-1;depth:0-4")
    assert not spec_requires_train_frequency(None)


@pytest.fixture
def chain_eval_files(tmp_path: Path):
    # root <- GO:0000001 <- GO:0000002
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

[Term]
id: GO:0000001
name: parent
namespace: molecular_function
is_a: GO:0003674 ! molecular_function

[Term]
id: GO:0000002
name: child
namespace: molecular_function
is_a: GO:0000001 ! parent
"""
    )
    # Unpropagated on purpose: the evaluator must propagate training annotations.
    train_file = tmp_path / "train_annotations.tsv"
    train_file.write_text(
        "EntryID\tterm\taspect\n"
        "T1\tGO:0000002\tMFO\n"
        "T2\tGO:0000002\tMFO\n"
        "T3\tGO:0000002\tMFO\n"
    )
    gt_file = tmp_path / "ground_truth.tsv"
    gt_file.write_text("P1\tGO:0000001\nP2\tGO:0000001\n")
    pred_file = tmp_path / "predictions.tsv"
    pred_file.write_text(
        "P1\tGO:0000001\t0.9\n"
        "P2\tGO:0000001\t0.4\n"
        "P1\tGO:0000002\t0.2\n"
    )
    return {"obo": obo_file, "train": train_file, "ground_truth": gt_file, "predictions": pred_file}


def test_evaluator_counts_propagated_training_frequency(chain_eval_files, tmp_path: Path):
    evaluator = Evaluator(
        obo_file=chain_eval_files["obo"],
        predictions=chain_eval_files["predictions"],
        ground_truth=chain_eval_files["ground_truth"],
        train_annotations=chain_eval_files["train"],
    )
    save_dir = tmp_path / "results"
    evaluator.evaluate(save_dir=save_dir, term_filters="frequency:3-max;support:2-max")

    assert evaluator._train_frequency["MFO"] == {"GO:0003674": 3, "GO:0000001": 3, "GO:0000002": 3}

    terms = pd.read_csv(save_dir / "All" / "metrics_terms_best.csv").drop_duplicates("term_id")
    by_term = terms.set_index("term_id")
    assert by_term.loc["GO:0000002", "train_frequency"] == 3
    assert by_term.loc["GO:0000002", "support"] == 0
    assert by_term.loc["GO:0000001", "support"] == 2
    assert "frequency" not in terms.columns


def test_frequency_filter_on_flat_ground_truth_requires_train_annotations(chain_eval_files):
    evaluator = Evaluator(
        obo_file=chain_eval_files["obo"],
        predictions=chain_eval_files["predictions"],
        ground_truth=chain_eval_files["ground_truth"],
    )

    with pytest.raises(ValueError, match="train-annotations"):
        evaluator.evaluate(term_filters="frequency:10-20")
