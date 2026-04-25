from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from profuse.evaluation.evaluator import Evaluator
import profuse.evaluation.evaluator as evaluator_module


def test_output_paths_covers_structured_and_single_modes(tmp_path):
    evaluator = Evaluator.__new__(Evaluator)

    structured = evaluator._output_paths(tmp_path, structured=True, model_name="model_a", threshold_tag="val")
    assert structured["metrics_full"].name == "model_a_metrics_full.csv"
    assert structured["metrics_best"].name == "model_a_metrics_best.csv"
    assert structured["metrics_summary"].name == "model_a_metrics_summary.csv"
    assert structured["metrics_best_tau"].name == "model_a_metrics_best_tau_val.csv"

    single = evaluator._output_paths(tmp_path, structured=False, model_name="", threshold_tag="val")
    assert single["metrics_full"].name == "metrics_full.csv"
    assert single["metrics_best"].name == "metrics_best.csv"
    assert single["metrics_summary"].name == "metrics_summary.csv"
    assert single["metrics_best_tau"].name == "metrics_best_tau_val.csv"


def test_write_best_tau_metrics_uses_in_memory_numeric_dataframe(tmp_path):
    evaluator = Evaluator.__new__(Evaluator)
    captured: dict[str, object] = {}

    def fake_save(df: pd.DataFrame, output_path: Path) -> None:
        captured["df"] = df.copy()
        captured["path"] = output_path

    evaluator._save_formatted_metrics = fake_save  # type: ignore[method-assign]

    metrics_full_df = pd.DataFrame(
        {
            "ns": ["MFO", "MFO", "BPO", "BPO"],
            "tau": [0.1, 0.2, 0.1, 0.2],
            "f": [0.4, 0.8, 0.5, 0.6],
            "s": [0.9, 0.7, 0.3, 0.4],
        }
    )
    taus_for_file = {"MFO": {"f": 0.2}, "BPO": {"s": 0.1}}
    out_path = tmp_path / "metrics_best_tau_val.csv"

    evaluator._write_best_tau_metrics(metrics_full_df, taus_for_file, out_path)

    assert captured["path"] == out_path
    best_df = captured["df"]
    assert isinstance(best_df, pd.DataFrame)
    assert set(best_df["best_metric"]) == {"f", "s"}
    assert float(best_df[best_df["best_metric"] == "f"]["tau"].iloc[0]) == 0.2
    assert float(best_df[best_df["best_metric"] == "s"]["tau"].iloc[0]) == 0.1


def test_build_metrics_best_dataframe_includes_non_threshold_metric():
    evaluator = Evaluator.__new__(Evaluator)

    metrics_full_df = pd.DataFrame(
        {
            "ns": ["MFO", "MFO"],
            "tau": [0.1, 0.2],
            "f": [0.4, 0.8],
            "s": [0.9, 0.7],
        }
    )
    results_struct = SimpleNamespace(
        items=[
            SimpleNamespace(
                ns="MFO",
                best_scores={"f": 0.8, "aupr_term_macro": 0.42},
                best_taus={"f": 0.2, "aupr_term_macro": np.nan},
            )
        ]
    )

    best_df = evaluator._build_metrics_best_dataframe(metrics_full_df, results_struct)

    assert isinstance(best_df, pd.DataFrame)
    assert {"f", "aupr_term_macro"}.issubset(set(best_df["best_metric"]))
    macro_row = best_df[best_df["best_metric"] == "aupr_term_macro"].iloc[0]
    assert float(macro_row["aupr_term_macro"]) == 0.42


def test_build_metrics_summary_dataframe_only_includes_threshold_free_metrics():
    evaluator = Evaluator.__new__(Evaluator)
    results_struct = SimpleNamespace(
        items=[
            SimpleNamespace(
                ns="MFO",
                best_scores={"f": 0.8, "aupr": 0.61, "hierarchy_violation": 0.02},
                best_taus={"f": 0.2, "aupr": np.nan, "hierarchy_violation": np.nan},
            ),
            SimpleNamespace(
                ns="BPO",
                best_scores={"f": 0.7, "aupr": 0.51, "hierarchy_violation": 0.03},
                best_taus={"f": 0.4, "aupr": np.nan, "hierarchy_violation": np.nan},
            ),
        ]
    )

    summary_df = evaluator._build_metrics_summary_dataframe(results_struct)

    assert set(summary_df["metric"]) == {"aupr", "hierarchy_violation"}
    assert "f" not in set(summary_df["metric"])
    total_aupr = summary_df[(summary_df["metric"] == "aupr") & (summary_df["ns"] == "Total")].iloc[0]
    assert float(total_aupr["score"]) == pytest.approx(0.56)


def test_build_metrics_best_dataframe_maps_selected_weighted_columns():
    evaluator = Evaluator.__new__(Evaluator)

    metrics_full_df = pd.DataFrame(
        {
            "ns": ["MFO", "MFO"],
            "tau": [0.1, 0.2],
            "f": [0.5, 0.6],
            "f_w": [0.4, 0.9],
            "pr": [0.55, 0.60],
            "rc": [0.45, 0.60],
            "pr_w": [0.35, 0.82],
            "rc_w": [0.50, 0.95],
            "tp": [2.0, 3.0],
            "fp": [1.0, 2.0],
            "fn": [2.0, 1.0],
            "tp_w": [2.25, 5.6789],
            "fp_w": [1.50, 1.2345],
            "fn_w": [1.75, 0.9876],
        }
    )
    results_struct = SimpleNamespace(
        items=[
            SimpleNamespace(
                ns="MFO",
                best_scores={"f_w": 0.9},
                best_taus={"f_w": 0.2},
            )
        ]
    )

    best_df = evaluator._build_metrics_best_dataframe(metrics_full_df, results_struct)

    row = best_df[best_df["best_metric"] == "f_w"].iloc[0]
    assert float(row["selected_score"]) == 0.9
    assert float(row["selected_pr"]) == 0.82
    assert float(row["selected_rc"]) == 0.95
    assert float(row["selected_tp"]) == 5.6789
    assert float(row["selected_fp"]) == 1.2345
    assert float(row["selected_fn"]) == 0.9876


def test_format_metrics_dataframe_keeps_weighted_counts_as_decimals():
    evaluator = Evaluator.__new__(Evaluator)
    df = pd.DataFrame(
        {
            "ns": ["MFO"],
            "tp_w": [5.6789],
            "fp_w": [1.2345],
            "fn_w": [0.9876],
            "tp": [3.0],
            "n": [42.0],
        }
    )

    formatted = evaluator._format_metrics_dataframe(df)

    assert formatted.loc[0, "tp_w"] == "5.6789"
    assert formatted.loc[0, "fp_w"] == "1.2345"
    assert formatted.loc[0, "fn_w"] == "0.9876"


def test_prediction_key_is_stable_across_path_normalization(tmp_path):
    evaluator = Evaluator.__new__(Evaluator)
    pred_file = tmp_path / "predictions" / "model.tsv"
    pred_file.parent.mkdir(parents=True, exist_ok=True)
    pred_file.write_text("")

    key_a = evaluator._prediction_key(pred_file)
    key_b = evaluator._prediction_key(pred_file.parent / ".." / "predictions" / "model.tsv")
    assert key_a == key_b


def test_pair_threshold_prediction_files_matches_by_name_for_multi_file_inputs(tmp_path):
    main_dir = tmp_path / "test_predictions"
    threshold_dir = tmp_path / "val_predictions"
    main_dir.mkdir()
    threshold_dir.mkdir()

    main_a = main_dir / "model_a.tsv"
    main_b = main_dir / "model_b.csv"
    threshold_a = threshold_dir / "model_a.tsv"
    threshold_b = threshold_dir / "model_b.csv"
    for path in (main_a, main_b, threshold_a, threshold_b):
        path.write_text("")

    mapping = Evaluator._pair_threshold_prediction_files([main_a, main_b], threshold_dir)

    assert mapping == {
        main_a: threshold_a,
        main_b: threshold_b,
    }


def test_collect_prediction_files_recurses_into_nested_directories(tmp_path):
    pred_dir = tmp_path / "predictions"
    nested = pred_dir / "nested"
    deeper = nested / "more"
    deeper.mkdir(parents=True)
    model_a = pred_dir / "model_a.tsv"
    model_b = deeper / "model_b.csv"
    model_a.write_text("")
    model_b.write_text("")

    files = Evaluator._collect_prediction_files(pred_dir)

    assert files == [model_a, model_b]


def test_collect_prediction_files_rejects_empty_directory(tmp_path):
    pred_dir = tmp_path / "predictions"
    pred_dir.mkdir()

    with pytest.raises(ValueError, match="does not contain any \\*\\.tsv or \\*\\.csv files"):
        Evaluator._collect_prediction_files(pred_dir)


def test_pair_threshold_prediction_files_rejects_unmatched_multi_file_inputs(tmp_path):
    main_dir = tmp_path / "test_predictions"
    threshold_dir = tmp_path / "val_predictions"
    main_dir.mkdir()
    threshold_dir.mkdir()

    main_file = main_dir / "model_a.tsv"
    other_main_file = main_dir / "model_b.tsv"
    threshold_file = threshold_dir / "different_name.tsv"
    main_file.write_text("")
    other_main_file.write_text("")
    threshold_file.write_text("")

    with pytest.raises(ValueError, match="same filenames as the main prediction files"):
        Evaluator._pair_threshold_prediction_files([main_file, other_main_file], threshold_dir)


def test_load_ground_truth_rejects_secondary_split_for_flat_file(tmp_path):
    gt_file = tmp_path / "ground_truth.tsv"
    gt_file.write_text("P1\tGO:0003674\n")

    evaluator = Evaluator.__new__(Evaluator)
    evaluator.split = "test"

    with pytest.raises(ValueError, match="cannot provide a separate 'val' split"):
        evaluator._load_ground_truth(gt_file, split="val", filter_protein_ids=None)


def test_init_uses_separate_threshold_prediction_files(monkeypatch, tmp_path):
    main_pred = tmp_path / "predictions_test.tsv"
    threshold_pred = tmp_path / "predictions_val.tsv"
    gt_path = tmp_path / "ground_truth.tsv"
    obo_path = tmp_path / "go.obo"
    for path in (main_pred, threshold_pred, gt_path, obo_path):
        path.write_text("")

    main_gt = {"MFO": SimpleNamespace(ids={"P_test": 0}, matrix=np.zeros((1, 0), dtype=bool))}
    threshold_gt = {"MFO": SimpleNamespace(ids={"P_val": 0}, matrix=np.zeros((1, 0), dtype=bool))}
    parse_calls: list[tuple[Path, object]] = []
    load_calls: list[tuple[str, set[str] | None]] = []
    prescan_calls: list[list[Path]] = []

    class FakeGOOntology:
        def __init__(self, *args, **kwargs):
            pass

        def load(self, obo_file, ia_file=None):
            return self

        def has_aspect(self, aspect):
            return False

    def fake_load_ground_truth(self, ground_truth, split, filter_protein_ids):
        load_calls.append((split, None if filter_protein_ids is None else set(filter_protein_ids)))
        return main_gt if split == "test" else threshold_gt

    def fake_parse_prediction_file(self, pred_file, gts):
        parse_calls.append((pred_file, gts))
        return {"MFO": object()}

    def fake_prescan_prediction_files(pred_files):
        files = list(pred_files)
        prescan_calls.append(files)
        if files == [main_pred]:
            return {"P_test"}
        if files == [threshold_pred]:
            return {"P_val"}
        return set()

    monkeypatch.setattr(evaluator_module, "GOOntology", FakeGOOntology)
    monkeypatch.setattr(Evaluator, "_load_ground_truth", fake_load_ground_truth)
    monkeypatch.setattr(Evaluator, "_parse_prediction_file", fake_parse_prediction_file)
    monkeypatch.setattr(
        Evaluator,
        "_prescan_prediction_files",
        staticmethod(fake_prescan_prediction_files),
    )

    evaluator = Evaluator(
        obo_file=obo_path,
        predictions=main_pred,
        threshold_predictions=threshold_pred,
        ground_truth=gt_path,
        split="test",
        threshold_split="val",
        filter_by_predictions=True,
    )

    assert evaluator.threshold_prediction_files == {main_pred: threshold_pred}
    assert prescan_calls == [[main_pred], [threshold_pred]]
    assert load_calls == [("test", {"P_test"}), ("val", {"P_val"})]
    assert parse_calls == [
        (main_pred, main_gt),
        (threshold_pred, threshold_gt),
    ]
    assert set(evaluator.threshold_predictions) == {main_pred}


def test_evaluate_uses_prediction_key_for_threshold_lookup(tmp_path):
    pred_file = tmp_path / "predictions" / "model.tsv"
    pred_file.parent.mkdir(parents=True, exist_ok=True)
    pred_file.write_text("")

    evaluator = Evaluator.__new__(Evaluator)
    evaluator.predictions = {pred_file: {"MFO": object()}}
    evaluator.threshold_split = "val"
    evaluator.threshold_ground_truth = {"MFO": object()}
    evaluator.threshold_predictions = {pred_file: {"MFO": object()}}

    expected_taus = {"MFO": {"f": 0.35}}
    evaluator._compute_threshold_taus = lambda save_root, structured: {  # type: ignore[method-assign]
        str((pred_file.parent / "." / "model.tsv").resolve()): expected_taus
    }

    captured: dict[str, object] = {}

    def fake_evaluate_model(**kwargs):
        captured["taus_for_file"] = kwargs["taus_for_file"]
        return "ok"

    evaluator._evaluate_model = fake_evaluate_model  # type: ignore[method-assign]

    out = evaluator.evaluate(save_dir=tmp_path, term_filters=None, plot=False)
    assert out[pred_file] == "ok"
    assert captured["taus_for_file"] == expected_taus
