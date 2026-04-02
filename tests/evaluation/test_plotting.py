from pathlib import Path

import pandas as pd

from profuse.evaluation import plotting


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("placeholder\n", encoding="utf-8")


def _write_metrics_best(path: Path, *, f_value: float, aupr_value: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "ns": ["MFO", "MFO"],
            "best_metric": ["f", "aupr"],
            "f": [f_value, f_value],
            "aupr": [aupr_value, aupr_value],
        }
    ).to_csv(path, index=False)


def test_find_metrics_files_supports_structured_all_and_best_dirs(tmp_path):
    full_file = tmp_path / "all" / "model_a_metrics_full.csv"
    best_file = tmp_path / "best" / "model_a_metrics_best.csv"
    _touch(full_file)
    _touch(best_file)

    full_files = plotting._find_metrics_files(tmp_path, "metrics_full.csv")
    best_files = plotting._find_metrics_files(tmp_path, "metrics_best.csv")

    assert full_files == {"model_a": full_file}
    assert best_files == {"model_a": best_file}


def test_generate_all_plots_recurses_into_subset_and_term_view_dirs(tmp_path, monkeypatch):
    all_view = tmp_path / "All"
    subset_view = tmp_path / "subset_seq_50"
    term_view = tmp_path / "All__terms_ic_0_5"

    for view_dir in (all_view, subset_view, term_view):
        _touch(view_dir / "metrics_full.csv")
        _touch(view_dir / "metrics_best.csv")

    calls = []

    def fake_generate(bin_dir, output_dir, saved_files, bin_name):
        calls.append(
            (
                bin_dir.relative_to(tmp_path).as_posix(),
                output_dir.relative_to(tmp_path).as_posix(),
                bin_name,
            )
        )

    monkeypatch.setattr(plotting, "_generate_plots_for_bin", fake_generate)

    plotting.generate_all_plots(tmp_path)

    assert set(calls) == {
        ("All", "plots/All", "All"),
        ("All__terms_ic_0_5", "plots/All__terms_ic_0_5", "All__terms_ic_0_5"),
        ("subset_seq_50", "plots/subset_seq_50", "subset_seq_50"),
    }


def test_plot_pr_curves_saves_png_and_pdf(tmp_path):
    metrics = pd.DataFrame(
        {
            "ns": ["MFO", "MFO"],
            "tau": [0.2, 0.4],
            "pr": [0.8, 0.6],
            "rc": [0.4, 0.9],
            "f": [0.53, 0.72],
        }
    )
    metrics.to_csv(tmp_path / "metrics_full.csv", index=False)

    output_path = tmp_path / "plots" / "pr_curves_MFO.png"
    plotting.plot_pr_curves(tmp_path, ontologies=["MFO"], output_path=output_path)

    assert output_path.exists()
    assert output_path.with_suffix(".pdf").exists()


def test_generate_plots_for_bin_saves_dual_formats_without_report(tmp_path, monkeypatch):
    output_dir = tmp_path / "plots"
    saved_files = {}

    def fake_plot(*args, output_path=None, **kwargs):
        fig, ax = plotting.plt.subplots()
        ax.plot([0, 1], [0, 1])
        plotting._save_figure_outputs(fig, output_path, label="fake plot")
        plotting.plt.close(fig)

    monkeypatch.setattr(plotting, "plot_pr_curves", fake_plot)
    monkeypatch.setattr(plotting, "plot_metric_comparison", fake_plot)
    monkeypatch.setattr(plotting, "plot_metric_distribution", fake_plot)
    monkeypatch.setattr(plotting, "plot_fmax_aupr_bar", fake_plot)
    monkeypatch.setattr(plotting, "plot_combined_pr_curves_with_isolines", fake_plot)
    monkeypatch.setattr(plotting, "plot_grade_metrics", fake_plot)

    plotting._generate_plots_for_bin(tmp_path, output_dir, saved_files, "")

    assert not (output_dir / "report.pdf").exists()
    assert (output_dir / "pr_curves_MFO.png").exists()
    assert (output_dir / "pr_curves_MFO.pdf").exists()
    assert (output_dir / "fmax_comparison.png").exists()
    assert (output_dir / "fmax_comparison.pdf").exists()
    assert "pr_curves_MFO" in saved_files
    assert "pr_curves_MFO_pdf" in saved_files
    assert "fmax_comparison" in saved_files
    assert "fmax_comparison_pdf" in saved_files
    assert not any(key.endswith("report_pdf") for key in saved_files)


def test_generate_view_comparison_plots_supports_subset_and_depth_views(tmp_path):
    _write_metrics_best(tmp_path / "All" / "metrics_best.csv", f_value=0.72, aupr_value=0.61)
    _write_metrics_best(tmp_path / "subset_seq_40" / "metrics_best.csv", f_value=0.64, aupr_value=0.52)
    _write_metrics_best(tmp_path / "subset_seq_50" / "metrics_best.csv", f_value=0.78, aupr_value=0.66)
    _write_metrics_best(tmp_path / "All_terms_depth_0_3" / "metrics_best.csv", f_value=0.58, aupr_value=0.44)
    _write_metrics_best(tmp_path / "All_terms_depth_3_max" / "metrics_best.csv", f_value=0.83, aupr_value=0.71)

    output_dir = tmp_path / "plots" / "views"
    saved_files = {}

    plotting._generate_view_comparison_plots(tmp_path, output_dir, saved_files, "")

    assert (output_dir / "view_subset_fmax.png").exists()
    assert (output_dir / "view_subset_fmax.pdf").exists()
    assert (output_dir / "view_term_depth_fmax.png").exists()
    assert (output_dir / "view_term_depth_fmax.pdf").exists()
    assert "subset_fmax" in saved_files
    assert "subset_fmax_pdf" in saved_files
    assert "term_depth_fmax" in saved_files
    assert "term_depth_fmax_pdf" in saved_files
