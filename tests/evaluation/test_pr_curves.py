from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from profuse.cli import cli
from profuse.evaluation import plotting
from profuse.evaluation import pr_curves as prc


def _write_metrics_full(path: Path, rows_by_ns: dict, *, weighted: bool = True, proteins: int = 10,
                        proteins_w: int = 8) -> Path:
    """rows_by_ns: ns -> list of (tau, pr, rc, cov) tuples; weighted columns are a fixed transform of the unweighted.

    As in the evaluator's output, ``n`` counts the proteins with a prediction at tau out of ``proteins`` evaluated
    ones, and the weighted metrics have their own counts (``n_w`` out of ``proteins_w``).
    """
    records = []
    for ns, rows in rows_by_ns.items():
        for tau, pr, rc, cov in rows:
            f = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
            rec = dict(n=round(proteins * cov), ns=ns, tau=tau, pr=pr, rc=rc, f=f, cov=cov, pr_micro=pr, rc_micro=rc,
                       f_micro=f, aupr=0.4)
            if weighted:
                prw, rcw = pr * 0.9, rc * 0.8
                rec.update(n_w=round(proteins_w * cov), pr_w=prw, rc_w=rcw,
                           f_w=2 * prw * rcw / (prw + rcw) if prw + rcw else 0.0, cov_w=cov, aupr_w=0.3)
            records.append(rec)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(path, index=False)
    return path


def _run(path: Path, top_tau: float = 0.3, scale: float = 1.0, ns=("BPO",)) -> Path:
    rows = [(0.1, 0.3 * scale, 0.9, 1.0), (0.2, 0.5 * scale, 0.6, 1.0), (top_tau, 0.8 * scale, 0.3, 0.5),
            (0.9, 0.0, 0.0, 0.0)]  # last threshold: no coverage, must be dropped
    return _write_metrics_full(path, {n: rows for n in ns})


def test_load_pr_points_selects_variant_and_drops_uncovered(tmp_path):
    f = _run(tmp_path / "metrics_full.csv")
    pts = prc.load_pr_points(f, "BPO", "weighted")
    assert list(pts.tau) == [0.1, 0.2, 0.3]
    assert np.allclose(pts.precision, [0.27, 0.45, 0.72])
    assert np.allclose(pts.recall, [0.72, 0.48, 0.24])
    unw = prc.load_pr_points(tmp_path, "BPO", "unweighted")  # directory input
    assert np.allclose(unw.precision, [0.3, 0.5, 0.8])
    assert unw.aupr.iloc[0] == pytest.approx(0.4)


def test_n_is_the_protein_count_of_the_chosen_variant(tmp_path):
    f = _run(tmp_path / "metrics_full.csv")  # 10 evaluated proteins, 8 of them with a positive-IA term
    assert set(prc.load_pr_points(f, "BPO", "unweighted").n) == {10}
    assert set(prc.load_pr_points(f, "BPO", "micro").n) == {10}
    assert set(prc.load_pr_points(f, "BPO", "weighted").n) == {8}
    assert prc.mean_pr_curve([f], "BPO", "weighted", "M").n_proteins == 8


def test_weighted_n_follows_the_evaluator(tmp_path):
    """End to end: the evaluator leaves a protein annotated only with IA = 0 terms out of the weighted metrics."""
    from types import SimpleNamespace
    from unittest.mock import Mock

    from profuse.evaluation.metrics_calculator import MetricsCalculator
    from profuse.evaluation.schema import GroundTruth, Prediction

    terms, ia = ["GO:1", "GO:2", "GO:3"], np.array([0.0, 1.5, 2.0])
    ontology = SimpleNamespace(ids=terms, ic=ia, ic_arr=ia, toi_ia=[1, 2],
                               get_ic=lambda term: float(ia[terms.index(term)]))
    ids, idx_topo = {uid: i for i, uid in enumerate("ABC")}, {term: i for i, term in enumerate(terms)}
    gt = GroundTruth(ids=dict(ids), matrix=np.array([[1, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=bool), namespace="MFO",
                     idx_topo=idx_topo)  # B: only the IA = 0 term
    pred = Prediction(ids=dict(ids), matrix=np.array([[0.9, 0.6, 0.2], [0.8, 0.7, 0.3], [0.1, 0.2, 0.9]]),
                      namespace="MFO", idx_topo=idx_topo)
    gt.propagated_matrix, pred.propagated_matrix = gt.matrix.copy(), pred.matrix.copy()
    MetricsCalculator(tau_step=0.1, n_cpu=1).evaluate(
        predictions={"MFO": pred}, ground_truth={"MFO": gt},
        go_ontology=Mock(get_ontology=Mock(return_value=ontology)), filename="f", save_dir=tmp_path,
        compute_term_metrics=False)

    assert set(prc.load_pr_points(tmp_path, "MFO", "unweighted").n) == {3}
    assert set(prc.load_pr_points(tmp_path, "MFO", "weighted").n) == {2}


def test_evaluated_proteins_recovers_the_count_from_rounded_coverage():
    rng = np.random.default_rng(0)
    for total in (41, 1054, 43217, 250000):
        count = np.unique(rng.integers(1, total + 1, size=200))
        coverage = np.round(count / total, 4)  # as stored in metrics_full.csv
        assert total > 10000 or round(count[-1] / coverage[-1]) == total
        assert prc.evaluated_proteins(count, coverage) == total
    # a single row of a large test set does not determine the count; all rows together do
    assert round(30000 / np.round(30000 / 43217, 4)) != 43217
    assert prc.evaluated_proteins([5, 0], [0.5, 0.0]) == 10
    assert prc.evaluated_proteins([0], [0.0]) is None
    assert prc.evaluated_proteins([7, 3], [0.7, 0.9]) == 10  # rows disagree: the row with the highest count decides


def test_mean_curve_warns_when_runs_cover_different_protein_sets(tmp_path, caplog):
    a = _write_metrics_full(tmp_path / "a" / "metrics_full.csv", {"BPO": [(0.1, 0.5, 0.5, 1.0)]}, proteins=10)
    b = _write_metrics_full(tmp_path / "b" / "metrics_full.csv", {"BPO": [(0.1, 0.5, 0.5, 1.0)]}, proteins=12)
    with caplog.at_level("WARNING", logger=prc.logger.name):
        curve = prc.mean_pr_curve([a, b], "BPO", "unweighted", "M")
    assert curve.n_proteins is None
    assert "different numbers of proteins (10, 12)" in caplog.text


def test_load_pr_points_explains_missing_weighted_columns(tmp_path):
    f = _write_metrics_full(tmp_path / "metrics_full.csv", {"BPO": [(0.1, 0.5, 0.5, 1.0)]}, weighted=False)
    with pytest.raises(ValueError, match="IA file"):
        prc.load_pr_points(f, "BPO", "weighted")


def test_load_pr_points_requires_ontology_for_multi_ontology_files(tmp_path):
    f = _run(tmp_path / "metrics_full.csv", ns=("BPO", "MFO"))
    with pytest.raises(ValueError, match="several ontologies"):
        prc.load_pr_points(f, None, "unweighted")
    assert len(prc.load_pr_points(f, "MFO", "unweighted")) == 3


def test_mean_curve_averages_on_common_thresholds_and_keeps_run_fmax(tmp_path):
    a = _run(tmp_path / "s1" / "metrics_full.csv", top_tau=0.3, scale=1.0)
    b = _run(tmp_path / "s2" / "metrics_full.csv", top_tau=0.35, scale=0.5)  # different top threshold
    curve = prc.mean_pr_curve([a, b], "BPO", "unweighted", "M")
    assert list(curve.tau) == [0.1, 0.2]  # 0.3 / 0.35 are not shared
    assert np.allclose(curve.precision, [(0.3 + 0.15) / 2, (0.5 + 0.25) / 2])
    assert np.allclose(curve.recall, [0.9, 0.6])
    fa = prc.load_pr_points(a, "BPO", "unweighted").f.max()
    fb = prc.load_pr_points(b, "BPO", "unweighted").f.max()
    assert np.allclose(curve.run_fmax, [fa, fb])
    assert curve.n_runs == 2 and curve.n_proteins == 10
    rc, pr, f, tau = curve.fmax_point()
    assert f == pytest.approx(curve.f.max()) and tau in (0.1, 0.2)


def test_coverage_at_fmax_per_run_and_on_the_mean_curve(tmp_path):
    # run a: F_max 0.72 at tau 0.2, where half the proteins have a prediction; run b: F_max 0.72 at tau 0.1 (all)
    a = _write_metrics_full(tmp_path / "a" / "BPO" / "metrics_full.csv",
                            {"BPO": [(0.1, 0.2, 0.9, 1.0), (0.2, 0.9, 0.6, 0.5)]})
    b = _write_metrics_full(tmp_path / "b" / "BPO" / "metrics_full.csv",
                            {"BPO": [(0.1, 0.6, 0.9, 1.0), (0.2, 0.9, 0.3, 0.8)]})
    assert list(prc.load_pr_points(a, "BPO", "unweighted").coverage) == [1.0, 0.5]
    curve = prc.mean_pr_curve([a, b], "BPO", "unweighted", "M")
    assert np.allclose(curve.run_fmax, [0.72, 0.72]) and list(curve.run_fmax_coverage) == [0.5, 1.0]
    assert np.allclose(curve.coverage, [1.0, 0.65])
    assert curve.fmax_point()[3] == 0.2 and curve.fmax_coverage() == pytest.approx(0.65)  # the mean curve peaks at 0.2

    fig, summary = prc.plot_pr_curve_grid({"M": ["*/{ontology}"]}, ontologies=["BPO"], variant="unweighted",
                                          root=tmp_path)
    plotting.plt.close(fig)
    row = summary.iloc[0]
    assert row.fmax_coverage_mean == pytest.approx(0.75)
    assert row.fmax_coverage_sd == pytest.approx(np.std([0.5, 1.0], ddof=1))
    assert row.curve_fmax_coverage == pytest.approx(0.65)


def test_coverage_is_left_out_when_the_file_has_none(tmp_path):
    pd.DataFrame(dict(ns="BPO", tau=[0.1, 0.2], pr=[0.3, 0.6], rc=[0.8, 0.4])).to_csv(tmp_path / "metrics_full.csv",
                                                                                     index=False)
    curve = prc.mean_pr_curve([tmp_path], "BPO", "unweighted", "M")
    assert len(curve.coverage) == 0 and len(curve.run_fmax_coverage) == 0 and np.isnan(curve.fmax_coverage())


def test_resolve_metrics_file_handles_structured_and_named_outputs(tmp_path):
    flat = _run(tmp_path / "flat" / "metrics_full.csv")
    structured = _run(tmp_path / "structured" / "all" / "metrics_full.csv")
    named = _run(tmp_path / "named" / "model_a_metrics_full.csv")
    assert prc.resolve_metrics_file(tmp_path / "flat") == flat
    assert prc.resolve_metrics_file(tmp_path / "structured") == structured
    assert prc.resolve_metrics_file(tmp_path / "named") == named
    _run(tmp_path / "named" / "model_b_metrics_full.csv")
    with pytest.raises(ValueError, match="several metrics_full"):
        prc.resolve_metrics_file(tmp_path / "named")


def test_expand_runs_formats_ontology_and_globs(tmp_path):
    for s in (2, 1):
        _run(tmp_path / f"seed{s}" / "BPO" / "All" / "metrics_full.csv")
    paths = prc.expand_runs("seed*/{ontology}/All", "BPO", root=tmp_path)
    assert paths == [tmp_path / "seed1" / "BPO" / "All", tmp_path / "seed2" / "BPO" / "All"]
    with pytest.raises(FileNotFoundError):
        prc.expand_runs("seed*/{ontology}/All", "MFO", root=tmp_path)
    with pytest.raises(ValueError, match="no ontology"):
        prc.expand_runs("seed*/{ontology}/All", None, root=tmp_path)


def test_default_styles_use_the_seaborn_default_palette():
    import seaborn as sns

    deep = sns.color_palette("deep")
    labels = [f"m{i}" for i in range(len(deep))]
    styles = prc.default_styles(labels)
    assert [styles[l]["color"] for l in labels] == list(deep)
    assert [styles[l]["linestyle"] for l in labels[:5]] == ["-", "--", "-.", ":", "-"]
    assert "linewidth" not in styles["m0"]  # the theme decides
    # explicit colours do not use up palette slots
    styles = prc.default_styles(labels + ["baseline"], {"baseline": {"color": "black", "linestyle": [4, 2]}})
    assert styles["baseline"]["color"] == "black" and styles["baseline"]["linestyle"] == (0, (4, 2))
    assert styles[labels[-1]]["color"] == deep[-1]
    # more series than the palette has colours: distinct hues instead of repeated colours
    many = prc.default_styles(labels + ["one more", "and another"])
    assert len({many[l]["color"] for l in many}) == len(many)


def test_default_styles_reject_unknown_keys_and_labels():
    with pytest.raises(ValueError, match="Unknown style keys for 'a': \\['ls'\\]"):
        prc.default_styles(["a"], {"a": {"ls": "--"}})
    with pytest.raises(ValueError, match="not plotted: \\['b'\\]"):
        prc.default_styles(["a"], {"b": {"color": "black"}})


def _grid_tree(root: Path) -> None:
    for ont in ("BPO", "MFO"):
        for s in (1, 2):
            _run(root / "test" / "model" / f"seed{s}" / ont / "All" / "metrics_full.csv", scale=0.5 + 0.2 * s, ns=(ont,))
            _run(root / "nk" / f"model_seed{s}" / ont / "metrics_full.csv", scale=0.4 + 0.2 * s, ns=(ont,))
        _run(root / "test" / "blast" / ont / "All" / "metrics_full.csv", ns=(ont,))
        _run(root / "nk" / "blast" / ont / "metrics_full.csv", ns=(ont,))


def test_plot_pr_curve_grid_writes_figures_and_summary(tmp_path):
    _grid_tree(tmp_path)
    models = {"BLAST": {"test": ["test/blast/{ontology}/All"], "NK": ["nk/blast/{ontology}"]},
              "Model": {"test": ["test/model/seed*/{ontology}/All"], "NK": ["nk/model_seed*/{ontology}"]}}
    out = tmp_path / "fig" / "pr.png"
    fig, summary = prc.plot_pr_curve_grid(models, ontologies=["BPO", "MFO"], root=tmp_path, output_path=out,
                                          legend_columns=[["BLAST"], ["Model"]])
    plotting.plt.close(fig)
    assert out.exists() and out.with_suffix(".pdf").exists()
    assert len(fig.axes) == 4
    assert len(summary) == 8 and set(summary.n_runs) == {1, 2}
    row = summary[(summary.model == "Model") & (summary.ontology == "BPO") & (summary.column == "test")].iloc[0]
    expected = [prc.load_pr_points(tmp_path / "test" / "model" / f"seed{s}" / "BPO" / "All", "BPO").f.max()
                for s in (1, 2)]
    assert row.fmax_mean == pytest.approx(np.mean(expected))
    assert row.fmax_sd == pytest.approx(np.std(expected, ddof=1))
    assert row.aupr_mean == pytest.approx(0.3)
    assert set(summary.n_proteins) == {8}  # weighted is the default variant
    # the test set heads each column; every panel names its ontology and protein count
    assert [ax.get_title() for ax in fig.axes] == ["test\nBPO (n=8)", "NK\nBPO (n=8)", "MFO (n=8)", "MFO (n=8)"]


def test_plot_pr_curve_grid_checks_how_models_give_their_runs(tmp_path):
    _grid_tree(tmp_path)
    per_column = {"test": ["test/model/seed*/{ontology}/All"], "NK": ["nk/model_seed*/{ontology}"]}
    kwargs = dict(ontologies=["BPO"], root=tmp_path)
    open_figures = plotting.plt.get_fignums()
    with pytest.raises(ValueError, match="lists for \\['BLAST'\\] and mappings for \\['Model'\\]"):
        prc.plot_pr_curve_grid({"BLAST": ["test/blast/{ontology}/All"], "Model": per_column}, **kwargs)
    with pytest.raises(ValueError, match="'Model' has runs for \\['NK'\\], not among the columns \\['test'\\]"):
        prc.plot_pr_curve_grid({"Model": per_column}, columns=["test"], **kwargs)
    with pytest.raises(ValueError, match="No model has runs for the columns \\['LK'\\]"):
        prc.plot_pr_curve_grid({"Model": per_column}, columns=["test", "NK", "LK"], **kwargs)
    with pytest.raises(ValueError, match="needs a {column: patterns} mapping"):
        prc.plot_pr_curve_grid({"BLAST": ["test/blast/{ontology}/All"]}, columns=["test", "NK"], **kwargs)
    with pytest.raises(ValueError, match="Unknown variant 'weigthed'"):
        prc.plot_pr_curve_grid({"Model": per_column}, variant="weigthed", **kwargs)
    with pytest.raises(FileNotFoundError):
        prc.plot_pr_curve_grid({"Model": ["test/model/seed*/{ontology}/All"]}, ontologies=["CCO"], root=tmp_path)
    assert plotting.plt.get_fignums() == open_figures  # no figure is made before the inputs are checked and loaded


def test_plot_pr_curve_grid_takes_columns_from_all_models(tmp_path):
    _grid_tree(tmp_path)
    models = {"BLAST": {"test": ["test/blast/{ontology}/All"]},  # not evaluated on NK
              "Model": {"test": ["test/model/seed*/{ontology}/All"], "NK": ["nk/model_seed*/{ontology}"]}}
    fig, summary = prc.plot_pr_curve_grid(models, ontologies=["BPO"], variant="unweighted", root=tmp_path)
    plotting.plt.close(fig)
    assert len(fig.axes) == 2
    assert set(summary.column) == {"test", "NK"} and len(summary) == 3


def test_plot_pr_curve_grid_leaves_matplotlib_settings_as_they_were(tmp_path):
    _grid_tree(tmp_path)
    before = dict(plotting.plt.rcParams)
    fig, _ = prc.plot_pr_curve_grid({"BLAST": ["test/blast/{ontology}/All"]}, ontologies=["BPO"], root=tmp_path,
                                    axes_style="whitegrid", title="Test set", output_path=tmp_path / "fig.png")
    plotting.plt.close(fig)
    assert dict(plotting.plt.rcParams) == before
    assert fig.legends[0].get_title().get_text() == "Test set"  # the title heads the legend above the panels


def test_cli_plot_pr_curves_from_spec(tmp_path):
    _grid_tree(tmp_path)
    spec = tmp_path / "spec.yaml"
    spec.write_text(
        "variant: unweighted\nontologies: [BPO, MFO]\ncolumns: [test, NK]\nroot: .\n"
        "models:\n"
        "  - label: BLAST\n    style: {color: '#0b0b0b', linestyle: [4, 2], marker: D}\n"
        "    runs: {test: ['test/blast/{ontology}/All'], NK: ['nk/blast/{ontology}']}\n"
        "  - label: Model\n    runs: {test: ['test/model/seed*/{ontology}/All'], NK: ['nk/model_seed*/{ontology}']}\n"
    )
    out = tmp_path / "out" / "fig.pdf"
    result = CliRunner().invoke(cli, ["plot-pr-curves", "--spec", str(spec), "-o", str(out)])
    assert result.exit_code == 0, result.output
    assert out.exists() and out.with_suffix(".png").exists()
    summary = pd.read_csv(tmp_path / "out" / "fig_summary.csv")
    assert set(summary.variant) == {"unweighted"} and len(summary) == 8


def test_cli_plot_pr_curves_from_run_options(tmp_path, monkeypatch):
    _grid_tree(tmp_path)
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(cli, ["plot-pr-curves", "--run", "Model=test/model/seed*/{ontology}/All",
                                      "--run", "BLAST=test/blast/{ontology}/All", "--ontology", "BPO",
                                      "--ontology", "MFO", "-o", "pr.png"])
    assert result.exit_code == 0, result.output
    summary = pd.read_csv(tmp_path / "pr_summary.csv")
    assert set(summary.variant) == {"weighted"} and len(summary) == 4
    bad = CliRunner().invoke(cli, ["plot-pr-curves", "-o", "x.png"])
    assert bad.exit_code != 0 and "--spec" in bad.output
    # --run options with the same label add up to one model
    result = CliRunner().invoke(cli, ["plot-pr-curves", "--run", "Model=test/model/seed1/{ontology}/All",
                                      "--run", "Model=test/model/seed2/{ontology}/All", "--ontology", "BPO",
                                      "-o", "two.png"])
    assert result.exit_code == 0, result.output
    assert list(pd.read_csv(tmp_path / "two_summary.csv").n_runs) == [2]


@pytest.mark.parametrize("spec, message", [
    ("variant: weigthed\nmodels:\n  - {label: A, runs: ['x/{ontology}']}\n", "Unknown variant 'weigthed'"),
    ("models:\n  - {runs: ['x/{ontology}']}\n", "models[1] needs 'label' and 'runs'"),
    ("models:\n  - {label: A}\n", "models[1] needs 'label' and 'runs'"),
    ("models:\n  - {label: A, runs: [x], colour: red}\n", "unknown keys ['colour']"),
    ("models:\n  - {label: A, runs: [x]}\n  - {label: A, runs: [y]}\n", "used by more than one model"),
    ("ontologys: [BPO]\nmodels:\n  - {label: A, runs: [x]}\n", "unknown keys ['ontologys']"),
    ("models: []\n", "'models' must be a non-empty list"),
    ("models: [unclosed\n", "is not valid YAML"),
    ("models:\n  - {label: A, runs: ['missing/{ontology}']}\n", "Pattern matched no results"),
])
def test_cli_plot_pr_curves_reports_spec_mistakes_without_a_traceback(tmp_path, spec, message):
    path = tmp_path / "spec.yaml"
    path.write_text(spec)
    result = CliRunner().invoke(cli, ["plot-pr-curves", "--spec", str(path), "-o", str(tmp_path / "fig.png")])
    assert result.exit_code == 1 and isinstance(result.exception, SystemExit)
    assert result.output.startswith("Error: ") and message in result.output
    assert not (tmp_path / "fig.png").exists()


def test_load_pr_spec_reads_single_values_and_names_as_text(tmp_path):
    path = tmp_path / "spec.yaml"
    path.write_text("ontologies: BPO\ncolumns: [2019, 2023]\npanel_width: 3\n"
                    "models:\n  - label: A\n    runs: {2019: 'a/{ontology}', 2023: ['b/{ontology}']}\n")
    kwargs = prc.load_pr_spec(path)
    assert kwargs["ontologies"] == ["BPO"] and kwargs["columns"] == ["2019", "2023"]
    assert kwargs["models"] == {"A": {"2019": ["a/{ontology}"], "2023": ["b/{ontology}"]}}
    assert kwargs["panel_width"] == 3.0 and kwargs["root"] == tmp_path.resolve()


def test_plot_pr_curves_handles_more_models_than_the_palette_has_colours(tmp_path):
    for k in range(12):
        _run(tmp_path / f"model_{k:02d}_metrics_full.csv", ns=("MFO",))
    out = tmp_path / "plots" / "pr.png"
    plotting.plot_pr_curves(tmp_path, ontologies=["MFO"], output_path=out)
    plotting.plt.close("all")
    assert out.exists()
    with pytest.raises(ValueError, match="Unknown variant"):
        plotting.plot_pr_curves(tmp_path, ontologies=["MFO"], output_path=out, variant="weigthed")


def test_generate_plots_for_bin_adds_weighted_curves_when_available(tmp_path):
    _run(tmp_path / "metrics_full.csv", ns=("MFO",))
    saved = {}
    plotting._generate_plots_for_bin(tmp_path, tmp_path / "plots", saved, "")
    plotting.plt.close("all")
    assert (tmp_path / "plots" / "pr_curves_MFO.png").exists()
    assert (tmp_path / "plots" / "pr_curves_weighted_MFO.png").exists()
    assert "pr_curves_weighted_MFO" in saved


def test_plot_pr_curve_grid_rejects_bad_legend_columns(tmp_path):
    _grid_tree(tmp_path)
    models = {"BLAST": ["test/blast/{ontology}/All"], "Model": ["test/model/seed*/{ontology}/All"]}
    with pytest.raises(ValueError, match="unknown: \\['Mod'\\], missing: \\['Model'\\]"):
        prc.plot_pr_curve_grid(models, ontologies=["BPO"], root=tmp_path, legend_columns=[["BLAST"], ["Mod"]])
    plotting.plt.close("all")
