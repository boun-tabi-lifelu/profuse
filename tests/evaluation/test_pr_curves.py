from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from profuse.cli import cli
from profuse.evaluation import plotting
from profuse.evaluation import pr_curves as prc


def _write_metrics_full(path: Path, rows_by_ns: dict, *, weighted: bool = True) -> Path:
    """rows_by_ns: ns -> list of (tau, pr, rc, cov) tuples; weighted columns are a fixed transform of the unweighted."""
    records = []
    for ns, rows in rows_by_ns.items():
        for tau, pr, rc, cov in rows:
            f = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
            rec = dict(n=round(10 * cov), ns=ns, tau=tau, pr=pr, rc=rc, f=f, cov=cov, pr_micro=pr, rc_micro=rc, f_micro=f,
                       aupr=0.4)
            if weighted:
                prw, rcw = pr * 0.9, rc * 0.8
                rec.update(pr_w=prw, rc_w=rcw, f_w=2 * prw * rcw / (prw + rcw) if prw + rcw else 0.0, cov_w=cov,
                           aupr_w=0.3)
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


def test_default_styles_never_cycle_colours():
    labels = [f"m{i}" for i in range(len(prc.PALETTE))]
    styles = prc.default_styles(labels)
    assert [styles[l]["color"] for l in labels] == prc.PALETTE
    with pytest.raises(ValueError, match="explicit colours"):
        prc.default_styles(labels + ["one more"])
    styles = prc.default_styles(labels + ["baseline"], {"baseline": {"color": "#0b0b0b", "linestyle": [4, 2]}})
    assert styles["baseline"]["color"] == "#0b0b0b" and styles["baseline"]["linestyle"] == (0, (4, 2))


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
