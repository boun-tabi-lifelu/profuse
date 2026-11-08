"""Precision-recall curves from saved evaluation results (``metrics_full.csv``).

The evaluator writes one row per ontology and decision threshold ``tau`` to ``metrics_full.csv``. A precision-recall
curve is the sequence of (recall, precision) points over ``tau``, using the CAFA protein-centric definitions:
precision is averaged over the proteins with at least one prediction at ``tau``, recall over all evaluated proteins.
Three variants exist, matching the evaluator's metric families:

* ``unweighted``: ``rc``/``pr`` (F_max = max ``f``);
* ``weighted``: IA-weighted ``rc_w``/``pr_w`` (F_max,w = max ``f_w``); written only when an IA file is given;
* ``micro``: micro-averaged ``rc_micro``/``pr_micro`` (max ``f_micro``).

Repeated runs of one model (for example, seeds) are summarised by the per-threshold mean of precision and of recall,
over the thresholds at which every run still covers at least one protein. Each run is scored separately; predictions
are never averaged. The per-run F_max values are kept, so the mean and standard deviation of the per-run scores
(the numbers usually reported in tables) can be printed next to the figure. The marker drawn on a curve is the point
of maximum F on that (mean) curve.

Use :func:`plot_pr_curve_grid` from Python, or ``profuse plot-pr-curves`` from the command line (a YAML spec or
repeated ``--run LABEL=PATTERN`` options).
"""

from __future__ import annotations

import glob
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

PathLike = Union[str, Path]


@dataclass(frozen=True)
class PRVariant:
    """Column names and axis labels of one precision-recall variant in ``metrics_full.csv``."""

    recall: str
    precision: str
    f: str
    coverage: str
    aupr: Optional[str]
    recall_label: str
    precision_label: str
    fmax_label: str


VARIANTS: Dict[str, PRVariant] = {
    "unweighted": PRVariant("rc", "pr", "f", "cov", "aupr", "Recall", "Precision", "F_max"),
    "weighted": PRVariant("rc_w", "pr_w", "f_w", "cov_w", "aupr_w", "Recall (IA-weighted)",
                          "Precision (IA-weighted)", "F_max,w"),
    "micro": PRVariant("rc_micro", "pr_micro", "f_micro", "cov", None, "Recall (micro)", "Precision (micro)",
                       "F_max (micro)"),
}

# Categorical slots in fixed order (never cycled), validated for colour-vision deficiency on adjacent pairs.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
# Secondary encoding, so that series stay distinguishable beyond colour alone.
LINESTYLES = ["-", (0, (4, 1.6)), (0, (1.4, 1.4)), (0, (5, 1.5, 1.5, 1.5))]
MARKERS = ["o", "^", "s", "D", "v", "P", "X", "h"]
INK, INK2, GRID, ISO = "#0b0b0b", "#52514e", "#e4e3df", "#b9b8b3"
DEFAULT_ISOLINES = (0.2, 0.4, 0.6, 0.8)
_NAMED_DASHES = {"solid": "-", "dashed": "--", "dotted": ":", "dashdot": "-."}


@dataclass
class PRCurve:
    """A precision-recall curve, possibly the per-threshold mean of several runs."""

    label: str
    tau: np.ndarray
    recall: np.ndarray
    precision: np.ndarray
    run_fmax: np.ndarray
    run_aupr: np.ndarray = field(default_factory=lambda: np.array([]))
    n_proteins: Optional[int] = None
    sources: List[Path] = field(default_factory=list)

    @property
    def n_runs(self) -> int:
        return len(self.run_fmax)

    @property
    def f(self) -> np.ndarray:
        denom = self.recall + self.precision
        return np.where(denom > 0, 2 * self.recall * self.precision / np.where(denom > 0, denom, 1.0), 0.0)

    def fmax_point(self) -> Tuple[float, float, float, float]:
        """(recall, precision, F, tau) at the maximum F of this curve."""
        i = int(np.argmax(self.f))
        return float(self.recall[i]), float(self.precision[i]), float(self.f[i]), float(self.tau[i])


def resolve_metrics_file(path: PathLike) -> Path:
    """Return the ``metrics_full.csv`` for a results directory or file.

    A directory may hold ``metrics_full.csv`` directly, in an ``all/`` subdirectory (structured output), or as a single
    ``<model>_metrics_full.csv``.
    """
    path = Path(path)
    if path.is_file():
        return path
    if not path.is_dir():
        raise FileNotFoundError(f"No such results directory or metrics file: {path}")
    for directory in (path, path / "all"):
        if (directory / "metrics_full.csv").is_file():
            return directory / "metrics_full.csv"
        named = sorted(directory.glob("*_metrics_full.csv")) if directory.is_dir() else []
        if len(named) == 1:
            return named[0]
        if len(named) > 1:
            raise ValueError(f"{directory} holds several metrics_full files ({[p.name for p in named]}); "
                             "pass one of them explicitly")
    raise FileNotFoundError(f"No metrics_full.csv in {path} or {path / 'all'}")


def expand_runs(patterns: Union[PathLike, Sequence[PathLike]], ontology: Optional[str] = None,
                root: Optional[PathLike] = None) -> List[Path]:
    """Expand result-directory patterns into sorted paths.

    Patterns may contain ``{ontology}`` (replaced by ``ontology``) and shell globs (``seed*``). Relative patterns are
    resolved against ``root`` when given. A pattern that matches nothing raises ``FileNotFoundError``.
    """
    if isinstance(patterns, (str, Path)):
        patterns = [patterns]
    paths: List[Path] = []
    for pattern in patterns:
        text = str(pattern)
        if ontology is not None:
            text = text.replace("{ontology}", ontology)
        elif "{ontology}" in text:
            raise ValueError(f"Pattern {pattern!r} uses {{ontology}} but no ontology was given")
        if root is not None and not Path(text).is_absolute():
            text = str(Path(root) / text)
        matches = sorted(Path(p) for p in glob.glob(text)) if glob.has_magic(text) else [Path(text)]
        matches = [m for m in matches if m.exists()]
        if not matches:
            raise FileNotFoundError(f"Pattern matched no results: {text}")
        paths.extend(matches)
    return paths


def load_pr_points(path: PathLike, ontology: Optional[str] = None, variant: str = "weighted") -> pd.DataFrame:
    """Read one run's curve: columns ``tau``, ``recall``, ``precision``, ``f``, plus ``n`` (evaluated proteins) and
    ``aupr`` when the file has them.

    Thresholds at which no protein has a prediction (coverage 0) are dropped, as precision is undefined there.
    """
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; choose one of {sorted(VARIANTS)}")
    v = VARIANTS[variant]
    file = resolve_metrics_file(path)
    df = pd.read_csv(file)
    if "ns" in df.columns:
        if ontology is not None:
            df = df[df["ns"] == ontology]
        elif df["ns"].nunique() > 1:
            raise ValueError(f"{file} holds several ontologies ({sorted(df['ns'].unique())}); pass ontology=")
    if df.empty:
        raise ValueError(f"No rows for ontology {ontology!r} in {file}")
    missing = [c for c in ("tau", v.recall, v.precision) if c not in df.columns]
    if missing:
        hint = " (weighted columns are written only when the evaluation used an IA file)" if variant == "weighted" else ""
        raise ValueError(f"{file} lacks {missing} for the {variant} variant{hint}")
    if v.coverage in df.columns:
        df = df[df[v.coverage] > 0]
    df = df.dropna(subset=[v.recall, v.precision]).sort_values("tau")
    out = pd.DataFrame({"tau": df["tau"].round(6).to_numpy(), "recall": df[v.recall].to_numpy(dtype=float),
                        "precision": df[v.precision].to_numpy(dtype=float)})
    if v.f in df.columns:
        out["f"] = df[v.f].to_numpy(dtype=float)
    else:
        denom = out.recall + out.precision
        out["f"] = np.where(denom > 0, 2 * out.recall * out.precision / denom.where(denom > 0, 1.0), 0.0)
    if {"n", "cov"} <= set(df.columns):
        # `n` counts the proteins covered at tau and cov = n / evaluated proteins, so n / cov is the test-set size
        out["n"] = np.rint(df["n"].to_numpy(dtype=float) / df["cov"].to_numpy(dtype=float)).astype(int)
    if v.aupr is not None and v.aupr in df.columns:
        out["aupr"] = df[v.aupr].to_numpy(dtype=float)
    return out.reset_index(drop=True)


def mean_pr_curve(paths: Sequence[PathLike], ontology: Optional[str] = None, variant: str = "weighted",
                  label: str = "") -> PRCurve:
    """Per-threshold mean curve over runs, on the thresholds every run covers; keeps each run's F_max."""
    if not paths:
        raise ValueError(f"No runs given for {label!r}")
    points = [load_pr_points(p, ontology, variant) for p in paths]
    joined = None
    for i, pts in enumerate(points):
        part = pts.set_index("tau")[["recall", "precision"]].add_suffix(f"_{i}")
        joined = part if joined is None else joined.join(part, how="inner")
    if joined is None or joined.empty:
        raise ValueError(f"The runs of {label!r} share no threshold with coverage > 0")
    recall = joined[[f"recall_{i}" for i in range(len(points))]].mean(axis=1).to_numpy()
    precision = joined[[f"precision_{i}" for i in range(len(points))]].mean(axis=1).to_numpy()
    n_values = {int(pts["n"].iloc[0]) for pts in points if "n" in pts.columns and len(pts)}
    return PRCurve(label=label, tau=joined.index.to_numpy(dtype=float), recall=recall, precision=precision,
                   run_fmax=np.array([pts["f"].max() for pts in points]),
                   run_aupr=np.array([pts["aupr"].iloc[0] for pts in points if "aupr" in pts.columns]),
                   n_proteins=n_values.pop() if len(n_values) == 1 else None,
                   sources=[resolve_metrics_file(p) for p in paths])


def _linestyle(value):
    if isinstance(value, (list, tuple)):  # a dash sequence such as [4, 2] or (0, [4, 2])
        if len(value) == 2 and isinstance(value[1], (list, tuple)):
            return (value[0], tuple(value[1]))
        return (0, tuple(value))
    return _NAMED_DASHES.get(value, value)


def default_styles(labels: Sequence[str], overrides: Optional[Mapping[str, Mapping]] = None) -> Dict[str, dict]:
    """Assign colour, dash pattern and marker in fixed order; ``overrides`` (label -> style keys) win.

    Colours are never cycled: more than ``len(PALETTE)`` series without explicit colours raise ``ValueError``.
    """
    overrides = overrides or {}
    styles: Dict[str, dict] = {}
    slot = 0
    for i, label in enumerate(labels):
        given = dict(overrides.get(label, {}))
        if "color" not in given:
            if slot >= len(PALETTE):
                raise ValueError(f"More than {len(PALETTE)} series without explicit colours; give styles, fold "
                                 "series together, or split the figure")
            given["color"] = PALETTE[slot]
            slot += 1
        style = {"color": given["color"], "linestyle": _linestyle(given.get("linestyle", LINESTYLES[i % len(LINESTYLES)])),
                 "marker": given.get("marker", MARKERS[i % len(MARKERS)]),
                 "linewidth": float(given.get("linewidth", 1.2))}
        styles[label] = style
    return styles


def draw_pr_panel(ax: plt.Axes, curves: Sequence[PRCurve], styles: Mapping[str, dict], *,
                  isolines: Sequence[float] = DEFAULT_ISOLINES, mark_fmax: bool = True) -> None:
    """Draw curves with iso-F lines on ``ax`` (axes limited to the unit square)."""
    r = np.linspace(0.005, 1, 400)
    for fv in isolines:
        p = fv * r / (2 * r - fv)
        ok = (p > 0) & (p <= 1) & (r >= fv / 2)
        ax.plot(r[ok], p[ok], color=ISO, lw=0.5, zorder=1)
        ax.text(0.985, fv / (2 - fv), f"F={fv:.1f}".replace("0.", "."), fontsize="x-small", color=INK2, ha="right",
                va="center", zorder=2, bbox=dict(fc="white", ec="none", pad=0.4))
    for curve in curves:
        st = styles[curve.label]
        ax.plot(curve.recall, curve.precision, color=st["color"], ls=st["linestyle"], lw=st["linewidth"], zorder=3,
                solid_capstyle="round")
        if mark_fmax and len(curve.recall):
            rc, pr, _, _ = curve.fmax_point()
            ax.plot(rc, pr, marker=st["marker"], ms=4.6, color=st["color"], mec="white", mew=0.7, ls="none", zorder=4)
    ticks = [0, 0.25, 0.5, 0.75, 1]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(["0", ".25", ".5", ".75", "1"])
    ax.set_yticklabels(["0", ".25", ".5", ".75", "1"])
    ax.grid(color=GRID, lw=0.5, zorder=0)
    ax.tick_params(length=2)


def _legend_handles(labels: Sequence[str], styles: Mapping[str, dict]) -> List[Line2D]:
    return [Line2D([], [], color=styles[lab]["color"], ls=styles[lab]["linestyle"], lw=styles[lab]["linewidth"] + 0.2,
                   marker=styles[lab]["marker"], ms=4.4, mec="white", mew=0.6, label=lab) for lab in labels]


_PAPER_RC = {"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": INK2, "axes.linewidth": 0.6,
             "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
             "axes.labelcolor": INK, "text.color": INK, "axes.titlesize": 7, "axes.labelsize": 7.5,
             "legend.fontsize": 7, "pdf.fonttype": 42,  # explicit: profuse.evaluation.plotting sets larger globals
             "axes.grid": False, "axes.facecolor": "white", "figure.facecolor": "white"}


def plot_pr_curve_grid(
    models: Mapping[str, Union[Sequence[PathLike], Mapping[str, Sequence[PathLike]]]],
    *,
    ontologies: Sequence[str] = ("BPO", "CCO", "MFO"),
    columns: Optional[Sequence[str]] = None,
    variant: str = "weighted",
    styles: Optional[Mapping[str, Mapping]] = None,
    legend_columns: Optional[Sequence[Sequence[Optional[str]]]] = None,
    root: Optional[PathLike] = None,
    title: Optional[str] = None,
    panel_width: float = 2.4,
    isolines: Sequence[float] = DEFAULT_ISOLINES,
    output_path: Optional[PathLike] = None,
) -> Tuple[plt.Figure, pd.DataFrame]:
    """Plot mean precision-recall curves for several models across ontologies (and test sets).

    Args:
        models: label -> run patterns (single test set), or label -> {column: run patterns}. A pattern is a results
            directory or ``metrics_full.csv`` file and may contain ``{ontology}`` and shell globs (one match per run,
            e.g. ``scores/model/seed*/{ontology}/All``).
        ontologies: ontologies to plot; panel rows when there are several columns, otherwise panels in one row.
        columns: test-set columns, in order (default: the keys of the first model's mapping, or a single column).
        variant: ``"weighted"`` (IA-weighted), ``"unweighted"`` or ``"micro"``.
        styles: optional label -> {color, linestyle, marker, linewidth} overrides.
        legend_columns: optional legend layout, a list of legend columns, each a list of labels (``None`` = blank).
        root: base directory for relative patterns.
        output_path: if given, writes ``.png`` and ``.pdf`` siblings.

    Returns:
        The figure and a summary table with, per model/ontology/column: number of runs and proteins, mean and SD of
        the per-run F_max (and AUPR when available), and the max-F point of the plotted mean curve.
    """
    labels = list(models)
    if not labels:
        raise ValueError("No models to plot")
    first = models[labels[0]]
    grid_mode = isinstance(first, Mapping)
    if columns is None:
        columns = list(first) if grid_mode else [""]
    columns = list(columns)
    style_map = default_styles(labels, styles)
    v = VARIANTS[variant]

    if len(columns) == 1:
        nrows, ncols = 1, len(ontologies)
        cells = [(0, j, ont, columns[0]) for j, ont in enumerate(ontologies)]
    else:
        nrows, ncols = len(ontologies), len(columns)
        cells = [(i, j, ont, col) for i, ont in enumerate(ontologies) for j, col in enumerate(columns)]

    rows: List[dict] = []
    with plt.rc_context(_PAPER_RC):
        fig, axes = plt.subplots(nrows, ncols, figsize=(panel_width * ncols, panel_width * nrows + 0.75),
                                 sharex=True, sharey=True, squeeze=False)
        for i, j, ont, col in cells:
            curves = []
            for label in labels:
                spec = models[label]
                patterns = spec.get(col) if isinstance(spec, Mapping) else spec
                if not patterns:
                    continue  # model not evaluated on this test set
                curve = mean_pr_curve(expand_runs(patterns, ont, root), ont, variant, label)
                curves.append(curve)
                rc, pr, fbest, tau = curve.fmax_point()
                rows.append(dict(model=label, ontology=ont, column=col, variant=variant, n_runs=curve.n_runs,
                                 n_proteins=curve.n_proteins, fmax_mean=float(np.mean(curve.run_fmax)),
                                 fmax_sd=float(np.std(curve.run_fmax, ddof=1)) if curve.n_runs > 1 else np.nan,
                                 aupr_mean=float(np.mean(curve.run_aupr)) if len(curve.run_aupr) else np.nan,
                                 aupr_sd=float(np.std(curve.run_aupr, ddof=1)) if len(curve.run_aupr) > 1 else np.nan,
                                 curve_fmax=fbest, curve_fmax_recall=rc, curve_fmax_precision=pr, curve_fmax_tau=tau))
            ax = axes[i, j]
            draw_pr_panel(ax, curves, style_map, isolines=isolines)
            n = {c.n_proteins for c in curves}
            n_txt = f" (n={n.pop()})" if len(n) == 1 and None not in n else ""
            ax.set_title(" · ".join(x for x in (ont, col) if x) + n_txt, loc="left")
            if i == nrows - 1:
                ax.set_xlabel(v.recall_label)
            if j == 0:
                ax.set_ylabel(v.precision_label)
        if legend_columns:
            placed = [lab for colm in legend_columns for lab in colm if lab]
            unknown = sorted(set(placed) - set(labels))
            missing = [lab for lab in labels if lab not in placed]
            if unknown or missing:
                raise ValueError(f"legend_columns must list each model once; unknown: {unknown}, missing: {missing} "
                                 "(in YAML, quote labels that contain commas)")
            blank = Line2D([], [], color="none", label=" ")
            depth = max(len(c) for c in legend_columns)
            handles_by_label = {h.get_label(): h for h in _legend_handles(labels, style_map)}
            handles = [handles_by_label[lab] if lab else blank
                       for colm in legend_columns for lab in list(colm) + [None] * (depth - len(colm))]
            ncol_legend = len(legend_columns)
        else:
            handles = _legend_handles(labels, style_map)
            ncol_legend = min(4, len(handles))
        legend_rows = 1 + (len(handles) - 1) // ncol_legend
        top = 1 - (0.12 + 0.17 * legend_rows) / fig.get_figheight()
        fig.legend(handles=handles, loc="upper center", ncol=ncol_legend, frameon=False, bbox_to_anchor=(0.5, 1.0),
                   handlelength=2.6, columnspacing=1.3, handletextpad=0.5)
        if title:
            fig.suptitle(title, y=1.04)
        fig.tight_layout(rect=(0, 0, 1, top), h_pad=1.1, w_pad=0.4)
        summary = pd.DataFrame(rows)
        if output_path is not None:
            from profuse.evaluation.plotting import _save_figure_outputs  # avoid a circular import at module load

            _save_figure_outputs(fig, output_path, label=f"{variant} PR curves")
    return fig, summary


def load_pr_spec(path: PathLike) -> dict:
    """Read a YAML figure spec for :func:`plot_pr_curve_grid` and return its keyword arguments.

    Format::

        variant: weighted                 # weighted | unweighted | micro
        ontologies: [BPO, CCO, MFO]
        columns: [profuse-cafa5 test, CAFA 5 NK]   # omit for a single test set
        root: ../outputs                  # optional; relative to this file (default: this file's directory)
        legend_columns: [[BLASTp], [Model A, Model B]]   # optional legend layout
        models:
          - label: BLASTp
            style: {color: "#0b0b0b", linestyle: [4, 2], marker: D}   # optional
            runs:                         # column -> patterns (or a plain list for a single test set)
              profuse-cafa5 test: ["scores/blastp/single/{ontology}/All"]
              CAFA 5 NK: ["nk/blast/{ontology}"]
          - label: Model A
            runs:
              profuse-cafa5 test: ["scores/model_a/seed*/{ontology}/All"]
              CAFA 5 NK: ["nk/model_a_seed*/{ontology}"]

    Quote patterns that contain ``{ontology}``: inside ``[...]`` YAML would otherwise read ``{`` as a mapping.
    """
    import yaml

    path = Path(path)
    spec = yaml.safe_load(path.read_text()) or {}
    entries = spec.get("models")
    if not entries:
        raise ValueError(f"{path}: 'models' is empty")
    models: Dict[str, Union[List[str], Dict[str, List[str]]]] = {}
    styles: Dict[str, dict] = {}
    for entry in entries:
        label = entry["label"]
        runs = entry["runs"]
        if isinstance(runs, Mapping):
            models[label] = {str(k): ([v] if isinstance(v, str) else list(v)) for k, v in runs.items()}
        else:
            models[label] = [runs] if isinstance(runs, str) else list(runs)
        if entry.get("style"):
            styles[label] = dict(entry["style"])
    root = spec.get("root")
    root = (path.parent / root) if root is not None else path.parent
    kwargs = dict(models=models, styles=styles, root=root.resolve())
    for key in ("variant", "ontologies", "columns", "legend_columns", "title", "panel_width", "isolines"):
        if key in spec:
            kwargs[key] = spec[key]
    return kwargs
