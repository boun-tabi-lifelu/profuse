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
repeated ``--run LABEL=PATTERN`` options). Figures use seaborn's default theme in its ``paper`` context.
"""

from __future__ import annotations

import glob
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D

from profuse.evaluation.plotting import _save_figure_outputs

logger = logging.getLogger(__name__)
# fontTools logs every step of subsetting a font at INFO level when a PDF with embedded TrueType fonts is saved
logging.getLogger("fontTools").setLevel(logging.WARNING)

PathLike = Union[str, Path]


@dataclass(frozen=True)
class PRVariant:
    """Column names and axis labels of one precision-recall variant in ``metrics_full.csv``."""

    recall: str
    precision: str
    f: str
    count: str  # proteins with a prediction at tau
    coverage: str  # count / evaluated proteins
    aupr: Optional[str]
    recall_label: str
    precision_label: str
    fmax_label: str


# The weighted metrics are scored on the proteins with a positive-IA ground-truth term, which the evaluator counts
# separately (n_w, cov_w); the micro-averaged metrics use the unweighted protein set.
VARIANTS: Dict[str, PRVariant] = {
    "unweighted": PRVariant("rc", "pr", "f", "n", "cov", "aupr", "Recall", "Precision", "F_max"),
    "weighted": PRVariant("rc_w", "pr_w", "f_w", "n_w", "cov_w", "aupr_w", "Recall (IA-weighted)",
                          "Precision (IA-weighted)", "F_max,w"),
    "micro": PRVariant("rc_micro", "pr_micro", "f_micro", "n", "cov", None, "Recall (micro)", "Precision (micro)",
                       "F_max (micro)"),
}

# Dash patterns and markers repeat in this order, so that series stay distinguishable without colour.
LINESTYLES = ["-", "--", "-.", ":"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
STYLE_KEYS = ("color", "linestyle", "marker", "linewidth")
DEFAULT_ISOLINES = (0.2, 0.4, 0.6, 0.8)
COVERAGE_DECIMALS = 4  # metrics_full.csv is written with float_format="%.4f"


def get_variant(variant: str) -> PRVariant:
    """Look up a precision-recall variant by name; an unknown name raises ``ValueError``."""
    if not isinstance(variant, str) or variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; choose one of {sorted(VARIANTS)}")
    return VARIANTS[variant]


@dataclass
class PRCurve:
    """A precision-recall curve, possibly the per-threshold mean of several runs.

    ``coverage`` is the fraction of evaluated proteins with a prediction at each threshold (the proteins precision
    is averaged over), and ``run_fmax_coverage`` each run's coverage at its own F_max threshold; both are empty when
    the files give no coverage.
    """

    label: str
    tau: np.ndarray
    recall: np.ndarray
    precision: np.ndarray
    run_fmax: np.ndarray
    run_aupr: np.ndarray = field(default_factory=lambda: np.array([]))
    n_proteins: Optional[int] = None
    sources: List[Path] = field(default_factory=list)
    coverage: np.ndarray = field(default_factory=lambda: np.array([]))
    run_fmax_coverage: np.ndarray = field(default_factory=lambda: np.array([]))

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

    def fmax_coverage(self) -> float:
        """Coverage at the maximum F of this curve; NaN when the files give no coverage."""
        return float(self.coverage[int(np.argmax(self.f))]) if len(self.coverage) else float("nan")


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
    resolved against ``root`` when given. A pattern that matches nothing raises ``FileNotFoundError``; a path matched
    by several patterns is kept once.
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
        paths.extend(m for m in matches if m not in paths)
    return paths


def evaluated_proteins(count: Sequence[float], coverage: Sequence[float]) -> Optional[int]:
    """Number of evaluated proteins behind per-threshold ``count`` and ``coverage`` columns.

    ``coverage = count / evaluated`` at every threshold, but the file stores coverage rounded to
    ``COVERAGE_DECIMALS`` places, so one row only bounds the answer; on a test set of more than about 10,000
    proteins ``count / coverage`` of a single row can be off by a protein or more. Each row bounds ``evaluated``
    between ``count / (coverage + h)`` and ``count / (coverage - h)``, with ``h`` half a unit in the last stored place.
    The integer that fits every row is returned (the one nearest to the estimate of the row with the highest count,
    if several fit). If no integer fits every row (coverage stored at another precision), that single-row estimate is
    returned. ``None`` when no row has a positive count and coverage.
    """
    count = np.asarray(count, dtype=float)
    coverage = np.asarray(coverage, dtype=float)
    ok = np.isfinite(count) & np.isfinite(coverage) & (count > 0) & (coverage > 0)
    if not ok.any():
        return None
    count, coverage = count[ok], coverage[ok]
    half = 0.5 * 10.0 ** -COVERAGE_DECIMALS
    top = int(np.argmax(count))
    estimate = count[top] / coverage[top]
    low = max(float(np.max(count / (coverage + half))), float(count[top]))  # coverage <= 1
    high = float(np.min(np.divide(count, coverage - half, out=np.full_like(count, np.inf), where=coverage > half)))
    fits = np.arange(np.ceil(low - 1e-6), np.floor(high + 1e-6) + 1)
    if not len(fits):
        return int(np.rint(estimate))
    return int(fits[np.argmin(np.abs(fits - estimate))])


def load_pr_points(path: PathLike, ontology: Optional[str] = None, variant: str = "weighted") -> pd.DataFrame:
    """Read one run's curve: columns ``tau``, ``recall``, ``precision``, ``f``, plus ``coverage``, ``n`` and ``aupr``
    when the file has them. ``coverage`` is the fraction of the scored proteins with a prediction at tau, and ``n``
    the number of proteins the variant is scored on (constant over the rows): for the weighted variant, the proteins
    with a positive-IA ground-truth term.

    Thresholds at which no protein has a prediction (coverage 0) are dropped, as precision is undefined there.
    """
    v = get_variant(variant)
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
        hint = (" (weighted columns are written only when the evaluation used an IA file; choose the unweighted "
                "variant for this run)") if variant == "weighted" else ""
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
    if v.coverage in df.columns:
        out["coverage"] = df[v.coverage].to_numpy(dtype=float)
    if {v.count, v.coverage} <= set(df.columns):
        n = evaluated_proteins(df[v.count], df[v.coverage])
        if n is not None:
            out["n"] = n
    if v.aupr is not None and v.aupr in df.columns:
        out["aupr"] = df[v.aupr].to_numpy(dtype=float)  # one value per run, repeated on every row
    return out.reset_index(drop=True)


def mean_pr_curve(paths: Sequence[PathLike], ontology: Optional[str] = None, variant: str = "weighted",
                  label: str = "") -> PRCurve:
    """Per-threshold mean curve over runs, on the thresholds every run covers; keeps each run's F_max."""
    if not paths:
        raise ValueError(f"No runs given for {label!r}")
    points = [load_pr_points(p, ontology, variant) for p in paths]
    has_coverage = all("coverage" in pts.columns for pts in points)
    columns = ["recall", "precision"] + (["coverage"] if has_coverage else [])
    joined = None
    for i, pts in enumerate(points):
        part = pts.set_index("tau")[columns].add_suffix(f"_{i}")
        joined = part if joined is None else joined.join(part, how="inner")
    if joined is None or joined.empty:
        raise ValueError(f"The runs of {label!r} share no threshold with coverage > 0")
    recall, precision, *coverage = (joined[[f"{column}_{i}" for i in range(len(points))]].mean(axis=1).to_numpy()
                                    for column in columns)
    n_values = sorted({int(pts["n"].iloc[0]) for pts in points if "n" in pts.columns and len(pts)})
    if len(n_values) > 1:
        logger.warning("The runs of %r are scored on different numbers of proteins (%s); its n is left out", label,
                       ", ".join(str(n) for n in n_values))
    aupr = [pts["aupr"].dropna() for pts in points if "aupr" in pts.columns]
    return PRCurve(label=label, tau=joined.index.to_numpy(dtype=float), recall=recall, precision=precision,
                   run_fmax=np.array([pts["f"].max() for pts in points]),
                   run_aupr=np.array([a.iloc[0] for a in aupr if len(a)]),
                   n_proteins=n_values[0] if len(n_values) == 1 else None,
                   sources=[resolve_metrics_file(p) for p in paths],
                   coverage=coverage[0] if coverage else np.array([]),
                   run_fmax_coverage=np.array([pts["coverage"].iloc[pts["f"].argmax()] for pts in points]
                                              if has_coverage else []))


def _as_list(value) -> list:
    """A list from a sequence, or from a single value such as one string."""
    return [value] if isinstance(value, (str, Path)) or not isinstance(value, Iterable) else list(value)


def _linestyle(value):
    """A matplotlib line style from a name ("--", "dashed") or a dash sequence such as [4, 2] or (0, [4, 2])."""
    if isinstance(value, (list, tuple)):
        if len(value) == 2 and isinstance(value[1], (list, tuple)):
            return (value[0], tuple(value[1]))
        return (0, tuple(value))
    return value


def default_styles(labels: Sequence[str], overrides: Optional[Mapping[str, Mapping]] = None) -> Dict[str, dict]:
    """Colour, dash pattern and marker for each label; ``overrides`` (label -> style keys) win.

    Colours come from seaborn's default palette (``deep``), in order; with more series than it has colours, evenly
    spaced ``husl`` hues are used instead, as seaborn does for its own plots. Dash patterns and markers repeat in a
    fixed order. ``linewidth`` is set only when given, so lines otherwise take the width of the active theme.
    """
    overrides = overrides or {}
    unknown = sorted(set(overrides) - set(labels))
    if unknown:
        raise ValueError(f"Styles given for models that are not plotted: {unknown}")
    n_auto = sum("color" not in (overrides.get(label) or {}) for label in labels)
    palette = iter(sns.color_palette("deep" if n_auto <= len(sns.color_palette("deep")) else "husl", n_auto)
                   if n_auto else [])
    styles: Dict[str, dict] = {}
    for i, label in enumerate(labels):
        given = dict(overrides.get(label) or {})
        bad = sorted(set(given) - set(STYLE_KEYS))
        if bad:
            raise ValueError(f"Unknown style keys for {label!r}: {bad}; allowed: {list(STYLE_KEYS)}")
        style = {"color": given["color"] if "color" in given else next(palette),
                 "linestyle": _linestyle(given.get("linestyle", LINESTYLES[i % len(LINESTYLES)])),
                 "marker": given.get("marker", MARKERS[i % len(MARKERS)])}
        if "linewidth" in given:
            style["linewidth"] = float(given["linewidth"])
        styles[label] = style
    return styles


def draw_pr_panel(ax: plt.Axes, curves: Sequence[PRCurve], styles: Mapping[str, dict], *,
                  isolines: Sequence[float] = DEFAULT_ISOLINES, mark_fmax: bool = True) -> None:
    """Draw curves and iso-F lines on ``ax`` (unit square, equal aspect), in the active matplotlib style."""
    for fv in isolines:
        r = np.linspace(fv / (2 - fv), 1, 200)  # an iso-F line runs from precision 1 to precision fv / (2 - fv)
        ax.plot(r, fv * r / (2 * r - fv), color=".5", lw=0.6, ls="--", zorder=1)
        ax.annotate(f"F={fv:g}", xy=(1, fv / (2 - fv)), xytext=(-2, -2), textcoords="offset points", ha="right",
                    va="top", fontsize="x-small", color=".35", zorder=2)  # below the line, which rises to the left
    for curve in curves:
        st = styles[curve.label]
        width = {"lw": st["linewidth"]} if "linewidth" in st else {}
        ax.plot(curve.recall, curve.precision, color=st["color"], ls=st["linestyle"], zorder=3, **width)
        if mark_fmax and len(curve.recall):
            rc, pr, _, _ = curve.fmax_point()
            ax.plot(rc, pr, marker=st["marker"], color=st["color"], mec="white", mew=0.75, ls="none", zorder=4)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal", adjustable="box")


def legend_handles(labels: Sequence[str], styles: Mapping[str, dict]) -> List[Line2D]:
    """One legend handle per label: its line with the marker used at the maximum-F point."""
    return [Line2D([], [], color=styles[lab]["color"], ls=styles[lab]["linestyle"], marker=styles[lab]["marker"],
                   mec="white", mew=0.75, label=lab,
                   **({"lw": styles[lab]["linewidth"]} if "linewidth" in styles[lab] else {})) for lab in labels]


def _resolve_columns(models: Mapping[str, Union[Sequence[PathLike], Mapping[str, Sequence[PathLike]]]],
                     columns: Optional[Sequence[str]]) -> Tuple[List[str], bool]:
    """Check how the models give their runs; return the test-set columns and whether runs are given per column."""
    labels = list(models)
    per_column = [label for label in labels if isinstance(models[label], Mapping)]
    plain = [label for label in labels if label not in per_column]
    if per_column and plain:
        raise ValueError("Give the runs of every model the same way, either a list of patterns (one test set) or a "
                         f"{{column: patterns}} mapping; got lists for {plain} and mappings for {per_column}")
    if plain:
        columns = [""] if columns is None else _as_list(columns)
        if len(columns) != 1:
            raise ValueError(f"columns={columns} names {len(columns)} test sets, so each model needs a "
                             "{column: patterns} mapping of its runs")
        empty = [label for label in labels if not models[label]]
        if empty:
            raise ValueError(f"No runs given for {empty}")
        return columns, False
    columns = (list(dict.fromkeys(col for label in labels for col in models[label])) if columns is None
               else _as_list(columns))
    if len(set(columns)) != len(columns):
        raise ValueError(f"columns={columns} repeats a test set")
    for label in labels:
        unknown = [col for col in models[label] if col not in columns]
        if unknown:
            raise ValueError(f"{label!r} has runs for {unknown}, not among the columns {columns}")
        if not any(models[label].get(col) for col in columns):
            raise ValueError(f"No runs given for {label!r}")
    unused = [col for col in columns if not any(models[label].get(col) for label in labels)]
    if unused:
        raise ValueError(f"No model has runs for the columns {unused}")
    return columns, True


def _legend_layout(labels: Sequence[str], styles: Mapping[str, dict],
                   legend_columns: Optional[Sequence[Sequence[Optional[str]]]],
                   default_columns: int) -> Tuple[List[Line2D], int]:
    """Legend handles in drawing order (matplotlib fills a legend column by column) and the number of columns."""
    handles = legend_handles(labels, styles)
    if not legend_columns:
        return handles, max(1, min(default_columns, len(handles)))
    if any(isinstance(column, str) or not isinstance(column, Iterable) for column in legend_columns):
        raise ValueError("legend_columns is a list of legend columns, each a list of model labels")
    legend_columns = [list(column) for column in legend_columns]
    placed = [lab for column in legend_columns for lab in column if lab]
    unknown = sorted(set(placed) - set(labels))
    missing = [lab for lab in labels if lab not in placed]
    repeated = sorted({lab for lab in placed if placed.count(lab) > 1})
    if unknown or missing or repeated:
        raise ValueError(f"legend_columns must list each model once; unknown: {unknown}, missing: {missing}"
                         + (f", repeated: {repeated}" if repeated else "")
                         + " (in YAML, quote labels that contain commas)")
    by_label = dict(zip(labels, handles))
    blank = Line2D([], [], color="none", label=" ")
    depth = max(len(column) for column in legend_columns)
    return ([by_label[lab] if lab else blank for column in legend_columns
             for lab in column + [None] * (depth - len(column))], len(legend_columns))


def _panel_n(curves: Sequence[PRCurve], panel: str) -> Optional[int]:
    """The number of evaluated proteins shared by the curves of a panel, or ``None`` (with a warning if they differ)."""
    counts = {curve.n_proteins for curve in curves}
    if len(counts) == 1:
        return counts.pop()
    if counts:
        logger.warning("%s: the models are scored on different numbers of proteins (%s); n is left out of the title",
                       panel, ", ".join(f"{c.label}: {'unknown' if c.n_proteins is None else c.n_proteins}"
                                        for c in curves))
    return None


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
    context: str = "paper",
    axes_style: str = "darkgrid",
    output_path: Optional[PathLike] = None,
) -> Tuple[plt.Figure, pd.DataFrame]:
    """Plot mean precision-recall curves for several models across ontologies (and test sets).

    Args:
        models: label -> run patterns (single test set), or label -> {column: run patterns}; all models must use the
            same form. A pattern is a results directory or ``metrics_full.csv`` file and may contain ``{ontology}``
            and shell globs (one match per run, e.g. ``scores/model/seed*/{ontology}/All``). A model may leave out a
            column it was not evaluated on.
        ontologies: ontologies to plot; panel rows when there are several columns, otherwise panels in one row.
        columns: test-set columns, in order (default: the columns named by the models, in order of first use).
        variant: ``"weighted"`` (IA-weighted), ``"unweighted"`` or ``"micro"``.
        styles: optional label -> {color, linestyle, marker, linewidth} overrides (see :func:`default_styles`).
        legend_columns: optional legend layout, a list of legend columns, each a list of labels (``None`` = blank).
        root: base directory for relative patterns.
        title: optional figure title.
        panel_width: width and height of one panel, in inches.
        isolines: F values of the iso-F lines.
        context: seaborn plotting context (``"paper"``, ``"notebook"``, ``"talk"``, ``"poster"``).
        axes_style: seaborn axes style (``"darkgrid"``, the seaborn default; ``"whitegrid"``, ``"ticks"``, ...).
        output_path: if given, writes ``.png`` and ``.pdf`` siblings.

    Returns:
        The figure and a summary table with, per model/ontology/column: number of runs and proteins, mean and SD of
        the per-run F_max, of the coverage at each run's F_max threshold and of the AUPR (when available), and the
        max-F point of the plotted mean curve with its coverage.

    Each panel is titled with its ontology and the number of proteins its curves are scored on (when they agree);
    the test-set name heads each column.
    """
    labels = list(models)
    if not labels:
        raise ValueError("No models to plot")
    v = get_variant(variant)
    ontologies = _as_list(ontologies)
    if not ontologies:
        raise ValueError("No ontologies to plot")
    columns, per_column = _resolve_columns(models, columns)
    style_map = default_styles(labels, styles)

    if len(columns) == 1:
        nrows, ncols = 1, len(ontologies)
        cells = [(0, j, ont, columns[0]) for j, ont in enumerate(ontologies)]
    else:
        nrows, ncols = len(ontologies), len(columns)
        cells = [(i, j, ont, col) for i, ont in enumerate(ontologies) for j, col in enumerate(columns)]
    handles, legend_ncol = _legend_layout(labels, style_map, legend_columns, default_columns=ncols)
    legend_rows = 1 + (len(handles) - 1) // legend_ncol

    # Load every curve before drawing, so that a missing or unreadable run fails before a figure exists.
    panels: Dict[Tuple[int, int], List[PRCurve]] = {}
    rows: List[dict] = []
    for i, j, ont, col in cells:
        panels[i, j] = []
        for label in labels:
            patterns = models[label].get(col) if per_column else models[label]
            if not patterns:
                continue  # model not evaluated on this test set
            curve = mean_pr_curve(expand_runs(patterns, ont, root), ont, variant, label)
            panels[i, j].append(curve)
            rc, pr, fbest, tau = curve.fmax_point()
            cov = curve.run_fmax_coverage
            rows.append(dict(model=label, ontology=ont, column=col, variant=variant, n_runs=curve.n_runs,
                             n_proteins=curve.n_proteins, fmax_mean=float(np.mean(curve.run_fmax)),
                             fmax_sd=float(np.std(curve.run_fmax, ddof=1)) if curve.n_runs > 1 else np.nan,
                             fmax_coverage_mean=float(np.mean(cov)) if len(cov) else np.nan,
                             fmax_coverage_sd=float(np.std(cov, ddof=1)) if len(cov) > 1 else np.nan,
                             aupr_mean=float(np.mean(curve.run_aupr)) if len(curve.run_aupr) else np.nan,
                             aupr_sd=float(np.std(curve.run_aupr, ddof=1)) if len(curve.run_aupr) > 1 else np.nan,
                             curve_fmax=fbest, curve_fmax_recall=rc, curve_fmax_precision=pr,
                             curve_fmax_coverage=curve.fmax_coverage(), curve_fmax_tau=tau))

    # seaborn's default theme in the given context; pdf.fonttype 42 keeps the text of the PDF editable
    with sns.axes_style(axes_style), sns.plotting_context(context), plt.rc_context({"pdf.fonttype": 42}):
        figsize = (panel_width * ncols, panel_width * nrows + 0.25 * legend_rows + (0.6 if title else 0.3))
        fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharex=True, sharey=True, squeeze=False,
                                 layout="compressed")
        fig.get_layout_engine().set(w_pad=6 / 72, h_pad=6 / 72)  # keeps the end tick labels of neighbours apart
        for i, j, ont, col in cells:
            ax = axes[i, j]
            draw_pr_panel(ax, panels[i, j], style_map, isolines=isolines)
            n = _panel_n(panels[i, j], " / ".join(x for x in (ont, col) if x))
            name = ont if n is None else f"{ont} (n={n})"
            # the test set heads its column once, so that long names do not run into the next panel's title
            ax.set_title(f"{col}\n{name}" if col and i == 0 else name)
            if i == nrows - 1:
                ax.set_xlabel(v.recall_label)
            if j == 0:
                ax.set_ylabel(v.precision_label)
        # the figure title is set as the legend's title: a suptitle would be drawn over a legend placed above the panels
        fig.legend(handles=handles, loc="outside upper center", ncol=legend_ncol, frameon=False, title=title,
                   title_fontsize=plt.rcParams["figure.titlesize"])
        if output_path is not None:
            _save_figure_outputs(fig, output_path, label=f"{variant} PR curves")
    return fig, pd.DataFrame(rows)


SPEC_KEYS = ("models", "root", "variant", "ontologies", "columns", "legend_columns", "title", "panel_width",
             "isolines", "context", "axes_style")


def load_pr_spec(path: PathLike) -> dict:
    """Read a YAML figure spec for :func:`plot_pr_curve_grid` and return its keyword arguments.

    Format::

        variant: weighted                 # weighted | unweighted | micro
        ontologies: [BPO, CCO, MFO]
        columns: [profuse-cafa5 test, CAFA 5 NK]   # omit for a single test set
        root: ../outputs                  # optional; relative to this file (default: this file's directory)
        legend_columns: [[BLASTp], [Model A, Model B]]   # optional legend layout
        axes_style: darkgrid              # optional seaborn axes style (and `context`, default paper)
        models:
          - label: BLASTp
            style: {color: black, linestyle: "--", marker: D}   # optional
            runs:                         # column -> patterns (or a plain list for a single test set)
              profuse-cafa5 test: ["scores/blastp/single/{ontology}/All"]
              CAFA 5 NK: ["nk/blast/{ontology}"]
          - label: Model A
            runs:
              profuse-cafa5 test: ["scores/model_a/seed*/{ontology}/All"]
              CAFA 5 NK: ["nk/model_a_seed*/{ontology}"]

    Quote patterns that contain ``{ontology}``: inside ``[...]`` YAML would otherwise read ``{`` as a mapping.
    Unknown keys, a model without ``label`` or ``runs``, and a repeated label raise ``ValueError``.
    """
    import yaml

    path = Path(path)
    try:
        spec = yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:
        raise ValueError(f"{path} is not valid YAML: {exc}") from exc
    if not isinstance(spec, Mapping):
        raise ValueError(f"{path}: expected a mapping with a 'models' list")
    unknown = sorted(str(key) for key in set(spec) - set(SPEC_KEYS))
    if unknown:
        raise ValueError(f"{path}: unknown keys {unknown}; allowed: {list(SPEC_KEYS)}")
    entries = spec.get("models")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{path}: 'models' must be a non-empty list of entries with 'label' and 'runs'")

    def patterns(value) -> List[str]:
        return [] if value is None else [str(p) for p in _as_list(value)]

    models: Dict[str, Union[List[str], Dict[str, List[str]]]] = {}
    styles: Dict[str, dict] = {}
    for k, entry in enumerate(entries, 1):
        where = f"{path}: models[{k}]"
        if not isinstance(entry, Mapping) or entry.get("label") is None or entry.get("runs") is None:
            raise ValueError(f"{where} needs 'label' and 'runs'")
        extra = sorted(str(key) for key in set(entry) - {"label", "runs", "style"})
        if extra:
            raise ValueError(f"{where} has unknown keys {extra}; allowed: ['label', 'runs', 'style']")
        label = str(entry["label"])
        if label in models:
            raise ValueError(f"{path}: the label {label!r} is used by more than one model")
        runs = entry["runs"]
        models[label] = ({str(col): patterns(pats) for col, pats in runs.items()} if isinstance(runs, Mapping)
                         else patterns(runs))
        if entry.get("style") is not None:
            if not isinstance(entry["style"], Mapping):
                raise ValueError(f"{where}: 'style' must be a mapping, for example {{color: black, marker: D}}")
            styles[label] = dict(entry["style"])

    root = path.parent if spec.get("root") is None else path.parent / str(spec["root"])
    kwargs = dict(models=models, styles=styles, root=root.resolve())
    for key in ("variant", "legend_columns", "title", "context", "axes_style"):
        if spec.get(key) is not None:
            kwargs[key] = spec[key]
    for key in ("ontologies", "columns"):
        if spec.get(key) is not None:
            kwargs[key] = [str(item) for item in _as_list(spec[key])]
    try:
        if spec.get("panel_width") is not None:
            kwargs["panel_width"] = float(spec["panel_width"])
        if spec.get("isolines") is not None:
            kwargs["isolines"] = [float(item) for item in _as_list(spec["isolines"])]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}: 'panel_width' must be a number and 'isolines' a list of numbers") from exc
    return kwargs
