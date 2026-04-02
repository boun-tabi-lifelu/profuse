"""Plotting functions for evaluation results visualization."""

from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from pathlib import Path
import re
from typing import Dict, List, Optional, Union

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['legend.fontsize'] = 9

_PLOT_DISCOVERY_SKIP_DIRS = frozenset({"plots", "all", "best", "__pycache__"})


def _metrics_search_dirs(results_dir: Path, filename: str) -> List[Path]:
    """Return candidate directories that may contain a given metrics artifact."""
    results_dir = Path(results_dir)
    dirs = [results_dir]

    if filename.startswith("metrics_full") or filename.startswith("metrics_terms"):
        dirs.append(results_dir / "all")
    if filename.startswith("metrics_best"):
        dirs.append(results_dir / "best")

    unique_dirs: List[Path] = []
    for directory in dirs:
        if directory not in unique_dirs:
            unique_dirs.append(directory)
    return unique_dirs


def _figure_output_paths(output_path: Union[str, Path]) -> Dict[str, Path]:
    """Normalize a requested output path into sibling PNG and PDF paths."""
    output_path = Path(output_path)
    base = output_path.with_suffix("") if output_path.suffix else output_path
    return {
        "png": base.with_suffix(".png"),
        "pdf": base.with_suffix(".pdf"),
    }


def _save_figure_outputs(
    fig: plt.Figure,
    output_path: Union[str, Path],
    *,
    label: str,
) -> Dict[str, Path]:
    """Save a matplotlib figure as sibling PNG and PDF files."""
    paths = _figure_output_paths(output_path)
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(paths["png"], dpi=300, bbox_inches="tight")
    fig.savefig(paths["pdf"], bbox_inches="tight")
    print(f"✓ Saved {label} to: {paths['png']} and {paths['pdf']}")
    return paths


def _record_saved_outputs(saved_files: Dict[str, Path], key: str, output_path: Union[str, Path]) -> None:
    """Record sibling PNG and PDF outputs in the generated-files index."""
    for fmt, path in _figure_output_paths(output_path).items():
        if path.exists():
            saved_files[key if fmt == "png" else f"{key}_{fmt}"] = path


def _find_metrics_files(results_dir: Path, filename: str) -> Dict[str, Path]:
    """
    Find metrics files for different models in a results directory.
    
    Expects structure like:
    - results_dir/model1_metrics_full.csv
    - results_dir/model2_metrics_full.csv
    OR for single model:
    - results_dir/metrics_full.csv
    
    Args:
        results_dir: Directory containing metrics files
        filename: Name of metrics file to find (e.g., "metrics_full.csv")
    
    Returns:
        Dictionary mapping model name -> full path to metrics file
    """
    results_dir = Path(results_dir)
    for search_dir in _metrics_search_dirs(results_dir, filename):
        if not search_dir.exists():
            continue

        metrics_files: Dict[str, Path] = {}

        # Look for model-specific files (e.g., model1_metrics_full.csv)
        for csv_file in search_dir.glob(f"*_{filename}"):
            model_name = csv_file.stem.replace(f"_{filename.replace('.csv', '')}", "")
            metrics_files[model_name] = csv_file

        if metrics_files:
            return metrics_files

        single_file = search_dir / filename
        if single_file.exists():
            return {"model": single_file}

    return {}


def _has_plot_metrics(results_dir: Path) -> bool:
    """Return True when a directory contains metrics artifacts usable for plotting."""
    results_dir = Path(results_dir)
    return bool(
        _find_metrics_files(results_dir, "metrics_full.csv")
        or _find_metrics_files(results_dir, "metrics_best.csv")
    )


def _discover_plot_targets(results_dir: Path) -> List[Path]:
    """
    Discover result directories that should each get their own plot set.

    A target may store metrics directly in the directory or via the structured
    `all/` and `best/` subdirectories.
    """
    results_dir = Path(results_dir)
    targets: List[Path] = []

    if _has_plot_metrics(results_dir):
        targets.append(results_dir)

    for candidate in sorted(results_dir.rglob("*")):
        if not candidate.is_dir():
            continue
        rel_parts = candidate.relative_to(results_dir).parts
        if any(part in _PLOT_DISCOVERY_SKIP_DIRS for part in rel_parts):
            continue
        if _has_plot_metrics(candidate):
            targets.append(candidate)

    return targets


def _generate_plots_for_targets(
    search_root: Path,
    output_root: Path,
    saved_files: Dict[str, Path],
    prefix: str,
) -> None:
    """Generate plot sets for one results tree and any nested view directories."""
    targets = _discover_plot_targets(search_root) or [search_root]

    if len(targets) > 1 or targets[0] != search_root:
        rel_names = [
            "." if target == search_root else target.relative_to(search_root).as_posix()
            for target in targets
        ]
        print(f"Found {len(targets)} plot targets under {search_root}: {rel_names}")

    for target in targets:
        rel = target.relative_to(search_root)
        rel_label = "__".join(rel.parts)
        target_output_dir = output_root if not rel.parts else output_root / rel
        target_output_dir.mkdir(parents=True, exist_ok=True)

        target_prefix = prefix
        if rel_label:
            target_prefix = f"{prefix}_{rel_label}" if prefix else rel_label
            print(f"\nGenerating plots for view: {rel.as_posix()}")

        _generate_plots_for_bin(target, target_output_dir, saved_files, target_prefix)

    if len(targets) > 1:
        views_output_dir = output_root / "views"
        views_output_dir.mkdir(parents=True, exist_ok=True)
        try:
            _generate_view_comparison_plots(search_root, views_output_dir, saved_files, prefix)
        except Exception as exc:
            print(f"Warning: Failed to generate cross-view plots for {search_root}: {exc}")


def _format_metric_label(metric: str) -> str:
    labels = {
        "f": "Fmax",
        "f_w": "Weighted Fmax",
        "aupr": "AUPR",
        "aupr_w": "Weighted AUPR",
        "s": "Smin",
        "s_w": "Weighted Smin",
    }
    return labels.get(metric, metric.upper())


def _parse_view_number(raw: str) -> float:
    value = str(raw).strip().lower()
    if value == "max":
        return float("inf")
    return float(value.replace("p", "."))


def _parse_view_name(view_name: str) -> Dict[str, object]:
    base = view_name
    subset_name: Optional[str] = None
    term_prop: Optional[str] = None
    term_range_label: Optional[str] = None
    term_lo: Optional[float] = None
    term_hi: Optional[float] = None

    if "_terms_" in view_name:
        base, term_part = view_name.split("_terms_", 1)
        match = re.fullmatch(r"(?P<prop>[A-Za-z]+)_(?P<lo>[^_]+)_(?P<hi>[^_]+)", term_part)
        if match:
            term_prop = match.group("prop")
            term_lo = _parse_view_number(match.group("lo"))
            term_hi = _parse_view_number(match.group("hi"))
            hi_label = "max" if np.isinf(term_hi) else match.group("hi").replace("p", ".")
            lo_label = match.group("lo").replace("p", ".")
            term_range_label = f"{lo_label}-{hi_label}"
        else:
            term_prop = term_part
            term_range_label = term_part.replace("_", "-")

    if base.startswith("subset_"):
        subset_name = base[len("subset_"):]

    if subset_name is None and term_prop is None and base == "All":
        kind = "all"
        label = "All"
        sort_key = (-1, -1.0, "All")
    elif subset_name is not None and term_prop is None:
        kind = "subset"
        label = subset_name
        nums = re.findall(r"\d+(?:p\d+)?", subset_name)
        numeric = _parse_view_number(nums[-1]) if nums else float("inf")
        sort_key = (0, numeric, subset_name)
    elif subset_name is None and term_prop is not None:
        kind = "term"
        label = f"{term_prop}:{term_range_label}"
        sort_key = (0, term_lo if term_lo is not None else float("inf"), term_hi if term_hi is not None else float("inf"), label)
    else:
        kind = "subset_term"
        label = f"{subset_name} | {term_prop}:{term_range_label}"
        sort_key = (0, term_lo if term_lo is not None else float("inf"), term_hi if term_hi is not None else float("inf"), label)

    return {
        "name": view_name,
        "kind": kind,
        "label": label,
        "subset": subset_name,
        "term_prop": term_prop,
        "term_range_label": term_range_label,
        "sort_key": sort_key,
    }


def _discover_view_families(results_dir: Path) -> List[Dict[str, object]]:
    """Group discovered view directories into comparison families."""
    targets = _discover_plot_targets(results_dir)
    if len(targets) <= 1:
        return []

    specs = []
    for target in targets:
        rel = target.relative_to(results_dir)
        rel_name = "All" if not rel.parts else rel.as_posix().replace("/", "__")
        meta = _parse_view_name(rel_name)
        meta["path"] = target
        specs.append(meta)

    all_view = next((spec for spec in specs if spec["kind"] == "all"), None)
    subset_only = [spec for spec in specs if spec["kind"] == "subset"]
    term_only = [spec for spec in specs if spec["kind"] == "term"]
    subset_term = [spec for spec in specs if spec["kind"] == "subset_term"]

    families: List[Dict[str, object]] = []

    if subset_only:
        members = ([all_view] if all_view is not None else []) + sorted(subset_only, key=lambda spec: spec["sort_key"])
        if len(members) > 1:
            families.append(
                {
                    "slug": "subset",
                    "title": "Protein subset comparison",
                    "members": members,
                }
            )

    term_by_prop: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for spec in term_only:
        term_by_prop[str(spec["term_prop"])].append(spec)
    for prop, members in sorted(term_by_prop.items()):
        ordered = ([all_view] if all_view is not None else []) + sorted(members, key=lambda spec: spec["sort_key"])
        if len(ordered) > 1:
            families.append(
                {
                    "slug": f"term_{prop}",
                    "title": f"Term-slice comparison ({prop})",
                    "members": ordered,
                }
            )

    subset_base = {str(spec["subset"]): spec for spec in subset_only}
    subset_term_by_group: Dict[tuple[str, str], List[Dict[str, object]]] = defaultdict(list)
    for spec in subset_term:
        subset_term_by_group[(str(spec["subset"]), str(spec["term_prop"]))].append(spec)
    for (subset_name, prop), members in sorted(subset_term_by_group.items()):
        base_member = subset_base.get(subset_name) or all_view
        ordered = ([base_member] if base_member is not None else []) + sorted(members, key=lambda spec: spec["sort_key"])
        if len(ordered) > 1:
            families.append(
                {
                    "slug": f"subset_{subset_name}_term_{prop}",
                    "title": f"{subset_name} term-slice comparison ({prop})",
                    "members": ordered,
                }
            )

    return families


def _best_metric_value(df: pd.DataFrame, *, ontology: str, metric: str) -> Optional[float]:
    rows = df[df["ns"] == ontology]
    if rows.empty:
        return None

    preferred = rows[rows["best_metric"] == metric]
    if not preferred.empty:
        if metric in preferred.columns:
            values = pd.to_numeric(preferred[metric], errors="coerce").dropna()
            if not values.empty:
                return float(values.iloc[0])
        if "selected_score" in preferred.columns:
            values = pd.to_numeric(preferred["selected_score"], errors="coerce").dropna()
            if not values.empty:
                return float(values.iloc[0])

    if metric in rows.columns:
        values = pd.to_numeric(rows[metric], errors="coerce").dropna()
        if not values.empty:
            return float(values.mean())

    return None


def plot_view_metric_comparison(
    results_dir: Union[str, Path],
    *,
    family: str,
    metric: str = "f",
    ontologies: List[str] = ["MFO", "BPO", "CCO"],
    output_path: Optional[Path] = None,
    figsize: tuple = (12, 4),
) -> plt.Figure:
    """
    Plot model performance across discovered evaluation views.

    Families are inferred from evaluator output directories:
    - `subset`: protein subset views such as sequence-similarity bins.
    - `term_<prop>`: term-slice views such as GO depth / IC / frequency bins.
    - `subset_<name>_term_<prop>`: term-slice views within one subset.
    """
    results_dir = Path(results_dir)
    families = {item["slug"]: item for item in _discover_view_families(results_dir)}
    if family not in families:
        available = ", ".join(sorted(families)) or "none"
        raise ValueError(f"Unknown view family {family!r}. Available families: {available}")

    family_spec = families[family]
    rows: List[Dict[str, object]] = []
    ordered_labels = [str(member["label"]) for member in family_spec["members"]]

    for member in family_spec["members"]:
        metrics_files = _find_metrics_files(member["path"], "metrics_best.csv")
        for model_name, csv_file in metrics_files.items():
            df = pd.read_csv(csv_file)
            for ontology in ontologies:
                score = _best_metric_value(df, ontology=ontology, metric=metric)
                if score is None:
                    continue
                rows.append(
                    {
                        "view_label": str(member["label"]),
                        "model": model_name,
                        "ns": ontology,
                        "score": score,
                    }
                )

    if not rows:
        raise ValueError(f"No {metric} data found for view family {family!r} in {results_dir}")

    plot_df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, len(ontologies), figsize=figsize, squeeze=False)
    axes_list = axes.flatten()
    colors = plt.cm.tab20(np.linspace(0, 1, max(plot_df["model"].nunique(), 1)))
    metric_label = _format_metric_label(metric)

    for ax, ontology in zip(axes_list, ontologies):
        ont_df = plot_df[plot_df["ns"] == ontology].copy()
        if ont_df.empty:
            ax.text(0.5, 0.5, f"No {metric_label} data", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
            continue

        ont_df["view_label"] = pd.Categorical(ont_df["view_label"], categories=ordered_labels, ordered=True)
        for color_idx, (model_name, model_df) in enumerate(sorted(ont_df.groupby("model"))):
            model_df = model_df.sort_values("view_label")
            ax.plot(
                model_df["view_label"].astype(str),
                model_df["score"],
                marker="o",
                linewidth=2.0,
                color=colors[color_idx],
                label=model_name,
            )

        ax.set_title(f"{ontology} {metric_label}", fontsize=12, fontweight="bold")
        ax.set_xlabel("View", fontsize=10, fontweight="bold")
        ax.set_ylabel(metric_label, fontsize=10, fontweight="bold")
        ax.grid(True, alpha=0.3, axis="y")
        ax.tick_params(axis="x", rotation=35, labelsize=8)

    legend_handles: List[object] = []
    legend_labels: List[str] = []
    for axis in axes_list:
        handles, labels = axis.get_legend_handles_labels()
        if handles:
            legend_handles, legend_labels = handles, labels
            break
    if legend_handles:
        fig.legend(legend_handles, legend_labels, loc="upper center", ncol=max(1, len(legend_labels)))
    fig.suptitle(str(family_spec["title"]), fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.90])

    if output_path:
        _save_figure_outputs(fig, output_path, label=f"view comparison ({family}, {metric_label})")
    return fig


def _generate_view_comparison_plots(
    results_dir: Path,
    output_dir: Path,
    saved_files: Dict[str, Path],
    prefix: str,
) -> None:
    """Generate cross-view summary plots for subset and term-slice families."""
    for family in _discover_view_families(results_dir):
        for metric, metric_slug in (("f", "fmax"), ("aupr", "aupr")):
            output_path = output_dir / f"view_{family['slug']}_{metric_slug}.png"
            try:
                plot_view_metric_comparison(
                    results_dir,
                    family=str(family["slug"]),
                    metric=metric,
                    output_path=output_path,
                )
                key = f"{prefix}_{family['slug']}_{metric_slug}" if prefix else f"{family['slug']}_{metric_slug}"
                _record_saved_outputs(saved_files, key, output_path)
            except Exception as exc:
                print(
                    "  Warning: Could not generate view comparison "
                    f"for family={family['slug']} metric={metric}: {exc}"
                )


def plot_combined_pr_curves_with_isolines(
    results_dir: Union[str, Path],
    output_path: Optional[Path] = None,
    figsize: tuple = (8, 8)
) -> plt.Figure:
    """
    Plot all models' PR curves on a single plot (all ontologies together), with F-score isolines.
    """
    results_dir = Path(results_dir)
    model_data = {}
    for model_name, csv_file in _find_metrics_files(results_dir, "metrics_full.csv").items():
        df = pd.read_csv(csv_file)
        # Average metrics across ontologies for each threshold (tau)
        if 'tau' in df.columns:
            avg_df = df.groupby('tau')[['pr', 'rc', 'f']].mean().reset_index()
        else:
            avg_df = df[['pr', 'rc', 'f']]
        model_data[model_name] = avg_df
    if not model_data:
        raise ValueError(f"No metrics files found in {results_dir}")
    fig, ax = plt.subplots(figsize=figsize)
    colors = plt.cm.tab20(np.linspace(0, 1, len(model_data)))
    linestyles = ['-', '--', '-.', ':'] * 3
    # Draw F-score isolines
    recall_vals = np.linspace(0.01, 1, 100)
    for f_val in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        precision_vals = (f_val * recall_vals) / (2 * recall_vals - f_val)
        valid_mask = (precision_vals >= 0) & (precision_vals <= 1)
        ax.plot(recall_vals[valid_mask], precision_vals[valid_mask], 
               'gray', linewidth=0.5, linestyle='--', alpha=0.4, zorder=1)
        valid_recall = recall_vals[valid_mask]
        valid_precision = precision_vals[valid_mask]
        if len(valid_recall) > 0:
            label_r = valid_recall[-1]
            label_p = valid_precision[-1]
            if label_r < 0.95:
                ax.text(label_r, label_p, f'{f_val:.1f}', 
                       fontsize=8, color='gray', alpha=0.6)
    # Plot model curves
    for i, (model_name, df) in enumerate(sorted(model_data.items())):
        df = df.sort_values('rc')
        ax.plot(df['rc'], df['pr'], 
               label=model_name, color=colors[i], 
               linewidth=2.5, alpha=0.9,
               linestyle=linestyles[i % len(linestyles)],
               zorder=3)
        # No F-max point marker (removed for cleaner look)
    ax.set_xlabel('Recall', fontsize=13, fontweight='bold')
    ax.set_ylabel('Precision', fontsize=13, fontweight='bold')
    ax.set_title('Precision-Recall Curves (All Ontologies Combined)', 
                fontsize=14, fontweight='bold', pad=20)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.set_aspect('equal', adjustable='box')
    ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), 
             framealpha=0.9, fontsize=10)
    ax.grid(True, alpha=0.3, linewidth=0.8, zorder=2)
    ax.tick_params(labelsize=11)
    plt.tight_layout(rect=[0, 0, 0.80, 1])
    if output_path:
        _save_figure_outputs(fig, output_path, label="combined PR curve")
    return fig

def plot_fmax_aupr_bar(
    results_dir: Union[str, Path],
    output_path: Optional[Path] = None,
    figsize: tuple = (10, 6)
) -> plt.Figure:
    """
    Plot Fmax and AUPR bar plot with error bars for each model.
    """
    results_dir = Path(results_dir)
    best_files = _find_metrics_files(results_dir, "metrics_best.csv")
    full_files = _find_metrics_files(results_dir, "metrics_full.csv")

    if not best_files:
        raise ValueError(f"No metrics_best.csv files found in {results_dir}")

    model_stats = {}
    # Compute Fmax from best metrics and AUPR from full metrics.
    for model_name, csv_file in best_files.items():
        df_best = pd.read_csv(csv_file)
        # Fmax per ontology
        fmax_vals = df_best[df_best['best_metric'] == 'f']['f'].values
        # Compute AUPR per ontology from full metrics
        aupr_vals = []
        full_file = full_files.get(model_name)
        df_full = pd.read_csv(full_file) if full_file is not None else None
        for ont in df_best['ns'].unique():
            if df_full is None:
                continue
            ont_df = df_full[df_full['ns'] == ont].sort_values('rc')
            if len(ont_df) > 1:
                aupr = np.trapz(ont_df['pr'], ont_df['rc'])
                aupr_vals.append(aupr)
        if len(aupr_vals) == 0:
            aupr_vals = np.zeros_like(fmax_vals)
        model_stats[model_name] = {
            'fmax_mean': np.nanmean(fmax_vals),
            'fmax_std': np.nanstd(fmax_vals),
            'aupr_mean': np.nanmean(aupr_vals),
            'aupr_std': np.nanstd(aupr_vals)
        }
    if not model_stats:
        raise ValueError("No Fmax/AUPR data found")
    models = list(model_stats.keys())
    fmax_means = [model_stats[m]['fmax_mean'] for m in models]
    fmax_stds = [model_stats[m]['fmax_std'] for m in models]
    aupr_means = [model_stats[m]['aupr_mean'] for m in models]
    aupr_stds = [model_stats[m]['aupr_std'] for m in models]
    n = len(models)
    width = 0.7
    fig, ax = plt.subplots(figsize=figsize)
    # Fmax block
    x_fmax = np.arange(n)
    # Use a larger color palette for model identity (tab20 or custom if n > 20)
    if n <= 20:
        palette = sns.color_palette('tab20', n)
    else:
        palette = sns.color_palette('hls', n)
    bars_fmax = ax.bar(x_fmax, fmax_means, width, color=palette, alpha=0.85, label='Fmax')
    x_aupr = np.arange(n) + n + 2
    bars_aupr = ax.bar(x_aupr, aupr_means, width, color=palette, alpha=0.85, label='AUPR')
    # X-ticks: only two labels, centered under each block
    ax.set_xticks([n/2 - 0.5, n + n/2 + 1.5])
    ax.set_xticklabels(['Fmax', 'AUPR'], fontsize=14, fontweight='bold')
    # Remove minor ticks
    ax.tick_params(axis='x', which='minor', bottom=False, top=False)
    # Add color legend for models
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=palette[i], edgecolor='black', label=f'Model {i+1}') for i in range(n)]
    ax.legend(handles=legend_elements, title='Model', bbox_to_anchor=(1.01, 1), loc='upper left', fontsize=9)
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('Fmax and AUPR per Model', fontsize=13, fontweight='bold', pad=15)
    ax.axvline(n + 1, color='gray', linestyle='--', alpha=0.5)  # Visual separator
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout(rect=[0, 0, 0.85, 1])
    if output_path:
        _save_figure_outputs(fig, output_path, label="Fmax/AUPR bar plot")
    return fig


def plot_pr_curves(
    results_dir: Union[str, Path],
    ontologies: List[str] = ["MFO", "BPO", "CCO"],
    output_path: Optional[Path] = None,
    figsize: tuple = (12, 12)
) -> None:
    """
    Plot Precision-Recall curves for multiple models.
    
    Args:
        results_dir: Directory containing model results (all/ and best/ subdirs)
        ontologies: List of ontologies to plot
        output_path: Where to save the figure (optional)
        figsize: Figure size (width, height)
    
    """
    results_dir = Path(results_dir)
    # Find metrics files (handles both old and new structures)

    metrics_files = _find_metrics_files(results_dir, "metrics_full.csv")

    

    if not metrics_files:

        raise ValueError(f"No metrics_full.csv files found in {results_dir}")

    

    # Load all model results

    model_data = {}

    for model_name, csv_file in metrics_files.items():

        df = pd.read_csv(csv_file)

        model_data[model_name] = df

    

    if not model_data:

        raise ValueError(f"No metrics files found")
    
    colors = plt.cm.tab20(np.linspace(0, 1, len(model_data)))
    linestyles = ['-', '--', '-.', ':'] * 3
    for ont in ontologies:
        # Check if there is any data for this ontology before creating figure
        has_data = False
        for model_name, df in model_data.items():
             if len(df[df['ns'] == ont]) > 0:
                 has_data = True
                 break
        
        if not has_data:
            print(f"Skipping PR curve for {ont}: No data found.")
            continue

        fig, ax = plt.subplots(figsize=figsize)
        # Force square axes so x and y scales are equal
        ax.set_aspect('equal', adjustable='box')
        # Draw F-score isolines
        recall_vals = np.linspace(0.01, 1, 100)
        for f_val in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
            precision_vals = (f_val * recall_vals) / (2 * recall_vals - f_val)
            valid_mask = (precision_vals >= 0) & (precision_vals <= 1)
            ax.plot(recall_vals[valid_mask], precision_vals[valid_mask],
                    'gray', linewidth=0.5, linestyle='--', alpha=0.4, zorder=1)
            valid_recall = recall_vals[valid_mask]
            valid_precision = precision_vals[valid_mask]
            if len(valid_recall) > 0:
                label_r = valid_recall[-1]
                label_p = valid_precision[-1]
                if label_r < 0.95:
                    ax.text(label_r, label_p, f'{f_val:.1f}',
                            fontsize=8, color='gray', alpha=0.6)
        # Plot model PR curves
        for i, (model_name, df) in enumerate(sorted(model_data.items())):
            ont_df = df[df['ns'] == ont].sort_values('rc')
            if len(ont_df) == 0:
                continue
            ax.plot(ont_df['rc'], ont_df['pr'],
                    label=model_name, color=colors[i],
                    linewidth=2.5, alpha=0.9,
                    linestyle=linestyles[i % len(linestyles)],
                    zorder=3)
        ax.set_xlabel('Recall', fontsize=13, fontweight='bold')
        ax.set_ylabel('Precision', fontsize=13, fontweight='bold')
        ax.set_title(f'{ont} Precision-Recall Curves', fontsize=14, fontweight='bold', pad=20)
        # Use [0,1] limits so the plot area is square and consistent
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), framealpha=0.9, fontsize=10)
        ax.grid(True, alpha=0.3, linewidth=0.8)
        ax.tick_params(labelsize=11)
        plt.tight_layout(rect=[0, 0, 0.85, 1])
        if output_path:
            requested_output = Path(output_path)
            if len(ontologies) == 1:
                out_path = requested_output
            else:
                out_suffix = requested_output.suffix or ".png"
                out_path = requested_output.with_name(f"{requested_output.stem}_{ont}{out_suffix}")
        else:
            out_path = Path(results_dir) / 'plots' / f'pr_curves_{ont}.png'
        _save_figure_outputs(fig, out_path, label=f"PR curve for {ont}")
        plt.close(fig)
    return None


def plot_metric_distribution(
    results_dir: Union[str, Path],
    metric: str = "f",
    ontologies: List[str] = ["MFO", "BPO", "CCO"],
    output_path: Optional[Path] = None,
    figsize: tuple = (12, 5),
    plot_type: str = "violin"
) -> plt.Figure:
    """
    Plot distribution of metric values across thresholds (violin or box plot).
    
    Args:
        results_dir: Directory containing model results (all/ subdir)
        metric: Metric to plot distribution for
        ontologies: List of ontologies to plot
        output_path: Where to save the figure (optional)
        figsize: Figure size (width, height)
        plot_type: 'violin' or 'box'
    
    Returns:
        matplotlib Figure object
    """
    results_dir = Path(results_dir)
    # Find metrics files (handles both old and new structures)

    metrics_files = _find_metrics_files(results_dir, "metrics_full.csv")

    

    if not metrics_files:

        raise ValueError(f"No metrics_full.csv files found in {results_dir}")

    

    # Load all model results

    model_data = {}

    for model_name, csv_file in metrics_files.items():

        df = pd.read_csv(csv_file)

        model_data[model_name] = df

    

    if not model_data:

        raise ValueError(f"No metrics files found")
    
    # Create subplots
    fig, axes = plt.subplots(1, len(ontologies), figsize=figsize)
    if len(ontologies) == 1:
        axes = [axes]
    
    for ax, ont in zip(axes, ontologies):
        # Prepare data
        plot_data = []
        for model_name, df in model_data.items():
            ont_df = df[df['ns'] == ont]
            if len(ont_df) > 0 and metric in ont_df.columns:
                for val in ont_df[metric].dropna():
                    plot_data.append({
                        'Model': model_name,
                        'Value': val
                    })
        
        if not plot_data:
            continue
        
        plot_df = pd.DataFrame(plot_data)
        
        # Plot
        if plot_type == "violin":
            sns.violinplot(data=plot_df, x='Model', y='Value', ax=ax, inner='quartile')
        else:
            sns.boxplot(data=plot_df, x='Model', y='Value', ax=ax)
        
        ax.set_xlabel('Model', fontsize=11, fontweight='bold')
        ax.set_ylabel(f'{metric.upper()}', fontsize=11, fontweight='bold')
        ax.set_title(f'{ont} {metric.upper()} Distribution', fontsize=12, fontweight='bold', pad=15)
        
        # Rotate x-axis labels for better readability
        ax.set_xticklabels(ax.get_xticklabels(), rotation=90, ha='right', fontsize=8)
        ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout(rect=[0, 0.1, 1, 1])  # Leave space at bottom for rotated labels
    
    if output_path:
        _save_figure_outputs(fig, output_path, label=f"{metric} distribution")
    
    return fig


def plot_grade_metrics(
    results_dir: Union[str, Path],
    output_path: Optional[Path] = None,
    figsize: tuple = (12, 8)
) -> plt.Figure:
    """
    Plot grade metrics (Brier, ECE, GO Coherence, Hierarchy Violation) for all models.
    Creates a 2x2 subplot showing each metric across models.
    """
    results_dir = Path(results_dir)
    best_files = _find_metrics_files(results_dir, "metrics_best.csv")
    
    if not best_files:
        raise ValueError(f"No metrics_best.csv files found in {results_dir}")
    
    # Collect grade metrics for each model
    grade_metrics = ['brier', 'ece', 'go_coherence', 'hierarchy_violation']
    model_data = {metric: {} for metric in grade_metrics}
    
    for model_name, csv_file in best_files.items():
        df = pd.read_csv(csv_file)
        for metric in grade_metrics:
            if metric in df.columns:
                # Average across ontologies (excluding 'Total' if present)
                vals = df[df['ns'] != 'Total'][metric].dropna().tolist()
                if vals:
                    model_data[metric][model_name] = np.nanmean(vals)
    
    # Create 2x2 subplot
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    axes = axes.flatten()
    
    metric_labels = {
        'brier': 'Brier Score (↓)',
        'ece': 'Expected Calibration Error (↓)',
        'go_coherence': 'GO Coherence (↑)',
        'hierarchy_violation': 'Hierarchy Violation Rate (↓)'
    }
    
    for idx, metric in enumerate(grade_metrics):
        ax = axes[idx]
        data = model_data[metric]
        
        if not data:
            ax.text(0.5, 0.5, f'No {metric} data', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(metric_labels[metric], fontsize=12, fontweight='bold')
            continue
        
        models = list(data.keys())
        values = [data[m] for m in models]
        
        # Choose color palette
        n_models = len(models)
        if n_models <= 10:
            palette = sns.color_palette('tab10', n_models)
        elif n_models <= 20:
            palette = sns.color_palette('tab20', n_models)
        else:
            palette = sns.color_palette('hls', n_models)
        
        # Create bars
        x = np.arange(n_models)
        bars = ax.bar(x, values, width=0.7, color=palette, edgecolor='black', linewidth=0.6, alpha=0.9)
        
        # Add value labels
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, height + 0.01 * max(values),
                   f'{val:.3f}', ha='center', va='bottom', fontsize=8)
        
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=45, ha='right', fontsize=8)
        ax.set_ylabel('Score', fontsize=10, fontweight='bold')
        ax.set_title(metric_labels[metric], fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if output_path:
        _save_figure_outputs(fig, output_path, label="grade metrics plot")
    
    return fig


def plot_metric_comparison(
    results_dir: Union[str, Path],
    metric: str = "f",
    ontologies: List[str] = ["MFO", "BPO", "CCO"],
    output_path: Optional[Path] = None,
    figsize: tuple = (6, 6)
) -> plt.Figure:
    """
    Simple comparison bar chart: average the given metric across ontologies for each model
    and plot a bar chart. This restores the missing function expected by generate_all_plots.
    """
    results_dir = Path(results_dir)
    # Find metrics files (handles both old and new structures)

    best_files = _find_metrics_files(results_dir, "metrics_best.csv")

    

    if not best_files:

        raise ValueError(f"No metrics_best.csv files found in {results_dir}")

    

    model_vals = {}

    for model_name, csv_file in best_files.items():
        df = pd.read_csv(csv_file)
        vals = []
        for ont in ontologies:
            rows = df[df['ns'] == ont]
            if len(rows) == 0:
                continue
            # prefer rows where best_metric == metric, else take metric column mean
            bm_rows = rows[rows['best_metric'] == metric]
            if len(bm_rows) > 0 and metric in bm_rows.columns:
                vals.extend(bm_rows[metric].dropna().tolist())
            elif metric in rows.columns:
                vals.extend(rows[metric].dropna().tolist())
        if len(vals) > 0:
            model_vals[model_name] = np.nanmean(vals)

    if not model_vals:
        raise ValueError(f"No {metric} data found in results directory")

    models = list(model_vals.keys())
    values = [model_vals[m] for m in models]

    fig, ax = plt.subplots(figsize=figsize)
    # Choose a palette sized to the number of models
    n_models = len(models)
    if n_models <= 10:
        palette = sns.color_palette('tab10', n_models)
    elif n_models <= 20:
        palette = sns.color_palette('tab20', n_models)
    else:
        palette = sns.color_palette('hls', n_models)

    # Make bars leaner: explicit bar width control with matplotlib
    bar_width = 0.7
    x = np.arange(n_models)
    bars = ax.bar(x, values, width=bar_width, color=palette, edgecolor='black', linewidth=0.6, alpha=0.9)

    # X ticks/labels
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=90, ha='right', fontsize=8)

    # Add value labels above bars
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.01, f'{val:.3f}',
                ha='center', va='bottom', fontsize=8)

    ax.set_xlabel('Model', fontsize=11, fontweight='bold')
    ax.set_ylabel(metric.upper(), fontsize=11, fontweight='bold')
    ax.set_title(f'{metric.upper()} Comparison Across Models', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()

    if output_path:
        _save_figure_outputs(fig, output_path, label=f"{metric} comparison")

    return fig


def generate_all_plots(
    results_dir: Union[str, Path],
    output_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Path]:
    """
    Generate all standard plots for model comparison as PNG and PDF files.
    
    Args:
        results_dir: Directory containing model results
        output_dir: Where to save plots (defaults to results_dir/plots/)
    
    Returns:
        Dictionary mapping plot names to saved file paths
    """
    results_dir = Path(results_dir)
    
    if output_dir is None:
        output_dir = results_dir / "plots"
    else:
        output_dir = Path(output_dir)
    
    saved_files = {}
    
    print(f"\n{'='*60}")
    print("Generating visualization plots...")
    print(f"{'='*60}\n")
    
    # Check if this is a term-filtered evaluation
    term_filtered_dir = results_dir / "term_filtered"
    if term_filtered_dir.exists() and term_filtered_dir.is_dir():
        # Generate separate plots for each bin
        bins = sorted([d for d in term_filtered_dir.iterdir() if d.is_dir()])
        print(f"Found {len(bins)} term-filtered bins: {[b.name for b in bins]}")
        
        for bin_dir in bins:
            bin_name = bin_dir.name
            print(f"\nGenerating plots for bin: {bin_name}")
            
            # Create output directory for this bin
            bin_output_dir = output_dir / bin_name
            bin_output_dir.mkdir(parents=True, exist_ok=True)
            
            try:
                _generate_plots_for_targets(bin_dir, bin_output_dir, saved_files, bin_name)
            except Exception as e:
                print(f"Warning: Failed to generate plots for {bin_name}: {e}")
        
        print(f"\n{'='*60}")
        print(f"✓ All plots saved to: {output_dir}")
        print(f"{'='*60}\n")
        
    else:
        # Old structure: single evaluation, no term filtering
        output_dir.mkdir(parents=True, exist_ok=True)
        _generate_plots_for_targets(results_dir, output_dir, saved_files, "")
        
        print(f"\n{'='*60}")
        print(f"✓ All plots saved to: {output_dir}")
        print(f"{'='*60}\n")
    
    return saved_files


def _generate_plots_for_bin(
    bin_dir: Path,
    output_dir: Path,
    saved_files: Dict[str, Path],
    bin_name: str
) -> None:
    """Generate all plots for a single bin (or for non-filtered evaluation)."""
    prefix = f"{bin_name}_" if bin_name else ""
    
    # 1. PR Curves (one per ontology)
    for ont in ["MFO", "BPO", "CCO"]:
        output_path = output_dir / f"pr_curves_{ont}.png"
        try:
            plot_pr_curves(bin_dir, ontologies=[ont], output_path=output_path)
            _record_saved_outputs(saved_files, f'{prefix}pr_curves_{ont}', output_path)
        except Exception as e:
            print(f"  Warning: Could not generate PR curves for {ont}: {e}")
    
    # 2. F-max comparison
    output_path = output_dir / "fmax_comparison.png"
    try:
        plot_metric_comparison(bin_dir, metric='f', output_path=output_path)
        _record_saved_outputs(saved_files, f'{prefix}fmax_comparison', output_path)
    except Exception as e:
        print(f"  Warning: Could not generate F-max comparison: {e}")
    
    # 3. F-max distribution (violin plot)
    output_path = output_dir / "fmax_distribution.png"
    try:
        plot_metric_distribution(bin_dir, metric='f', output_path=output_path)
        _record_saved_outputs(saved_files, f'{prefix}fmax_distribution', output_path)
    except Exception as e:
        print(f"  Warning: Could not generate F-max distribution: {e}")
    
    # 4. Fmax and AUPR bar plot
    output_path = output_dir / "fmax_aupr_bar_plot.png"
    try:
        plot_fmax_aupr_bar(bin_dir, output_path=output_path)
        _record_saved_outputs(saved_files, f'{prefix}fmax_aupr_bar_plot', output_path)
    except Exception as e:
        print(f"  Warning: Could not generate Fmax/AUPR bar plot: {e}")

    # 5. Combined PR Curve
    output_path = output_dir / "pr_curves_combined.png"
    try:
        plot_combined_pr_curves_with_isolines(bin_dir, output_path=output_path)
        _record_saved_outputs(saved_files, f'{prefix}pr_curves_combined', output_path)
    except Exception as e:
        print(f"  Warning: Could not generate combined PR curves: {e}")
    
    # 6. Grade Metrics (Brier, ECE, GO Coherence, Hierarchy Violation)
    output_path = output_dir / "grade_metrics.png"
    try:
        plot_grade_metrics(bin_dir, output_path=output_path)
        _record_saved_outputs(saved_files, f'{prefix}grade_metrics', output_path)
    except Exception as e:
        print(f"  Warning: Could not generate grade metrics plot: {e}")
    
