"""Plotting functions for evaluation results visualization."""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Union

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['legend.fontsize'] = 9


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
    metrics_files = {}
    
    # Look for model-specific files (e.g., model1_metrics_full.csv)
    for csv_file in results_dir.glob(f"*_{filename}"):
        # Extract model name from filename
        model_name = csv_file.stem.replace(f"_{filename.replace('.csv', '')}", "")
        metrics_files[model_name] = csv_file
    
    # If no model-specific files found, look for single file
    if not metrics_files:
        single_file = results_dir / filename
        if single_file.exists():
            metrics_files["model"] = single_file
    
    return metrics_files


def plot_combined_pr_curves_with_isolines(
    results_dir: Union[str, Path],
    output_path: Optional[Path] = None,
    figsize: tuple = (8, 8)
) -> plt.Figure:
    """
    Plot all models' PR curves on a single plot (all ontologies together), with F-score isolines.
    """
    results_dir = Path(results_dir)
    all_dir = results_dir / "all"
    if not all_dir.exists():
        raise ValueError(f"Results directory not found: {all_dir}")
    model_data = {}
    for csv_file in all_dir.glob("*_metrics_full.csv"):
        model_name = csv_file.stem.replace("_metrics_full", "")
        df = pd.read_csv(csv_file)
        # Average metrics across ontologies for each threshold (tau)
        if 'tau' in df.columns:
            avg_df = df.groupby('tau')[['pr', 'rc', 'f']].mean().reset_index()
        else:
            avg_df = df[['pr', 'rc', 'f']]
        model_data[model_name] = avg_df
    if not model_data:
        raise ValueError(f"No metrics files found in {all_dir}")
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
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved combined PR curve to: {output_path}")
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
    best_dir = results_dir / "best"
    if not best_dir.exists():
        raise ValueError(f"Results directory not found: {best_dir}")
    model_stats = {}
    # Compute Fmax from best/ and AUPR from all/
    all_dir = results_dir / "all"
    for csv_file in best_dir.glob("*_metrics_best.csv"):
        model_name = csv_file.stem.replace("_metrics_best", "")
        df_best = pd.read_csv(csv_file)
        # Fmax per ontology
        fmax_vals = df_best[df_best['best_metric'] == 'f']['f'].values
        # Compute AUPR per ontology from full metrics
        aupr_vals = []
        for ont in df_best['ns'].unique():
            # Find corresponding full metrics file
            full_file = all_dir / f"{model_name}_metrics_full.csv"
            if not full_file.exists():
                continue
            df_full = pd.read_csv(full_file)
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
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved Fmax/AUPR bar plot to: {output_path}")
    return fig


def plot_pr_curves(
    results_dir: Union[str, Path],
    ontologies: List[str] = ["MFO", "BPO", "CCO"],
    output_path: Optional[Path] = None,  # ignored, saves one file per ontology
    figsize: tuple = (12, 12)
) -> plt.Figure:
    """
    Plot Precision-Recall curves for multiple models.
    
    Args:
        results_dir: Directory containing model results (all/ and best/ subdirs)
        ontologies: List of ontologies to plot
        output_path: Where to save the figure (optional)
        figsize: Figure size (width, height)
    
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
        # Save each ontology plot as a separate PNG
        # Use output_path if provided, otherwise default to results_dir/plots/
        if output_path:
            out_path = output_path
        else:
            out_path = Path(results_dir) / 'plots' / f'pr_curves_{ont}.png'
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved PR curve for {ont} to: {out_path}")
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
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved {metric} distribution to: {output_path}")
    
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
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved grade metrics plot to: {output_path}")
    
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
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved {metric} comparison to: {output_path}")

    return fig


def generate_all_plots(
    results_dir: Union[str, Path],
    output_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Path]:
    """
    Generate all standard plots for model comparison as PNGs.
    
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
            
            # Generate plots for this bin (models compared within this bin)
            try:
                _generate_plots_for_bin(bin_dir, bin_output_dir, saved_files, bin_name)
            except Exception as e:
                print(f"Warning: Failed to generate plots for {bin_name}: {e}")
        
        print(f"\n{'='*60}")
        print(f"✓ All plots saved to: {output_dir}")
        print(f"{'='*60}\n")
        
    else:
        # Old structure: single evaluation, no term filtering
        output_dir.mkdir(parents=True, exist_ok=True)
        _generate_plots_for_bin(results_dir, output_dir, saved_files, "")
        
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
            if output_path.exists():
                saved_files[f'{prefix}pr_curves_{ont}'] = output_path
        except Exception as e:
            print(f"  Warning: Could not generate PR curves for {ont}: {e}")
    
    # 2. F-max comparison
    output_path = output_dir / "fmax_comparison.png"
    try:
        plot_metric_comparison(bin_dir, metric='f', output_path=output_path)
        saved_files[f'{prefix}fmax_comparison'] = output_path
    except Exception as e:
        print(f"  Warning: Could not generate F-max comparison: {e}")
    
    # 3. F-max distribution (violin plot)
    output_path = output_dir / "fmax_distribution.png"
    try:
        plot_metric_distribution(bin_dir, metric='f', output_path=output_path)
        saved_files[f'{prefix}fmax_distribution'] = output_path
    except Exception as e:
        print(f"  Warning: Could not generate F-max distribution: {e}")
    
    # 4. Fmax and AUPR bar plot
    output_path = output_dir / "fmax_aupr_bar_plot.png"
    try:
        plot_fmax_aupr_bar(bin_dir, output_path=output_path)
        saved_files[f'{prefix}fmax_aupr_bar_plot'] = output_path
    except Exception as e:
        print(f"  Warning: Could not generate Fmax/AUPR bar plot: {e}")

    # 5. Combined PR Curve
    output_path = output_dir / "pr_curves_combined.png"
    try:
        plot_combined_pr_curves_with_isolines(bin_dir, output_path=output_path)
        saved_files[f'{prefix}pr_curves_combined'] = output_path
    except Exception as e:
        print(f"  Warning: Could not generate combined PR curves: {e}")
    
    # 6. Grade Metrics (Brier, ECE, GO Coherence, Hierarchy Violation)
    output_path = output_dir / "grade_metrics.png"
    try:
        plot_grade_metrics(bin_dir, output_path=output_path)
        saved_files[f'{prefix}grade_metrics'] = output_path
    except Exception as e:
        print(f"  Warning: Could not generate grade metrics plot: {e}")
    
    # 7. PDF Report
    pdf_path = output_dir / "report.pdf"
    try:
        create_pdf_report(output_dir, output_pdf=pdf_path)
        saved_files[f'{prefix}report_pdf'] = pdf_path
    except Exception as e:
        print(f"  Warning: Could not create PDF report: {e}")


def create_pdf_report(
    plots_dir: Union[str, Path],
    output_pdf: Optional[Union[str, Path]] = None,
    order: Optional[List[str]] = None,
    quality: int = 95,
) -> Path:
    """
    Create a multi-page PDF from PNGs found in plots_dir.

    Args:
        plots_dir: path to the directory containing plot PNG files
        output_pdf: optional path for the output PDF. If None, defaults to
            `plots_dir/report.pdf`.
        order: optional list of filenames (just names, e.g. 'pr_curves_MFO.png')
            specifying the order of pages. Missing files from the order are
            skipped. Any other PNGs found will be appended after the ordered
            ones.
        quality: JPEG quality for embedded images (Pillow parameter, 1-95)

    Returns:
        Path to the written PDF file.
    """
    from PIL import Image

    plots_dir = Path(plots_dir)
    if output_pdf is None:
        output_pdf = plots_dir / "report.pdf"
    else:
        output_pdf = Path(output_pdf)

    if not plots_dir.exists():
        raise ValueError(f"Plots directory not found: {plots_dir}")

    # Ensure report dir exists
    output_pdf.parent.mkdir(parents=True, exist_ok=True)

    # Default order if not provided
    default_order = [
        'pr_curves_MFO.png', 'pr_curves_BPO.png', 'pr_curves_CCO.png',
        'fmax_comparison.png', 'fmax_distribution.png', 'fmax_aupr_bar_plot.png',
        'pr_curves_combined.png', 'grade_metrics.png'
    ]

    chosen = []
    seen = set()

    if order is None:
        order = default_order

    # Add ordered files first (if they exist)
    for name in order:
        p = plots_dir / name
        if p.exists() and p.suffix.lower() in {'.png', '.jpg', '.jpeg'}:
            chosen.append(p)
            seen.add(p.name)

    # Append any other png files not yet included (sorted for stability)
    for p in sorted(plots_dir.glob('*.png')):
        if p.name in seen:
            continue
        chosen.append(p)

    if not chosen:
        raise ValueError(f"No PNG images found in {plots_dir}")

    # Open images and convert to RGB (required for PDF saving)
    pil_imgs = []
    for p in chosen:
        try:
            im = Image.open(p).convert('RGB')
            pil_imgs.append(im)
        except Exception:
            # skip unreadable images but continue
            continue

    if not pil_imgs:
        raise ValueError("No readable images to write to PDF")

    # Save first image then append the rest
    first, rest = pil_imgs[0], pil_imgs[1:]
    first.save(output_pdf, save_all=True, append_images=rest, quality=quality)

    print(f"✓ Saved PDF report to: {output_pdf}")
    return output_pdf
    
