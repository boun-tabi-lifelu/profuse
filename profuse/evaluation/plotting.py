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


def plot_overall_fmax(
    results_dir: Union[str, Path],
    output_path: Optional[Path] = None,
    figsize: tuple = (10, 6)
) -> plt.Figure:
    """
    Plot overall F-max scores (averaged across all ontologies) for each model.
    
    Args:
        results_dir: Directory containing model results (best/ subdir)
        output_path: Where to save the figure (optional)
        figsize: Figure size (width, height)
    
    Returns:
        matplotlib Figure object
    """
    results_dir = Path(results_dir)
    best_dir = results_dir / "best"
    
    if not best_dir.exists():
        raise ValueError(f"Results directory not found: {best_dir}")
    
    # Load all model best metrics
    model_fmax = {}
    for csv_file in best_dir.glob("*_metrics_best.csv"):
        model_name = csv_file.stem.replace("_metrics_best", "")
        df = pd.read_csv(csv_file)
        
        # Calculate overall F-max as average across ontologies
        fmax_values = df[df['best_metric'] == 'f']['f'].values
        if len(fmax_values) > 0:
            model_fmax[model_name] = np.mean(fmax_values)
    
    if not model_fmax:
        raise ValueError("No F-max data found")
    
    # Sort models by F-max
    sorted_models = sorted(model_fmax.items(), key=lambda x: x[1], reverse=True)
    models, fmax_scores = zip(*sorted_models)
    
    # Use a large color palette for unique model colors
    n = len(models)
    if n <= 20:
        palette = sns.color_palette('tab20', n)
    else:
        palette = sns.color_palette('hls', n)
    bar_height = 0.6  # slightly thinner bars for more spacing
    y_pos = np.arange(n)
    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.barh(y_pos, fmax_scores, color=palette, alpha=0.85, height=bar_height)
    # Add value labels
    for i, (bar, score) in enumerate(zip(bars, fmax_scores)):
        ax.text(score + 0.005, bar.get_y() + bar.get_height()/2, f'{score:.3f}', 
                va='center', fontsize=10, fontweight='bold')
    ax.set_yticks(y_pos)
    ax.set_yticklabels(models, fontsize=10)
    ax.set_xlabel('Overall F-max (averaged across ontologies)', fontsize=12, fontweight='bold')
    ax.set_title('Overall Model Performance', fontsize=13, fontweight='bold', pad=15)
    ax.set_xlim([0, max(fmax_scores) * 1.15])
    ax.grid(True, alpha=0.3, axis='x')
    # Add legend for model colors
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=palette[i], edgecolor='black', label=f'Model {i+1}') for i in range(n)]
    ax.legend(handles=legend_elements, title='Model', bbox_to_anchor=(1.01, 1), loc='upper left', fontsize=9)
    plt.tight_layout(rect=[0, 0, 0.85, 1])
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved overall F-max plot to: {output_path}")
    
    return fig


def plot_combined_pr_curve(
    results_dir: Union[str, Path],
    output_path: Optional[Path] = None,
    figsize: tuple = (8, 8)
) -> plt.Figure:
    """
    Plot combined PR curve (all ontologies together) with F-score isolines.
    
    Args:
        results_dir: Directory containing model results (all/ subdir)
        output_path: Where to save the figure (optional)
        figsize: Figure size (width, height)
    
    Returns:
        matplotlib Figure object
    """
    results_dir = Path(results_dir)
    all_dir = results_dir / "all"
    
    if not all_dir.exists():
        raise ValueError(f"Results directory not found: {all_dir}")
    
    # Load all model metrics
    model_data = {}
    for csv_file in all_dir.glob("*_metrics_full.csv"):
        model_name = csv_file.stem.replace("_metrics_full", "")
        df = pd.read_csv(csv_file)
        
        # Average metrics across ontologies for each threshold
        avg_df = df.groupby('th')[['pr', 'rc', 'f']].mean().reset_index()
        model_data[model_name] = avg_df
    
    if not model_data:
        raise ValueError(f"No metrics files found in {all_dir}")
    
    # Create plot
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
        
        # Mark F-max point
        fmax_idx = df['f'].idxmax()
        if pd.notna(fmax_idx):
            fmax_row = df.loc[fmax_idx]
            # No F-max point marker (removed for cleaner look)
    
    ax.set_xlabel('Recall', fontsize=13, fontweight='bold')
    ax.set_ylabel('Precision', fontsize=13, fontweight='bold')
    ax.set_title('Combined Precision-Recall Curves\n(Averaged Across All Ontologies)', 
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
    all_dir = results_dir / "all"
    
    if not all_dir.exists():
        raise ValueError(f"Results directory not found: {all_dir}")
    
    # Load all model results
    model_data = {}
    for csv_file in all_dir.glob("*_metrics_full.csv"):
        model_name = csv_file.stem.replace("_metrics_full", "")
        df = pd.read_csv(csv_file)
        model_data[model_name] = df
    
    if not model_data:
        raise ValueError(f"No metrics files found in {all_dir}")
    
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
        out_path = Path(results_dir) / 'plots' / f'pr_curves_{ont}.png'
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved PR curve for {ont} to: {out_path}")
        plt.close(fig)
    return None


def plot_pr_curves_polar(
    results_dir: Union[str, Path],
    ontologies: List[str] = ["MFO", "BPO", "CCO"],
    output_path: Optional[Path] = None,
    figsize: tuple = (10, 8)
) -> plt.Figure:
    """
    Plot PR curves with curved precision isolines (like CAFA papers), for each ontology separately.
    Shows precision values as curved background lines.
    Color mapping: Each model is assigned a color from matplotlib's tab20 colormap, consistent across ontologies.
    
    Args:
        results_dir: Directory containing model results (all/ subdir)
        ontologies: List of ontologies to plot
        output_path: Where to save the figure (optional, ignored: saves 1 file per ontology)
        figsize: Figure size (width, height)
    
    Returns:
        None (saves one PNG per ontology)
    """
    results_dir = Path(results_dir)
    all_dir = results_dir / "all"
    
    if not all_dir.exists():
        raise ValueError(f"Results directory not found: {all_dir}")
    
    # Load all model metrics
    model_data = {}
    for csv_file in all_dir.glob("*_metrics_full.csv"):
        model_name = csv_file.stem.replace("_metrics_full", "")
        df = pd.read_csv(csv_file)
        model_data[model_name] = df
    
    if not model_data:
        raise ValueError(f"No metrics files found in {all_dir}")
    
    # Create vertical subplots
    fig, axes = plt.subplots(len(ontologies), 1, figsize=figsize)
    if len(ontologies) == 1:
        axes = [axes]
    
    colors = plt.cm.tab20(np.linspace(0, 1, len(model_data)))
    
    
    plot_df = pd.DataFrame(plot_data)
    
    if plot_df.empty:
        raise ValueError(f"No data found for metric '{metric}'")
    
    # Create plot with more space for legend
    fig, ax = plt.subplots(figsize=figsize)
    
    # Bar plot with increased spacing
    x = np.arange(len(ontologies))
    width = 0.7 / len(model_data)  # Slightly narrower bars for more spacing
    n = len(model_data)
    if n <= 20:
        palette = sns.color_palette('tab20', n)
    else:
        palette = sns.color_palette('hls', n)
    for i, model_name in enumerate(sorted(model_data.keys())):
        model_df = plot_df[plot_df['Model'] == model_name]
        values = [model_df[model_df['Ontology'] == ont]['Value'].values[0] 
                 if ont in model_df['Ontology'].values else 0 
                 for ont in ontologies]
        color = palette[i]
        ax.bar(x + i * width, values, width, label=model_name, alpha=0.85, color=color)
        # Add value labels on bars
        for j, (pos, val) in enumerate(zip(x + i * width, values)):
            if val > 0:
                ax.text(pos, val + 0.01, f'{val:.3f}', 
                        ha='center', va='bottom', fontsize=7, rotation=0, color=color)
    # Custom legend for model colors
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=palette[i], edgecolor='black', label=f'Model {i+1}') for i in range(n)]
    ax.legend(handles=legend_elements, title='Model', loc='upper center', bbox_to_anchor=(0.5, -0.12), 
             ncol=min(4, n), framealpha=0.9, fontsize=8)
    ax.set_xticks(x + width * (len(model_data) - 1) / 2)
    ax.set_xticklabels(ontologies, fontsize=10)
    
    ax.set_xlabel('Ontology', fontsize=11, fontweight='bold')
    ax.set_ylabel(f'{metric.upper()}', fontsize=11, fontweight='bold')
    ax.set_title(f'{metric.upper()} Comparison Across Models', fontsize=12, fontweight='bold', pad=15)
    ax.set_xticks(x + width * (len(model_data) - 1) / 2)
    ax.set_xticklabels(ontologies, fontsize=10)
    
    # Legend below the plot
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), 
             ncol=min(4, len(model_data)), framealpha=0.9, fontsize=8)
    
    ax.set_ylim([0, max(plot_df['Value']) * 1.15])
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout(rect=[0, 0.05, 1, 1])  # Leave space at bottom for legend
    
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved {metric} comparison to: {output_path}")
    
    return fig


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
    all_dir = results_dir / "all"
    
    if not all_dir.exists():
        raise ValueError(f"Results directory not found: {all_dir}")
    
    # Load all model results
    model_data = {}
    for csv_file in all_dir.glob("*_metrics_full.csv"):
        model_name = csv_file.stem.replace("_metrics_full", "")
        df = pd.read_csv(csv_file)
        model_data[model_name] = df
    
    if not model_data:
        raise ValueError(f"No metrics files found in {all_dir}")
    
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
    best_dir = results_dir / "best"
    if not best_dir.exists():
        raise ValueError(f"Results directory not found: {best_dir}")

    model_vals = {}
    for csv_file in best_dir.glob("*_metrics_best.csv"):
        model_name = csv_file.stem.replace("_metrics_best", "")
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
        raise ValueError(f"No {metric} data found in {best_dir}")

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
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    saved_files = {}
    
    print(f"\n{'='*60}")
    print("Generating visualization plots...")
    print(f"{'='*60}\n")
    
    # 1. PR Curves (one per ontology)
    for ont in ["MFO", "BPO", "CCO"]:
        output_path = output_dir / f"pr_curves_{ont}.png"
        plot_pr_curves(results_dir, ontologies=[ont], output_path=output_path)
        if output_path.exists():
            saved_files[f'pr_curves_{ont}'] = output_path
    
    # 2. F-max comparison
    output_path = output_dir / "fmax_comparison.png"
    plot_metric_comparison(results_dir, metric='f', output_path=output_path)
    saved_files['fmax_comparison'] = output_path
    
    # 3. F-max distribution (violin plot)
    output_path = output_dir / "fmax_distribution.png"
    plot_metric_distribution(results_dir, metric='f', output_path=output_path)
    saved_files['fmax_distribution'] = output_path
    
    # 4. Fmax and AUPR bar plot
    output_path = output_dir / "fmax_aupr_bar_plot.png"
    plot_fmax_aupr_bar(results_dir, output_path=output_path)
    saved_files['fmax_aupr_bar_plot'] = output_path

    # 5. Overall F-max
    output_path = output_dir / "overall_fmax.png"
    plot_overall_fmax(results_dir, output_path=output_path)
    saved_files['overall_fmax'] = output_path

    # 6. Combined PR Curve
    output_path = output_dir / "pr_curves_combined.png"
    plot_combined_pr_curves_with_isolines(results_dir, output_path=output_path)
    saved_files['pr_curves_combined'] = output_path
    
    # 7. PDF Report
    pdf_path = output_dir.parent / "report.pdf"
    try:
        create_pdf_report(results_dir, output_pdf=pdf_path)
        saved_files['report_pdf'] = pdf_path
    except Exception as e:
        print(f"Warning: Could not create PDF report: {e}")
    
    print(f"\n{'='*60}")
    print(f"✓ All plots saved to: {output_dir}")
    print(f"{'='*60}\n")


def create_pdf_report(
    results_dir: Union[str, Path],
    output_pdf: Optional[Union[str, Path]] = None,
    order: Optional[List[str]] = None,
    quality: int = 95,
) -> Path:
    """
    Create a multi-page PDF from PNGs found under `results_dir/plots`.

    Args:
        results_dir: path to the results folder (expects a `plots/` subfolder)
        output_pdf: optional path for the output PDF. If None, defaults to
            `results_dir/report/report.pdf`.
        order: optional list of filenames (just names, e.g. 'pr_curves_MFO.png')
            specifying the order of pages. Missing files from the order are
            skipped. Any other PNGs found will be appended after the ordered
            ones.
        quality: JPEG quality for embedded images (Pillow parameter, 1-95)

    Returns:
        Path to the written PDF file.
    """
    from PIL import Image

    results_dir = Path(results_dir)
    plots_dir = results_dir / "plots"
    if output_pdf is None:
        output_pdf = results_dir / "report.pdf"
    else:
        output_pdf = Path(output_pdf)

    if not plots_dir.exists():
        raise ValueError(f"Plots directory not found: {plots_dir}")

    # Ensure report dir exists
    output_pdf.parent.mkdir(parents=True, exist_ok=True)

    # Default order if not provided
    default_order = [
        'pr_curves_MFO.png', 'pr_curves_BPO.png', 'pr_curves_CCO.png',
        'pr_curves.png', 'fmax_comparison.png', 'fmax_distribution.png', 'fmax_aupr_bar_plot.png'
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
    
