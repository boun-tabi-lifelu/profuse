# Plotting Tutorial

This tutorial covers how ProFuSE generates evaluation plots, how view-based plots work, and how to inspect model performance across similarity bins or GO term slices such as depth, IC, and frequency.

## What plotting supports

When you pass `--plot` to `profuse evaluate` or `profuse benchmark run`, ProFuSE now produces:

- Per-view plots for each saved evaluation directory.
- Precision-recall curves per ontology.
- Combined precision-recall curves across ontologies.
- Metric summaries such as Fmax, AUPR, and calibration-style grade metrics.
- Cross-view comparison plots when multiple views exist.

Cross-view plots are generated automatically for:

- Protein subset views such as sequence-similarity bins from `--test-subset-manifest`.
- Term-slice views such as GO `depth`, `ic`, or `frequency` bins from `--term-filters`.
- Subset-specific term-slice views when both mechanisms are used together.

## Output layout

For a plain evaluation:

```text
results/
  plots/
    pr_curves_MFO.png
    pr_curves_MFO.pdf
    pr_curves_BPO.png
    pr_curves_BPO.pdf
    pr_curves_CCO.png
    pr_curves_CCO.pdf
    pr_curves_combined.png
    pr_curves_combined.pdf
    fmax_comparison.png
    fmax_comparison.pdf
    fmax_distribution.png
    fmax_distribution.pdf
    fmax_aupr_bar_plot.png
    fmax_aupr_bar_plot.pdf
    grade_metrics.png
    grade_metrics.pdf
```

For evaluations with multiple views:

```text
results/
  All/
  subset_seq_40/
  subset_seq_50/
  All_terms_depth_0_3/
  All_terms_depth_3_max/
  plots/
    All/
    subset_seq_40/
    subset_seq_50/
    All_terms_depth_0_3/
    All_terms_depth_3_max/
    views/
      view_subset_fmax.png
      view_subset_fmax.pdf
      view_subset_aupr.png
      view_subset_aupr.pdf
      view_term_depth_fmax.png
      view_term_depth_fmax.pdf
```

Each figure is saved as both `.png` and `.pdf`. ProFuSE no longer emits a single bundled `report.pdf`.

## CLI example: similarity-bin plots

Use a test subset manifest to define view bins such as `seq_40` and `seq_50`.

```bash
profuse benchmark run cafa3-s50 predictions.tsv \
  --save-dir results/cafa3_similarity \
  --test-subset-manifest data/benchmarks/cafa3-s50_seq_subsets/test.csv \
  --test-subset seq_40 \
  --test-subset seq_50 \
  --plot
```

This produces:

- Per-view plots under `results/cafa3_similarity/plots/subset_seq_40/` and `.../subset_seq_50/`
- A cross-view summary under `results/cafa3_similarity/plots/views/view_subset_fmax.*`

## CLI example: GO depth plots

Use term filters to create GO depth slices and generate both per-slice and cross-slice plots.

```bash
profuse benchmark run cafa5 predictions.tsv \
  --save-dir results/cafa5_depth \
  --term-filters "depth:0-3;depth:3-6;depth:6-max" \
  --plot
```

This produces:

- Slice-local plots under directories such as `results/cafa5_depth/plots/All_terms_depth_0_3/`
- Cross-slice summaries under `results/cafa5_depth/plots/views/view_term_depth_fmax.*`

You can do the same with:

```bash
--term-filters "ic:0-5;ic:5-max"
--term-filters "frequency:0-100;frequency:100-max"
```

## Combined example: similarity plus GO depth

You can combine subset views and term-slice views in one evaluation.

```bash
profuse evaluate \
  data/benchmarks/cafa3-s50/dataset.json \
  predictions.tsv \
  --go-obo data/benchmarks/cafa3-s50/go-basic.obo \
  --test-subset-manifest data/benchmarks/cafa3-s50_seq_subsets/test.csv \
  --test-subset seq_50 \
  --term-filters "depth:0-3;depth:3-max" \
  --save-dir results/cafa3_combo \
  --plot
```

This creates:

- Base plots for `All`
- Subset plots for `subset_seq_50`
- Term-slice plots for `All_terms_depth_*`
- Subset-specific term-slice plots for `subset_seq_50_terms_depth_*`
- Cross-view summaries under `results/cafa3_combo/plots/views/`

## Notebook-style walkthrough

The current docs build uses MyST Markdown, not an executable notebook runtime, so the cells below are notebook-friendly copy/paste blocks rather than live notebook cells.

### Cell 1: imports

```python
from pathlib import Path

from profuse.evaluation.plotting import (
    generate_all_plots,
    plot_pr_curves,
    plot_view_metric_comparison,
)
```

### Cell 2: generate all plots from an existing results directory

```python
results_dir = Path("results/cafa3_similarity")
saved = generate_all_plots(results_dir)
sorted(saved)[:10]
```

### Cell 3: regenerate only precision-recall curves

```python
plot_pr_curves(
    results_dir,
    ontologies=["MFO", "BPO", "CCO"],
    output_path=results_dir / "plots" / "pr_curves_MFO.png",
)
```

If you pass a single ontology, the explicit `output_path` is used directly and both `.png` and `.pdf` variants are written.

### Cell 4: compare performance across similarity views

```python
plot_view_metric_comparison(
    results_dir,
    family="subset",
    metric="f",
    output_path=results_dir / "plots" / "views" / "view_subset_fmax.png",
)
```

### Cell 5: compare performance across GO depth slices

```python
depth_results = Path("results/cafa5_depth")

plot_view_metric_comparison(
    depth_results,
    family="term_depth",
    metric="f",
    output_path=depth_results / "plots" / "views" / "view_term_depth_fmax.png",
)
```

### Cell 6: compare AUPR across GO depth slices

```python
plot_view_metric_comparison(
    depth_results,
    family="term_depth",
    metric="aupr",
    output_path=depth_results / "plots" / "views" / "view_term_depth_aupr.png",
)
```

## Choosing the right view

- Use subset views when you want to compare performance across sequence-similarity regimes or other protein-level partitions.
- Use `depth` slices when you want to know whether a model is stronger on shallow versus specific GO terms.
- Use `ic` slices when you want to compare common versus information-rich annotations.
- Use `frequency` slices when you want support-based slices that are easy to interpret against dataset coverage.

## Practical recommendations

1. Keep the same benchmark, OBO, IA source, and threshold settings when comparing view plots.
2. Use `view_subset_fmax.*` to diagnose performance across similarity bins.
3. Use `view_term_depth_fmax.*` or `view_term_ic_fmax.*` to diagnose performance across GO term difficulty.
4. Inspect per-view precision-recall curves alongside the cross-view summary plots.
