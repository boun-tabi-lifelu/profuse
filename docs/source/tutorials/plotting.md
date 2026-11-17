# Plotting Tutorial

This tutorial covers how ProFuSE generates evaluation plots, how view-based plots work, and how to inspect model performance across similarity bins or GO term slices such as depth, IC, and frequency.

## What plotting supports

When you pass `--plot` to `profuse evaluate` or `profuse benchmark run`, ProFuSE now produces:

- Per-view plots for each saved evaluation directory.
- Precision-recall curves per ontology, with iso-F lines and the F_max point marked.
- IA-weighted precision-recall curves per ontology, when the evaluation used an IA file.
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
    pr_curves_weighted_MFO.png      # only with an IA file (also BPO, CCO; .pdf)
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

## Comparing models, seeds and test sets: `profuse plot-pr-curves`

The plots above show one evaluation directory at a time. To compare several models on the same axes, average
repeated runs (seeds), or lay out several test sets side by side, use `profuse plot-pr-curves` on evaluation outputs you
already have. It reads each run's `metrics_full.csv` and rescores nothing.

- Each curve has one point per decision threshold. The default variant is IA-weighted (`pr_w`/`rc_w`, the quantities
  behind F_max,w and AUPR_w); `--variant unweighted` and `--variant micro` are also available. The weighted columns
  exist only when the evaluation used an IA file, so choose `--variant unweighted` for runs evaluated without one.
- When a pattern matches several runs, their curve is the per-threshold mean of precision and recall, over the
  thresholds at which every run still covers at least one protein. Predictions are never averaged; each run is scored
  separately.
- The marker on a curve is the maximum-F point of the plotted curve.
- Each panel title gives the ontology and `n`, the number of proteins the curves are scored on. For the weighted
  variant these are the proteins with at least one positive-IA ground-truth term, which can be fewer than the
  unweighted count. `n` is left out, with a warning, when the models of a panel (or the runs of a model) differ.
- A `<stem>_summary.csv` written next to the figure gives, per model, ontology and test set: the number of runs and
  evaluated proteins, the mean and SD of the per-run F_max and AUPR, and the max-F point of the plotted curve. Use it
  to check the figure against your tables.
- The summary also gives the coverage at F_max: the fraction of the evaluated proteins with at least one prediction
  at that threshold. `fmax_coverage_mean` and `fmax_coverage_sd` use each run's own F_max threshold, and
  `curve_fmax_coverage` the max-F point of the plotted curve. Precision is averaged over the covered proteins only,
  so a method with low coverage (for example an alignment baseline on proteins without close homologs) has its
  precision computed on a subset of the test set.
- Figures use seaborn's default theme (`darkgrid`) in its `paper` context.

Quick comparison on one test set (patterns may use `{ontology}` and shell globs; one match per run):

```bash
profuse plot-pr-curves \
  --run "BLASTp=scores/blastp/{ontology}/All" \
  --run "MLP=scores/mlp/seed*/{ontology}/All" \
  --run "CNN=scores/cnn/seed*/{ontology}/All" \
  -o figures/pr_curves.pdf
```

Patterns are resolved against the current directory. Repeating a label adds its patterns to the same model.

For several test sets, fixed colours, or a grouped legend, write a YAML spec. Its columns become panel columns and
its ontologies become panel rows:

```yaml
variant: weighted
ontologies: [BPO, CCO, MFO]
columns: [profuse-cafa5 test, CAFA 5 NK]
root: ../outputs                     # relative patterns resolve here (default: the spec's directory)
legend_columns:                      # optional; quote labels that contain commas
  - ["BLASTp"]
  - ["MLP", "CNN"]
models:
  - label: BLASTp
    style: {color: black, linestyle: "--", marker: D}   # optional: color, linestyle, marker, linewidth
    runs:
      profuse-cafa5 test: ["scores/blastp/{ontology}/All"]
      CAFA 5 NK: ["nk/blastp/{ontology}"]
  - label: MLP
    runs:
      profuse-cafa5 test: ["scores/mlp/seed*/{ontology}/All"]
      CAFA 5 NK: ["nk/mlp_seed*/{ontology}"]
  - label: CNN
    runs:
      profuse-cafa5 test: ["scores/cnn/seed*/{ontology}/All"]
      CAFA 5 NK: ["nk/cnn_seed*/{ontology}"]
```

```bash
profuse plot-pr-curves --spec figures/pr_curves.yaml -o figures/pr_curves.pdf
```

Quote patterns that contain `{ontology}`: inside `[...]`, YAML would otherwise read `{` as the start of a mapping.

- Give the runs of every model the same way: a `{column: patterns}` mapping as above, or a plain list of patterns
  when there is a single test set. A model may leave out a column it was not evaluated on, but every column it names
  must be in `columns`.
- Models without an explicit style take the colours of seaborn's default palette in order, with dash patterns and
  markers that repeat in a fixed order. With more than ten such models, evenly spaced hues are used instead.
- `axes_style` (for example `whitegrid` or `ticks`) and `context` (for example `talk`) choose another seaborn style
  or context; `panel_width` sets the panel size in inches and `title` a figure title.
- Unknown keys, a model without `label` or `runs`, and a repeated label are reported as errors.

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

### Cell 3b: compare models and seeds on one figure

```python
from profuse.evaluation.pr_curves import plot_pr_curve_grid

fig, summary = plot_pr_curve_grid(
    {"MLP": ["scores/mlp/seed*/{ontology}/All"], "CNN": ["scores/cnn/seed*/{ontology}/All"]},
    ontologies=["BPO", "CCO", "MFO"],
    variant="weighted",
    output_path="figures/pr_curves.png",
)
summary[["model", "ontology", "n_runs", "fmax_mean", "fmax_sd"]]
```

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
