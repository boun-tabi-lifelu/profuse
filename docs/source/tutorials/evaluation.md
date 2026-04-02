# Evaluation and Benchmarking Tutorial

This tutorial covers:
- `profuse evaluate` for path-based evaluation
- `profuse benchmark` for registered benchmark workflows
- Comparing different model components (baseline, neural, ensemble)

## Two evaluation entrypoints

## 1) `profuse evaluate`

Use when you want explicit control over:
- ground-truth source
- ontology file
- IA file
- evaluation settings

```bash
profuse evaluate \
  data/benchmarks/cafa5/dataset.json \
  predictions/my_model.csv \
  --go-obo data/benchmarks/cafa5/go-basic.obo \
  --ia-file data/benchmarks/cafa5/IA.txt \
  --save-dir results/evaluate_run
```

You can pass a single prediction file or a directory of prediction files.

## 2) `profuse benchmark run`

Use for registered benchmarks with standard resources.

```bash
profuse benchmark run cafa5 predictions/my_model.csv --split test --save-dir results/cafa5_run
```

Resource resolution order:
- GO OBO: explicit `--go-obo` > `--go-obo-version` > bundled benchmark OBO
- IA: explicit `--ia-file` > bundled `IA.txt` / `IA_computed.txt` > computed from train split

## Benchmark discovery

List available benchmarks:

```bash
profuse benchmark list
```

Show benchmark details/statistics:

```bash
profuse benchmark show cafa5
profuse benchmark show cafa5 --refresh
profuse benchmark show cafa5 --propagate
```

## Core options (both evaluate and benchmark run)

- `--valid-rel`: GO relations for propagation (default includes `is_a, part_of`)
- `--propagate-mode`: propagation behavior (`fill`, etc.)
- `--th-step`: threshold resolution for CAFA curves
- `--n-cpu`: parallelism
- `--exclude-generic`: remove generic terms
- `--exclude-terms`: explicit GO-term exclusion list
- `--filter-by-predictions`: memory-saving evaluation mode
- `--term-filters`: stratified evaluation by `ic`, `depth`, or `frequency`
- `--plot`: generate plots

## Term-slice benchmarking

Run stratified metrics by term properties:

```bash
profuse benchmark run cafa5 predictions/my_model.csv \
  --term-filters "ic:0-5;ic:5-max" \
  --save-dir results/cafa5_ic_slices
```

Other examples:

```bash
--term-filters "depth:0-3;depth:3-max"
--term-filters "frequency:0-100;frequency:100-max"
```

## Benchmarking components: baseline vs neural vs ensemble

Use a common benchmark split and compare outputs side-by-side.

### Step 1: Generate prediction files

- Baseline: `profuse train-baseline ...` or `python -m profuse.baseline ...`
- Neural: `python -m profuse.train ...`
- Ensemble: `python -m profuse.ensemble ...`

### Step 2: Evaluate each prediction file on the same benchmark

```bash
profuse benchmark run cafa3 predictions/cafa3/mmseqs2/predictions_MFO_mmseqs2.csv --split test --save-dir results/cafa3/mmseqs2/mfo
profuse benchmark run cafa3 predictions/cafa3/deepgoplus_s50/predictions_MFO_deepgoplus_s50.csv --split test --save-dir results/cafa3/deepgoplus_s50/mfo
profuse benchmark run cafa3 predictions/cafa3/ensemble/predictions_MFO_ensemble.csv --split test --save-dir results/cafa3/ensemble/mfo
```

### Step 3: Compare metrics

Inspect saved `metrics_best.csv` files under each results folder for direct comparison of Fmax, Smin, AUPR, and other metrics.

## Multi-aspect submission assembly

When you have separate MFO/BPO/CCO prediction files:

```bash
profuse collect-predictions \
  --aspects MFO,BPO,CCO \
  --predictions-dir predictions/cafa5/mmseqs2 \
  --baseline-type mmseqs2 \
  --output submission.csv \
  --output-dir predictions/cafa5/mmseqs2
```

## Practical recommendations

1. Use `profuse benchmark run` for reproducible benchmark reporting.
2. Use `profuse evaluate` for custom datasets or non-registered workflows.
3. Keep ontology and IA choices fixed across model comparisons.
4. Use term filters to diagnose where each component helps most.

## Plotting follow-up

For a dedicated walkthrough of:

- per-view precision-recall curves
- similarity-bin comparisons
- GO depth / IC / frequency comparison plots
- notebook-style plotting snippets

see [Plotting Tutorial](plotting.md).
