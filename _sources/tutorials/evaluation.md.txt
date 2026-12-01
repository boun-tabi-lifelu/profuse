# Evaluation and Benchmarking

This page covers:
- `profuse evaluate` for path-based evaluation
- `profuse benchmark` for registered benchmarks
- Comparing baseline, neural and ensemble predictions on the same benchmark

## Evaluation entrypoints

### 1) `profuse evaluate`

Takes explicit inputs for:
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

The predictions argument can be a single prediction file or a directory of prediction files.

### 2) `profuse benchmark run`

Evaluates on a registered benchmark with its standard resources.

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
- `--filter-by-predictions`: restrict the ground truth to proteins present in the predictions (reduces memory; may bias metrics)
- `--term-filters`: stratified evaluation by `ic`, `depth`, or `frequency`
- `--plot`: generate plots

## Term-slice evaluation

Compute metrics stratified by term properties:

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

## Comparing baseline, neural and ensemble predictions

Evaluate all prediction files on the same benchmark split, with the same ontology and IA file.

### Step 1: Generate prediction files

- Baseline: `profuse train-baseline ...` or `profuse baseline ...`
- Neural: `profuse train ...`
- Ensemble: `profuse ensemble ...`

### Step 2: Evaluate each prediction file on the same benchmark

```bash
profuse benchmark run cafa3 predictions/cafa3/mmseqs2/predictions_MFO_mmseqs2.csv --split test --save-dir results/cafa3/mmseqs2/mfo
profuse benchmark run cafa3 predictions/cafa3/deepgoplus_s50/predictions_MFO_deepgoplus_s50.csv --split test --save-dir results/cafa3/deepgoplus_s50/mfo
profuse benchmark run cafa3 predictions/cafa3/ensemble/predictions_MFO_ensemble.csv --split test --save-dir results/cafa3/ensemble/mfo
```

### Step 3: Compare metrics

Each results folder contains `metrics_best.csv` with Fmax, Smin, AUPR and the other metrics.

## Multi-aspect submission assembly

To combine separate MFO/BPO/CCO prediction files into one file:

```bash
profuse collect-predictions \
  --aspects MFO,BPO,CCO \
  --predictions-dir predictions/cafa5/mmseqs2 \
  --baseline-type mmseqs2 \
  --output submission.csv \
  --output-dir predictions/cafa5/mmseqs2
```

## Plots

Per-view precision-recall curves, similarity-bin comparisons, GO depth / IC / frequency comparison plots and Python plotting snippets are covered in [Plotting](plotting.md).
