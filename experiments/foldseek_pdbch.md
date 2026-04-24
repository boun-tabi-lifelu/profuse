# Foldseek Baseline On `pdbch`

`FoldseekBaseline` can now be used as a structural-homology baseline for the
`pdbch` benchmark, analogous to the sequence-transfer baselines
(`mmseqs2`, `diamond`, `blast`). The runner stages the train and test
structures automatically from `pdbch` record metadata, builds a Foldseek
database on the train split, and transfers GO annotations from structural
neighbors.

## Scope

Use this for:

- train/eval on the built-in `pdbch` split
- inference against a previously trained `pdbch` Foldseek database
- optional HF Hub artifact loading/pushing, matching the other baseline flows

This guide assumes you run commands from the repo root.

## Setup

Install the project plus training extras, and confirm Foldseek is on `PATH`.

```bash
export ROOT=$PWD
export ASPECT=MFO

pip install -e .
pip install -e ".[training,hf]"

foldseek --version
profuse download-dataset --benchmark pdbch
```

For the experiment-config dataset shortcut used below:

```bash
export PDBCH_DIR=$ROOT/data/benchmarks/PDBch
```

## Train And Evaluate On `pdbch`

This uses the built-in `pdbch` split. The baseline runner resolves the PDB
files referenced by the dataset records and stages Foldseek-friendly symlink
directories under `baseline.work_dir`.

```bash
export RUN=foldseek_${ASPECT,,}
export WORK_DIR=$ROOT/models/pdbch/$ASPECT/$RUN
export PRED_DIR=$ROOT/predictions/pdbch/$RUN
export RESULTS_DIR=$ROOT/results/pdbch/foldseek/$ASPECT

python -m profuse.baseline \
  mode=train_eval \
  baseline=foldseek \
  dataset=pdb \
  dataset.source=$PDBCH_DIR \
  dataset.aspect=$ASPECT \
  exp_name=$RUN \
  baseline.scoring_scheme=best_hit \
  baseline.k=300 \
  baseline.e_value=1e-3 \
  baseline.foldseek_sensitivity=9.5 \
  baseline.structure_suffix=.pdb \
  baseline.similarity_metric=pident \
  baseline.work_dir=$WORK_DIR \
  output_dir=$PRED_DIR
```

Evaluate the prediction CSV written by the baseline run:

```bash
profuse benchmark run \
  $PDBCH_DIR \
  $PRED_DIR/predictions_${ASPECT}_foldseek.csv \
  --split test \
  --save-dir $RESULTS_DIR/overall
```

Notes:

- `baseline.scoring_scheme=best_hit` is the simplest transfer rule and is a
  good starting point for the structural baseline.
- If you want TM-score-weighted transfer instead, switch both:
  `baseline.similarity_metric=tm_score`
  `baseline.scoring_scheme=tm_score`
- The staged Foldseek directories live under:
  `baseline.work_dir/foldseek_train_structs` and
  `baseline.work_dir/foldseek_query_structs`

## Push Artifacts To HF Hub

If you want to reuse the trained database elsewhere, push the baseline
artifacts after the train/eval run:

```bash
export HF_ORG=your-org
export HF_TOKEN=...

python -m profuse.baseline \
  mode=train_eval \
  baseline=foldseek \
  dataset=pdb \
  dataset.source=$PDBCH_DIR \
  dataset.aspect=$ASPECT \
  exp_name=$RUN \
  baseline.work_dir=$WORK_DIR \
  baseline.push_to_hub=true \
  baseline.hub_repo_id=$HF_ORG/pdbch_foldseek_${ASPECT,,} \
  baseline.hub_private=true \
  baseline.hub_token=$HF_TOKEN \
  output_dir=$PRED_DIR
```

## Inference With A Local Foldseek Database

Inference for Foldseek is structure-based. Provide a flat query-structure
directory whose files are named:

```text
<query_uid><structure_suffix>
```

For the commands below, that means files like `Q12345.pdb`, `1abc_A.pdb`, etc.

```bash
export QUERY_DIR=/absolute/path/to/query_structures
export OUT_DIR=$ROOT/predictions/pdbch/${RUN}_inference
```

If `$WORK_DIR` already contains a trained Foldseek database and
`train_records.pkl`, run:

```bash
python -m profuse.baseline \
  mode=inference \
  baseline=foldseek \
  dataset=pdb \
  dataset.source=$PDBCH_DIR \
  dataset.aspect=$ASPECT \
  dataset.dataset_name=pdbch \
  exp_name=${RUN}_inference \
  baseline.work_dir=$WORK_DIR \
  baseline.query_input_dir=$QUERY_DIR \
  baseline.structure_suffix=.pdb \
  output_dir=$OUT_DIR
```

Optional:

- add `dataset.fasta_path=/path/to/query.fasta` if you also want the query
  sequences loaded into the in-memory `ProteinDataset`
- change `baseline.structure_suffix` if your query files are `.cif`,
  `.mmcif`, or another consistent suffix

If `$WORK_DIR` does not already contain the trained Foldseek database, the same
command can auto-build it from the `pdbch` training split before running
inference, as long as `dataset=pdb` points at the benchmark root.

## Inference From HF Hub Artifacts

To skip the local `baseline.work_dir` database and load the baseline artifacts
from HF Hub instead:

```bash
python -m profuse.baseline \
  mode=inference \
  baseline=foldseek \
  baseline.load_from_hub=true \
  baseline.hub_repo_id=$HF_ORG/pdbch_foldseek_${ASPECT,,} \
  baseline.hub_token=$HF_TOKEN \
  dataset=pdb \
  dataset.source=$PDBCH_DIR \
  dataset.aspect=$ASPECT \
  dataset.dataset_name=pdbch \
  baseline.query_input_dir=$QUERY_DIR \
  baseline.structure_suffix=.pdb \
  output_dir=$OUT_DIR
```

## Expected Outputs

After train/eval:

- Foldseek database artifacts under `baseline.work_dir`
- staged train/query structure symlink directories under `baseline.work_dir`
- prediction CSV at `output_dir/predictions_${ASPECT}_foldseek.csv`

After inference:

- prediction CSV at `output_dir/predictions_${ASPECT}_foldseek.csv`
- incremented filenames if that path already exists
