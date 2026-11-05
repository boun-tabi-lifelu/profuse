# MMseqs2/Foldseek Scoring Sweep With Validation Meta-Ensemble

> **Final test set (2026-11-05).** Results here use the earlier profuse-cafa5 val/test files. The final releases keep only each protein's target aspects under the CAFA 5 13-code evidence rule (test: 582 proteins, 10,916 annotations; training unchanged); see [profuse_cafa5_final.md](profuse_cafa5_final.md). The models and predictions behind the paper tables are collected in `outputs/paper_final/`.

## Goal

Run MMseqs2 and Foldseek homology baselines under multiple GO-term scoring schemes, keep every scoring variant as a separate member, then train a meta-learner on validation predictions and apply it to test predictions.

This experiment is designed to answer two questions:

- Which scoring schemes are strongest individually for sequence and structure search?
- Does a validation-trained meta-learner improve over the best single scoring member by combining complementary scoring signals?

## Runner

```bash
python experiments/scripts/run_mmseqs_foldseek_scoring_meta_ensemble.py \
  --dataset-source data/benchmarks/profuse-cafa5 \
  --dataset-format null \
  --dataset-name profuse-cafa5 \
  --structures-dir data/benchmarks/profuse-cafa5 \
  --structure-suffix .pdb \
  --aspects MFO,BPO,CCO \
  --output-root experiments/runs/mmseqs_foldseek_scoring_meta_ensemble
```

Use `--no-run-foldseek` for a sequence-only run, or `--no-run-mmseqs` for a structure-only run.

## Default Scoring Members

MMseqs2 members:

- `best_hit`
- `bitscore`
- `bitscore_identity`
- `query_norm_identity`
- `template_norm_identity`
- `aligned_norm_identity`
- `identity`
- `template_frequency`
- `max_query_norm_identity`
- `max_template_norm_identity`
- `max_aligned_norm_identity`
- `max_identity`

Foldseek members use the same list plus:

- `tm_score`
- `max_tm_score`

To run a smaller sweep:

```bash
python experiments/scripts/run_mmseqs_foldseek_scoring_meta_ensemble.py \
  --aspects MFO \
  --mmseqs-scoring bitscore,bitscore_identity,max_identity \
  --foldseek-scoring tm_score,max_tm_score,bitscore_identity \
  --output-root experiments/runs/mmseqs_foldseek_scoring_meta_ensemble_small
```

## Meta-Learner

The script trains a `RandomForestClassifier` through `MetaLearnerCombiner` using validation predictions as features and validation multi-hot labels as targets. The fitted estimator is saved per aspect and applied to test predictions.

Important: this requires a dataset with persisted `train`, `val`, and `test` splits. The meta-learner is not trained on the test split.

## Output Layout

For each aspect:

```text
experiments/runs/mmseqs_foldseek_scoring_meta_ensemble/
  MFO/
    label_map.json
    members.json
    summary.json
    models/
      mmseqs2/
      foldseek/
    predictions/
      val/
        mmseqs2_bitscore.csv
        foldseek_tm_score.csv
        ensemble_meta_rf.csv
      test/
        mmseqs2_bitscore.csv
        foldseek_tm_score.csv
        ensemble_meta_rf.csv
    meta_learner/
      random_forest.joblib
```

The final test ensemble file is:

```text
<output-root>/<ASPECT>/predictions/test/ensemble_meta_rf.csv
```

## Benchmarking

Example for MFO:

```bash
profuse benchmark run \
  data/benchmarks/profuse-cafa5 \
  experiments/runs/mmseqs_foldseek_scoring_meta_ensemble/MFO/predictions/test/ensemble_meta_rf.csv \
  --split test \
  --save-dir results/profuse-cafa5/mmseqs_foldseek_scoring_meta_ensemble/test/mfo
```

Benchmark individual members by replacing `ensemble_meta_rf.csv` with any member CSV in the same directory.

## Notes

- Foldseek needs structure files resolvable by protein UID. Pass `--structures-dir` if the structures are not under `--dataset-source`.
- The default sweep is intentionally broad and can be expensive: per aspect it runs 12 MMseqs2 scoring outputs and 14 Foldseek scoring outputs for both validation and test.
- The alignment database is built once per method/aspect; scoring variants are emitted separately.
- Use `--prediction-threshold` or `--topk` to reduce dense meta-ensemble output size.
- Use `--force` to overwrite existing prediction CSVs under the output root.
