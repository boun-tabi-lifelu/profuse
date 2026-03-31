# Experiment Scripts

The scripts are organized around shared split runners in `experiments/scripts/run/`.

## Structure

- `lib/common.sh`: shared shell helpers (`log`, `die`, `run_cmd`, repo/data defaults).
- `lib/splits.sh`: canonical GO aspect order (`MFO`, `BPO`, `CCO`).
- `run/train_and_benchmark_splits.sh`: train model per split, then run `profuse benchmark`.
- `run/inference_splits.sh`: rerun checkpoint inference per split for either the validation or test set.
- `run/train_predict_eval_precomputed_esm1b.sh`: train the pooled-ESM1b MLP workflow, infer on val/test, then benchmark val/test and test-with-val-thresholds.
- `run/baseline_and_benchmark_splits.sh`: baseline train/eval per split, then benchmark.
- `run/ensemble_and_benchmark_splits.sh`: ensemble inference per split, then benchmark.

Model-specific scripts under `deepgoplus/`, `po2go/`, `deepfri/`, `diamond/`, and `mmseqs2/` are thin wrappers around these shared runners.

## Why this layout

- Readable: one implementation of split loops and output naming.
- Repeatable: same command flow and defaults for all aspects.
- Consistent: outputs always use
  - `predictions/<benchmark_id>/<run_tag>/predictions_<ASPECT>_<exp_name>.csv`
  - `results/<benchmark_id>/<run_tag>/<aspect>/`
- Validation/test inference reruns use
  - `predictions/<output_id>/<run_tag>/<split>/predictions_<ASPECT>_<exp_name>.csv`

## Common usage

Run any wrapper directly:

```bash
bash experiments/scripts/deepgoplus/lifelu/cafa3/run_deepgoplus_s50.sh
```

All wrappers accept extra args and pass them to the shared runner, for example:

```bash
bash experiments/scripts/deepgoplus/lifelu/cafa3/run_deepgoplus_s50.sh --dry-run
bash experiments/scripts/deepfri/lifelu/pdbch/run_deepfri_struct.sh --benchmark-cpus 16
```

## Canonical runner examples

```bash
<<<<<<< HEAD
=======
bash experiments/scripts/run/train_predict_eval_precomputed_esm1b.sh \
  --run-tag esm1b_emb_v1 \
  --exp-prefix esm1b_emb_v1
```

```bash
bash experiments/scripts/run/inference_splits.sh \
  --dataset cafa3 \
  --run-tag deepgoplus_s50 \
  --exp-prefix deepgoplus_onehot_cafa3_bce_s50 \
  --split val
```

```bash
>>>>>>> origin/main
bash experiments/scripts/run/train_and_benchmark_splits.sh \
  --model deepgoplus \
  --dataset cafa3 \
  --benchmark-task cafa3 \
  --benchmark-id cafa3 \
  --run-tag deepgoplus_s50 \
  --exp-prefix deepgoplus_onehot_cafa3_bce_s50 \
  --support-threshold 50
```

Train with on-the-fly split creation and saved split artifacts:

```bash
bash experiments/scripts/run/train_and_benchmark_splits.sh \
  --model deepgoplus \
  --dataset cafa3 \
  --benchmark-task cafa3 \
  --run-tag deepgoplus_runtime_split \
  --split-type sequence_similarity \
  --split-thresholds 0.5,0.7,0.95 \
  --split-output-root predictions/cafa3/deepgoplus_runtime_split/splits
```

```bash
bash experiments/scripts/run/baseline_and_benchmark_splits.sh \
  --baseline-type diamond \
  --dataset-name cafa3 \
  --benchmark-task cafa3 \
  --benchmark-id cafa3 \
  --run-tag diamond \
  --scoring-scheme bitscore
```

Baseline with runtime temporal split:

```bash
bash experiments/scripts/run/baseline_and_benchmark_splits.sh \
  --baseline-type diamond \
  --dataset-name cafa5_t0 \
  --benchmark-task cafa5 \
  --run-tag diamond_temporal_runtime \
  --split-type temporal \
  --split-dataset cafa5_t0 \
  --split-dataset-t1 cafa5_t1
```

```bash
bash experiments/scripts/run/ensemble_and_benchmark_splits.sh \
  --dataset cafa3 \
  --benchmark-task cafa3 \
  --benchmark-id cafa3 \
  --run-tag deepgoplus_diamond_ensemble \
  --exp-prefix deepgoplus_diamond_ensemble_cafa3 \
  --ensemble-members-prefix cafa3_deepgoplus_diamond
```

## Split consistency

For dataset-backed training and inference, the most reliable setup is to use a
dataset with persisted `train` / `val` / `test` assignments.

- If split memberships are already saved in the dataset, training and inference
  both read those same records.
- If `val` is missing, the datamodule falls back to splitting the training
  records on the fly with a fixed `random_state=42`. That is deterministic, but
  the derived validation split is not persisted as part of the dataset.

Recommended approach:

1. Create the split once and save it.
2. Use that saved split dataset for both training and inference.

Example:

```bash
profuse create-split random \
  --dataset profuse-cafa5 \
  --seed 42 \
  --test-ratio 0.1 \
  --val-ratio 0.1
```
