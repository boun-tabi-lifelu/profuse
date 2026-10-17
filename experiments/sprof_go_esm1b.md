# SPROF-GO with ESM-1b Residue Embeddings

SPROF-GO (Yuan et al., *Briefings in Bioinformatics* 2023,
[biomed-AI/SPROF-GO](https://github.com/biomed-AI/SPROF-GO)) predicts GO terms
from per-residue language-model embeddings in three steps:

1. a residue MLP and 8-head attention pooling, followed by an output MLP;
2. training under a GO-hierarchy max constraint (C-HMCNN MCM + MCLoss);
3. homology label diffusion of the predictions over a DIAMOND graph (S2F).

SPROF-GO uses ProtT5-XL (1024-d) embeddings. This guide trains the same model
in profuse on ESM-1b residue embeddings (1280-d).

Status (2026-10-17): implemented and smoke-tested on `profuse-cafa5-l-min10`
MFO. The 5-seed runs have not been done yet.

Use the shared conventions in [experiments_overview.md](experiments_overview.md)
first.

## Components

| SPROF-GO | profuse | Config |
|---|---|---|
| Residue MLP + 8-head attention pooling (`input_block`, `hidden_block`, `ATFC`) | `MultiHeadAttentionPooling` (`profuse/models/pooling/attention.py`) | `pooling=attention` |
| Output MLP 2048 → 2048 → C | `FunctionPredictionHead` with `hidden_dims: [2048]` | `prediction_head/common_mlp` |
| Hierarchy max at inference (`max(h * CM)`) | `HierarchyMaxConstraint` (`profuse/models/hierarchy.py`), applied by `BaseModel` in eval mode only | `hierarchy_constraint: max` in the model config |
| Hierarchy max in training (MCLoss) | `MaxConstraintLoss` (`profuse/models/losses/hierarchy.py`): BCE on the label-aware max | `objective=mcloss` |
| 5 models per ontology, averaged | 5 seeds, prediction CSVs averaged | `seed=1..5` |
| Label diffusion (`label_diffusion.py`) | `LabelDiffusionBaseline` (`profuse/models/baselines/label_diffusion.py`) | `baseline=label_diffusion` |

The model config is
[configs/model/sprof_go_esm1b.yaml](configs/model/sprof_go_esm1b.yaml).

How the pieces fit:

- The hierarchy is the GO DAG over `is_a` + `part_of` (the relations used for
  label propagation), restricted to the label map. It is built from
  `dataset.go_obo_path` when the model is bound to the dataset and is saved in
  the checkpoint. MFO on `profuse-cafa5-l-min10` has 2,482 labels and 13,489
  ancestor → descendant pairs.
- The max is taken on logits, which is equivalent because sigmoid is
  monotone, over a sparse pair list rather than SPROF-GO's dense (C, C)
  matrix. `tests/models/test_hierarchy.py` checks the result against
  SPROF-GO's formulas.
- In training the model passes raw logits to the objective, because MCLoss
  needs them. `model=sprof_go_esm1b` + `objective=mcloss` reproduces C-HMCNN.
  Using `objective=bce` with the same model trains without the constraint and
  applies the max only to predictions.
- Label diffusion is transductive over each prediction batch of up to 5,000
  queries, the same cap as SPROF-GO's `predict.py`. The reference set is train
  + val (`include_val_in_reference: true`), as in SPROF-GO. With
  `baseline.prior_predictions`, the model's scores are diffused in the model's
  label space (read from the CSV's `*.go_terms_to_ids.json` sidecar). Without
  it, only the seed proteins' labels are diffused.

## Differences from SPROF-GO

- **Embeddings:** ESM-1b truncates at 1,022 residues. SPROF-GO trains ProtT5
  on sequences of up to 2,000 residues, dropping longer ones, and predicts on
  up to 5,000. There is no min-max scaling of inputs; the first LayerNorm
  handles scale.
- **Output MLP:** ReLU without a LayerNorm. SPROF-GO uses Linear → LeakyReLU →
  LayerNorm → Dropout → Linear. Weights use PyTorch's default init instead of
  Xavier.
- **Label set:** the benchmark vocabulary (`l-min10`: terms with ≥ 10 training
  proteins; MFO 2,482 terms). SPROF-GO keeps terms with ≥ 50 samples (MF 790,
  BP 4,766, CC 667). Use `profuse-cafa5-l-min50` for a closer match.
- **Model selection:** early stopping and checkpointing monitor `val_loss`,
  which is BCE on the constrained validation predictions. The paper says only
  "validation performance".
- **Label diffusion:** the graph diagonal is set to 1 explicitly (SPROF-GO
  relies on DIAMOND self-hits), and the kernel rows come from a sparse LU solve
  instead of a full sparse inverse. `tests/models/test_label_diffusion.py`
  compares the result with SPROF-GO's code.

## Shared setup

Run from the repo root; the model config uses repo-relative embedding paths.

```bash
export ROOT=$PWD
export ASPECT=MFO
export BENCHMARK_ID=profuse-cafa5-l-min10
export BENCHMARK_DIR=$ROOT/data/benchmarks/$BENCHMARK_ID
export GO_OBO=$ROOT/data/benchmarks/cafa5/go-basic.obo
export IA_FILE=$ROOT/data/benchmarks/cafa5/IA.txt
export RES_STORE=$ROOT/data/embedding_store/profuse-cafa5-esm1b-residue-all-trimmed-memmap
export PRED_ROOT=$ROOT/predictions/sprof_go_esm1b
export RESULTS_ROOT=$ROOT/results/sprof_go_esm1b
```

Inputs:

- ESM-1b residue embeddings: the shard manifest in
  `data/embeddings/profuse-cafa5-esm1b-residue-all` and the trimmed memmap in
  `$RES_STORE` (`embeddings.npy` + `embeddings_index.json`). See
  [deepgoplus_family.md](deepgoplus_family.md) for building residue
  embeddings.
- DIAMOND ≥ 2.1 on `PATH` (the `profuse` conda env has 2.1.11).

## Train

SPROF-GO settings: Adam (lr 2e-4, betas (0.9, 0.99), weight decay 1e-5),
batch size 20, at most 30 epochs, early-stopping patience 4, five seeds.
`offset_sampler_seed` is fixed at 42 unless overridden, so set it per seed to
vary the data order as well as the initialisation.

```bash
for SEED in 1 2 3 4 5; do
  RUN=sprof_go_esm1b_${ASPECT,,}_seed${SEED}
  CUDA_VISIBLE_DEVICES=0 python -m profuse.train \
    model=sprof_go_esm1b \
    objective=mcloss \
    dataset=profuse-cafa5 \
    dataset.source=$BENCHMARK_DIR \
    dataset.format=null \
    dataset.dataset_name=$BENCHMARK_ID \
    dataset.download_if_missing=false \
    dataset.go_obo_path=$GO_OBO \
    dataset.aspect=$ASPECT \
    dataset.batch_size=20 \
    dataset.num_workers=2 \
    +dataset.featurize_in_dataloader=true \
    +dataset.offset_sampler_index_path=$RES_STORE/embeddings_index.json \
    +dataset.offset_sampler_seed=$SEED \
    optimizer.optimizer._target_=torch.optim.Adam \
    optimizer.optimizer.lr=2e-4 \
    optimizer.optimizer.weight_decay=1e-5 \
    '+optimizer.optimizer.betas=[0.9,0.99]' \
    trainer.max_epochs=30 \
    callbacks.early_stopping.patience=4 \
    seed=$SEED \
    exp_name=$RUN \
    test=false
done
```

Checkpoints are written to
`models/$BENCHMARK_ID/$ASPECT/$RUN/checkpoints/best_model.ckpt`.

## Predict

```bash
for SEED in 1 2 3 4 5; do
  RUN=sprof_go_esm1b_${ASPECT,,}_seed${SEED}
  CUDA_VISIBLE_DEVICES=0 python -m profuse.inference \
    inference.model_source=local \
    inference.model_dir=$ROOT/models/$BENCHMARK_ID/$ASPECT/$RUN/checkpoints \
    inference.model_filename=best_model.ckpt \
    inference.source=dataset \
    inference.split=test \
    inference.batch_size=64 \
    inference.output_csv=$PRED_ROOT/$RUN/test/predictions_${ASPECT}_${RUN}.csv
done
```

The predictions are already hierarchy-consistent, because the model applies
the max in eval mode.

With `featurize_in_dataloader=true`, training moves the featuriser into the
DataLoader and now also saves its config as `dataset.input_featuriser` in
`config.yaml`, which inference uses to rebuild the loader. Runs trained before
this change lack that entry and fail at inference with
`PrecomputedProteinEncoder expected features['esm1b'], but got keys=None`. For
those runs, copy the model config's `featuriser` block into `dataset.input_featuriser`
in the checkpoint's `config.yaml`.

## Average the seeds

SPROF-GO averages the five models' scores before diffusion. Inference writes
every score (threshold 0), so a plain mean over the CSVs matches.

```bash
export MEAN_RUN=sprof_go_esm1b_${ASPECT,,}_mean5
export MEAN_CSV=$PRED_ROOT/$MEAN_RUN/test/predictions_${ASPECT}_${MEAN_RUN}.csv

python - <<'EOF'
import os, shutil
import pandas as pd

aspect, root, out = os.environ["ASPECT"], os.environ["PRED_ROOT"], os.environ["MEAN_CSV"]
runs = [f"sprof_go_esm1b_{aspect.lower()}_seed{s}" for s in range(1, 6)]
paths = [f"{root}/{run}/test/predictions_{aspect}_{run}.csv" for run in runs]
scores = pd.concat(pd.read_csv(p) for p in paths)
mean = scores.groupby(["protein_id", "go_term_id"], as_index=False)["score"].sum()
mean["score"] /= len(paths)  # a (protein, term) missing from a run counts as 0
os.makedirs(os.path.dirname(out), exist_ok=True)
mean.to_csv(out, index=False)
# label map sidecar, used by label diffusion
shutil.copy(paths[0].replace(".csv", ".go_terms_to_ids.json"), out.replace(".csv", ".go_terms_to_ids.json"))
EOF
```

## Label diffusion

Diffuse the averaged scores over the DIAMOND homology graph of test queries and
their train + val hits. Defaults follow SPROF-GO: `--very-sensitive`, 25
targets, e-value 1e-3, identity cutoff 0.1, λ = 1.

```bash
export DIFF_RUN=sprof_go_esm1b_${ASPECT,,}_diffusion

python -m profuse.baseline \
  mode=train_eval \
  baseline=label_diffusion \
  baseline.prior_predictions=$MEAN_CSV \
  dataset=profuse-cafa5 \
  dataset.source=$BENCHMARK_DIR \
  dataset.format=null \
  dataset.dataset_name=$BENCHMARK_ID \
  dataset.download_if_missing=false \
  dataset.go_obo_path=$GO_OBO \
  dataset.aspect=$ASPECT \
  exp_name=$DIFF_RUN \
  output_dir=$PRED_ROOT/$DIFF_RUN/test
```

This writes `$PRED_ROOT/$DIFF_RUN/test/predictions_${ASPECT}_label_diffusion.csv`.
The DIAMOND database is built in `models/$BENCHMARK_ID/$ASPECT/$DIFF_RUN/`.

Leave out `baseline.prior_predictions` to get a homology-only baseline: seed
labels diffused over the same graph.

## Evaluate

```bash
evaluate() {  # $1 = run name, $2 = predictions CSV
  profuse benchmark run $BENCHMARK_DIR "$2" \
    --split test \
    --go-obo $GO_OBO \
    --ia-file $IA_FILE \
    --n-cpu 8 \
    --save-dir $RESULTS_ROOT/$1/$ASPECT
}

for SEED in 1 2 3 4 5; do
  RUN=sprof_go_esm1b_${ASPECT,,}_seed${SEED}
  evaluate $RUN $PRED_ROOT/$RUN/test/predictions_${ASPECT}_${RUN}.csv
done
evaluate $MEAN_RUN $MEAN_CSV
evaluate $DIFF_RUN $PRED_ROOT/$DIFF_RUN/test/predictions_${ASPECT}_label_diffusion.csv
```

Report the single seeds, the 5-seed mean and the mean after diffusion, so the
gain from each step is visible.

## Comparison with the paper's baseline table (Table S13)

Table S13 reports IA-weighted F<sub>max,w</sub>, S<sub>min,w</sub> and
AUPR<sub>w</sub> against the unrestricted test annotations, for "All" and
"Low-hom." (< 30% identity to train + val). Two details matter:

- The CAFA5 rows as printed were scored on the `data/benchmarks/profuse-cafa5`
  directory, which has 446 / 474 / 461 test proteins: loading the directory
  drops 15 val/test-shared proteins. The source is
  `outputs/baselines_lowhom/per_cell.csv`. Scoring the full test file instead
  (460 / 489 / 475, as in
  [deepgoplus_family.md](deepgoplus_family.md)) moves "All" by up to
  0.005 F<sub>max,w</sub>; Low-hom. is identical.
- Predict on the full test set, so the same predictions work with either
  protocol. `outputs/cafa3_cafa5_drift/infer_dataset/profuse-cafa5-test` holds
  the full test set with the `X_1` IDs restored (see
  [cafa3_cafa5_drift.md](cafa3_cafa5_drift.md)).

Predict each seed on the full test set (replaces the Predict step above):

```bash
export INFER_DS=$ROOT/outputs/cafa3_cafa5_drift/infer_dataset/profuse-cafa5-test

for SEED in 1 2 3 4 5; do
  RUN=sprof_go_esm1b_${ASPECT,,}_seed${SEED}
  CUDA_VISIBLE_DEVICES=0 python -m profuse.inference \
    inference.model_source=local \
    inference.model_dir=$ROOT/models/$BENCHMARK_ID/$ASPECT/$RUN/checkpoints \
    inference.model_filename=best_model.ckpt \
    inference.source=dataset \
    inference.split=test \
    inference.batch_size=64 \
    inference.enforce_label_space_match=false \
    inference.output_csv=$PRED_ROOT/$RUN/test/predictions_${ASPECT}_${RUN}.csv \
    +inference.dataset.source=$INFER_DS \
    +inference.dataset.format=null \
    +inference.dataset.dataset_name=null \
    +inference.dataset.download_if_missing=false \
    +inference.dataset.go_obo_path=$GO_OBO \
    +inference.dataset.aspect=$ASPECT \
    +inference.dataset.transform_labels=true \
    +inference.dataset.dataset_type=sequence
done
```

The checkpoint keeps its own label map: inference reads
`models/.../$RUN/go_terms_to_ids.json`. Inference also keeps its hierarchy and
loader-side featuriser. The "label-space mismatch" warning about the small
inference dataset is expected.

Average the seeds as above. For diffusion, use the 460 / 489 / 475 proteins
the model predicted on as queries. Build the train + val reference once with
`mode=train_eval`, then diffuse with `mode=inference`:

```bash
export WORK=$ROOT/outputs/sprof_go_esm1b/diffusion/$ASPECT
mkdir -p $WORK
python - <<'EOF'
import os
import pandas as pd

keep = set(pd.read_csv(os.environ["MEAN_CSV"]).protein_id.astype(str))
write = False
with open(f"{os.environ['WORK']}/queries.fasta", "w") as out:
    for line in open(f"{os.environ['INFER_DS']}/test_sequences.fasta"):
        if line.startswith(">"):
            write = line[1:].split()[0] in keep
        if write:
            out.write(line)
EOF

python -m profuse.baseline mode=train_eval baseline=label_diffusion \
  baseline.prior_predictions=$MEAN_CSV baseline.work_dir=$WORK \
  dataset=profuse-cafa5 dataset.source=$BENCHMARK_DIR dataset.format=null \
  dataset.dataset_name=$BENCHMARK_ID dataset.download_if_missing=false \
  dataset.go_obo_path=$GO_OBO dataset.aspect=$ASPECT \
  exp_name=$DIFF_RUN output_dir=$WORK/train_eval_pred

python -m profuse.baseline mode=inference baseline=label_diffusion \
  baseline.prior_predictions=$MEAN_CSV baseline.work_dir=$WORK \
  dataset.fasta_path=$WORK/queries.fasta dataset.dataset_name=$BENCHMARK_ID \
  dataset.aspect=$ASPECT exp_name=$DIFF_RUN output_dir=$PRED_ROOT/$DIFF_RUN/test
```

Score with the protocol S13 was printed with:

```bash
profuse benchmark run $ROOT/data/benchmarks/profuse-cafa5 $PRED_CSV \
  --split test --go-obo $GO_OBO --ia-file $IA_FILE \
  --test-subset-manifest $ROOT/data/benchmarks/profuse-cafa5/test_trainvalref.csv \
  --test-subset seq_30 --th-step 0.001 --n-cpu 4 \
  --save-dir $RESULTS_ROOT/s13/$RUN/$ASPECT
```

Read F<sub>max,w</sub> from row `f_w`, column `f_w` of `metrics_best.csv`,
S<sub>min,w</sub> from row `s_w`, column `s_w`, and AUPR<sub>w</sub> from row
`aupr_w`, column `aupr_w`. "All" is the `All/` directory and "Low-hom." is
`subset_seq_30/`.

## Cost

- **Paper (ProtT5, RTX 3090):** about 40 min per model for MF and CC, and
  about 2 h for BP.
- **Here:** data loading dominates, not the model. On random inputs at batch
  20, the model's forward + backward pass takes about 0.2 / 0.3 / 1.0 min per
  epoch for MF / CC / BP on the H200, measured with SPROF-GO's dense
  hierarchy matrix. The sparse version used here is cheaper.
- **Smoke run** (A6000, MFO, batch 20, cold page cache): 2.4 it/s, which
  would be about 27 min for a full 3,907-step epoch. Earlier residue-MLP runs
  on the same memmap went from 25 min (epoch 1) to about 2.6 min per epoch
  once the page cache was warm (H200, batch 64). Expect slow first epochs.
- **Label diffusion:** seconds per aspect once the dataset is loaded. MFO
  test: 446 queries, 4,686 seeds; the whole baseline run took 46 s.
- **Cold reads are I/O-bound:** while the ZFS cache is cold, data loader
  workers sit at about 10% CPU and the GPUs are mostly idle. Run all seeds
  concurrently so they share one cold pass. A sequential read of the store
  (`dd if=$RES_STORE/embeddings.npy of=/dev/null bs=16M`, about 334 MB/s
  alone) warms the cache faster than random reads during training.
- **ESM-1b on the fly is not faster:** computing ESM-1b inside the training
  loop runs at 136 proteins/s on the H200 and 40 proteins/s on an A6000 (bf16,
  length-sorted batches). That is several times slower than a warm memmap, and
  it would repeat the frozen forward pass every epoch for every model.

## Results

`profuse-cafa5-l-min10`, MFO test (446 proteins), evaluated with
`profuse benchmark run` as above.

| Run | Fmax | wFmax | Smin | AUPR | Coverage |
|---|---|---|---|---|---|
| DIAMOND baseline (`bitscore_identity`, train + val reference, very-sensitive, k = 25) | 0.627 | 0.598 | 3.92 | 0.391 | 0.90 |
| Label diffusion, homology only (no prior) | 0.621 | 0.594 | 3.98 | 0.593 | 0.85 |
| SPROF-GO-ESM1b, 5-seed mean | not run | | | | |
| SPROF-GO-ESM1b, 5-seed mean + diffusion | not run | | | | |

Both alignment rows use the same reference set and DIAMOND settings.
Diffusion without a prior gives similar Fmax to DIAMOND scoring and much
higher AUPR.

Checks so far:

- The new code has unit tests. `tests/models/test_hierarchy.py` and
  `tests/models/test_label_diffusion.py` compare against SPROF-GO's formulas.
  The DIAMOND end-to-end tests are marked `alignment`.
- Smoke training run: 100 steps at batch 20 on MFO, then 20 validation
  batches; `val_fmax` 0.378. The checkpoint reloads with its hierarchy (2,482
  labels, 13,489 pairs) without the OBO file.
- This guide's train → predict → diffuse (with prior) → evaluate commands ran
  end to end on MFO, with training cut to 60 steps.

## Open items

- Train 5 seeds for MFO, BPO and CCO; then average, diffuse and evaluate.
- Decide whether to match SPROF-GO's output MLP (LeakyReLU + LayerNorm, Xavier
  init). This needs two small options on `MLPArchitecture`.
- Run the same pipeline on `profuse-cafa5-l-min50`, the closer match to
  SPROF-GO's ≥ 50-sample label set.
