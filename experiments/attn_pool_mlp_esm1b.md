# AttnPoolMLP (SPROF-GO) with ESM-1b Residue Embeddings

SPROF-GO (Yuan et al., *Briefings in Bioinformatics* 2023,
[biomed-AI/SPROF-GO](https://github.com/biomed-AI/SPROF-GO)) predicts GO terms
from per-residue language-model embeddings in three steps:

1. a residue MLP and 8-head attention pooling, followed by an output MLP;
2. training under a GO-hierarchy max constraint (C-HMCNN MCM + MCLoss);
3. homology label diffusion of the predictions over a DIAMOND graph (S2F).

SPROF-GO uses ProtT5-XL (1024-d) embeddings. AttnPoolMLP is SPROF-GO's model
implemented in profuse; the paper reports it under this name. This guide
trains it on ESM-1b residue embeddings (1280-d).

Status (2026-10-19): 5 seeds × 3 aspects trained on `profuse-cafa5-l-min10`
and `profuse-cafa5-l-min50` and compared with Table S13; SPROF-GO's own code
reproduces the results (see [Results](#results)).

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
[configs/model/attn_pool_mlp_esm1b.yaml](configs/model/attn_pool_mlp_esm1b.yaml).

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
  needs them. `model=attn_pool_mlp_esm1b` + `objective=mcloss` reproduces C-HMCNN.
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
- **Training budget:** batch 16 and at most 20 epochs instead of the paper's
  batch 20 and 30 epochs (patience 4 and lr 2e-4 as in the paper).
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
export PRED_ROOT=$ROOT/predictions/attn_pool_mlp_esm1b
export RESULTS_ROOT=$ROOT/results/attn_pool_mlp_esm1b
```

Inputs:

- ESM-1b residue embeddings: the shard manifest in
  `data/embeddings/profuse-cafa5-esm1b-residue-all` and the trimmed memmap in
  `$RES_STORE` (`embeddings.npy` + `embeddings_index.json`). See
  [deepgoplus_family.md](deepgoplus_family.md) for building residue
  embeddings.
- DIAMOND ≥ 2.1 on `PATH` (the `profuse` conda env has 2.1.11).

## Train

Settings used for the reported runs: Adam (lr 2e-4, betas (0.9, 0.99),
weight decay 1e-5), batch size 16, at most 20 epochs, early-stopping patience
4, five seeds, fully random batch order. The paper uses batch 20 and up to 30
epochs. Batch 16 matches ProteinCNN; no run reached the 20-epoch cap.

- **Batch order:** use plain shuffling, not the offset sampler. Batches of
  file-adjacent proteins are correlated (they share 1.6× (MFO) to 2.8× (BPO)
  more GO terms than random pairs). An MFO sweep (seed 1, 3 epochs) gave the
  lowest validation loss with random order. With the NVMe store and the
  `pread` reader, random order costs no speed.
- **Learning rate:** in the same sweep, lr 5e-4 and 1e-3 were worse than 2e-4.
- **Storage:** read the residue store from local NVMe (`RES_STORE` copied to
  `/tmp`, passed as `model.featuriser.cfg.precomputed_cfg.cache_dir`). On the
  HDD-backed `/cta` pool, 15 concurrent runs were I/O-bound at 0.1–2.5 it/s
  each; from NVMe they run at 5–9 it/s.

```bash
for SEED in 1 2 3 4 5; do
  RUN=attn_pool_mlp_esm1b_${ASPECT,,}_seed${SEED}
  CUDA_VISIBLE_DEVICES=0 python -m profuse.train \
    model=attn_pool_mlp_esm1b \
    objective=mcloss \
    dataset=profuse-cafa5 \
    dataset.source=$BENCHMARK_DIR \
    dataset.format=null \
    dataset.dataset_name=$BENCHMARK_ID \
    dataset.download_if_missing=false \
    dataset.go_obo_path=$GO_OBO \
    dataset.aspect=$ASPECT \
    dataset.batch_size=16 \
    dataset.num_workers=4 \
    +dataset.featurize_in_dataloader=true \
    model.featuriser.cfg.precomputed_cfg.cache_dir=$RES_STORE \
    optimizer.optimizer._target_=torch.optim.Adam \
    optimizer.optimizer.lr=2e-4 \
    optimizer.optimizer.weight_decay=1e-5 \
    '+optimizer.optimizer.betas=[0.9,0.99]' \
    trainer.max_epochs=20 \
    callbacks.early_stopping.patience=4 \
    seed=$SEED \
    exp_name=$RUN \
    test=false
done
```

The reported runs predate the rename to AttnPoolMLP. They were trained with
`model=sprof_go_esm1b`, the same config under its old name, and are named
`sprof_go_esm1b_rand_<aspect>_seed<N>`; their outputs, cited under
[Results](#results), keep that name. The rename changes no class or `_target_`, so their checkpoints load as
before. Their drivers (all 15 runs concurrently on three GPUs, then
prediction, averaging, diffusion and scoring) are in
`outputs/sprof_go_esm1b/v2_random/` (gitignored).

Checkpoints are written to
`models/$BENCHMARK_ID/$ASPECT/$RUN/checkpoints/best_model.ckpt`.

## Predict

```bash
for SEED in 1 2 3 4 5; do
  RUN=attn_pool_mlp_esm1b_${ASPECT,,}_seed${SEED}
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
export MEAN_RUN=attn_pool_mlp_esm1b_${ASPECT,,}_mean5
export MEAN_CSV=$PRED_ROOT/$MEAN_RUN/test/predictions_${ASPECT}_${MEAN_RUN}.csv

python - <<'EOF'
import os, shutil
import pandas as pd

aspect, root, out = os.environ["ASPECT"], os.environ["PRED_ROOT"], os.environ["MEAN_CSV"]
runs = [f"attn_pool_mlp_esm1b_{aspect.lower()}_seed{s}" for s in range(1, 6)]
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
export DIFF_RUN=attn_pool_mlp_esm1b_${ASPECT,,}_diffusion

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
  RUN=attn_pool_mlp_esm1b_${ASPECT,,}_seed${SEED}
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
  RUN=attn_pool_mlp_esm1b_${ASPECT,,}_seed${SEED}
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
export WORK=$ROOT/outputs/attn_pool_mlp_esm1b/diffusion/$ASPECT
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

### Table S13 comparison

`profuse-cafa5-min10`, IA-weighted, scored with the protocol S13 was printed
with (see above): "All" is the full test set, "Low-hom." the proteins with
< 30% identity to train + val. Baseline rows are S13's
(`outputs/baselines_lowhom/per_cell.csv`). Bold marks the best value in a
column.

| Method | BPO All F / S / AUPR | BPO Low-hom. | CCO All | CCO Low-hom. | MFO All | MFO Low-hom. |
|---|---|---|---|---|---|---|
| BLASTp | .377 / 28.792 / .222 | .203 / 25.006 / .036 | .557 / 8.087 / .443 | .264 / 11.136 / .050 | .604 / 8.023 / .414 | .318 / 8.665 / .035 |
| DIAMOND | .375 / 28.873 / .205 | .180 / 24.037 / .015 | .553 / 8.000 / .403 | .221 / 11.188 / .026 | .589 / 8.021 / .372 | .280 / 8.833 / .019 |
| MMseqs2 | .371 / 28.981 / .208 | .172 / 24.204 / .015 | .558 / 8.008 / .416 | .232 / 11.202 / .025 | .595 / 7.956 / .396 | .263 / 8.542 / .020 |
| ProteinCNN (One-Hot) | .259 / 31.035 / .172 | .212 / 24.590 / .112 | .492 / 8.826 / .470 | .372 / 10.386 / .301 | .472 / 9.832 / .384 | .441 / 8.871 / .317 |
| ProteinCNN (ESM) | .363 / 28.478 / .289 | **.373** / **22.030** / **.271** | .586 / 7.982 / .598 | **.508** / 9.415 / **.469** | .607 / 7.896 / .569 | .596 / 7.511 / .469 |
| AttnPoolMLP (ESM), 5-seed mean | .330 / 29.029 / .251 | .305 / 22.284 / .219 | .592 / 7.348 / .595 | .503 / **8.994** / .448 | .592 / 8.197 / .529 | .624 / 7.289 / .478 |
| AttnPoolMLP (ESM), 5-seed mean + diffusion | **.394** / **27.320** / **.318** | .328 / 22.114 / .238 | **.606** / **7.186** / **.620** | .506 / 9.057 / .457 | **.636** / **7.531** / **.595** | **.633** / **6.996** / **.500** |

F = F<sub>max,w</sub> (higher is better), S = S<sub>min,w</sub> (lower is
better), AUPR = AUPR<sub>w</sub>.

- With label diffusion, AttnPoolMLP (ESM) is best on all three metrics for "All"
  in every aspect, and on MFO Low-hom.
- On BPO Low-hom. it is behind ProteinCNN (ESM) on all three metrics; on CCO
  Low-hom. it ties on F<sub>max,w</sub> (.506 vs .508), is better on
  S<sub>min,w</sub> and slightly behind on AUPR<sub>w</sub>.
- Diffusion adds .064 / .014 / .044 F<sub>max,w</sub> on "All" (BPO / CCO /
  MFO) and less on Low-hom. (.023 / .003 / .009), where few homologs exist.
- The diffusion reference is train + val, as in SPROF-GO; the S13 alignment
  baselines search train only. The 15 val/test-shared proteins are not in the
  S13 test set.
- An earlier run that used the offset sampler (correlated batches, and a
  `seed + epoch` RNG collision now fixed) was worse without diffusion, e.g.
  .311 / .579 / .587 F<sub>max,w</sub> on "All" and .292 / .468 / .590 on
  Low-hom. Its rows are in `outputs/sprof_go_esm1b/v2_random/table_s13_cafa5_min10.md`.

### Table S13 comparison, min50

5 seeds × 3 aspects on `profuse-cafa5-l-min50` (BPO 4,863, MFO 853, CCO 697
terms; the paper used 4,766 / 790 / 667), same recipe and scoring as the
min10 block (`outputs/sprof_go_esm1b/min50/`). The train/val data come from
the min50 release (the local min50 test FASTA has the 15 `X_1` IDs) and are
byte-identical to S13's min50 training data. Baseline rows are S13's
profuse-cafa5-min50 block. ProteinCNN (ESM) min50 predicts 46 / 13 / 8 more
terms (BPO / MFO / CCO) than this label space.

| Method | BPO All F / S / AUPR | BPO Low-hom. | CCO All | CCO Low-hom. | MFO All | MFO Low-hom. |
|---|---|---|---|---|---|---|
| BLASTp | .375 / 28.799 / .217 | .204 / 24.992 / .036 | .555 / 8.058 / .440 | .270 / 11.007 / .052 | .588 / 8.227 / .387 | .322 / 8.488 / .035 |
| DIAMOND | .373 / 28.770 / .199 | .179 / 24.035 / .015 | .550 / 7.989 / .399 | .222 / 11.045 / .026 | .573 / 8.210 / .346 | .287 / 8.641 / .020 |
| MMseqs2 | .370 / 28.946 / .203 | .171 / 24.172 / .016 | .556 / 7.974 / .412 | .234 / 11.062 / .025 | .578 / 8.191 / .369 | .266 / 8.410 / .021 |
| ProteinCNN (One-Hot) | .265 / 30.463 / .179 | .190 / 24.443 / .099 | .496 / 8.720 / .470 | .364 / 10.337 / .262 | .478 / 9.859 / .380 | .488 / 8.789 / .373 |
| ProteinCNN (ESM) | .372 / 28.081 / .297 | .324 / 23.096 / .240 | .570 / 7.804 / .581 | .472 / 9.117 / .429 | .613 / 8.052 / .555 | .590 / 7.532 / .465 |
| AttnPoolMLP (ESM), 5-seed mean | .351 / 28.792 / .274 | .346 / 22.143 / .255 | .599 / 7.258 / .608 | **.515** / **8.699** / .462 | .606 / 7.916 / .544 | .621 / 7.055 / .519 |
| AttnPoolMLP (ESM), 5-seed mean + diffusion | **.402** / **27.246** / **.324** | **.361** / **21.937** / **.268** | **.612** / **7.043** / **.621** | .507 / 8.867 / **.468** | **.636** / **7.404** / **.578** | **.626** / **6.816** / **.533** |

- On min50, AttnPoolMLP (ESM) has the best value in every column, with
  diffusion except for CCO Low-hom. F<sub>max,w</sub> and S<sub>min,w</sub>,
  where the model alone is best.
- Without diffusion it already beats ProteinCNN (ESM) on all three Low-hom.
  cells and CCO "All", roughly ties on MFO "All" (−.007 F<sub>max,w</sub>,
  better S<sub>min,w</sub>), and trails only on BPO "All" (−.021). On min10
  it trailed on BPO "All" and Low-hom. by .03–.07.
- The comparison is still a 5-model average against a single ProteinCNN
  model. The one scored single seed on min50 (BPO seed 1) gives .343 / .320
  F<sub>max,w</sub> on BPO "All" / Low-hom., vs ProteinCNN (ESM)'s .372 / .324.

Best epoch / epochs trained (seeds 1–5): BPO 9, 7, 10, 6, 7 / 13, 11, 14, 10,
11; CCO 11, 10, 9, 15, 10 / 15, 14, 13, 19, 14; MFO 6, 7, 7, 8, 5 / 10, 11, 11,
12, 9. All stopped early.

### Comparison with CrossAttnFusion (PFresGO)

CrossAttnFusion, PFresGO's GO decoder, on the same ESM-1b residue store
([cross_attn_fusion_esm1b.md](cross_attn_fusion_esm1b.md); 5 seeds, min10
only, no label diffusion),
scored with the same protocol. F<sub>max,w</sub> / S<sub>min,w</sub> /
AUPR<sub>w</sub>, 5-seed means:

| profuse-cafa5-min10 | BPO All | BPO Low-hom. | CCO All | CCO Low-hom. | MFO All | MFO Low-hom. |
|---|---|---|---|---|---|---|
| ProteinCNN (ESM) | .363 / 28.478 / .289 | .373 / 22.030 / .271 | .586 / 7.982 / .598 | .508 / 9.415 / .469 | .607 / 7.896 / .569 | .596 / 7.511 / .469 |
| AttnPoolMLP (ESM) | .330 / 29.029 / .251 | .305 / 22.284 / .219 | .592 / 7.348 / .595 | .503 / 8.994 / .448 | .592 / 8.197 / .529 | .624 / 7.289 / .478 |
| AttnPoolMLP (ESM) + diffusion | .394 / 27.320 / .318 | .328 / 22.114 / .238 | .606 / 7.186 / .620 | .506 / 9.057 / .457 | .636 / 7.531 / .595 | .633 / 6.996 / .500 |
| CrossAttnFusion (ESM) | .376 / 28.074 / .303 | .378 / 21.606 / .292 | .599 / 7.206 / .608 | .514 / 9.135 / .465 | .617 / 7.653 / .567 | .624 / 7.113 / .519 |

- Without diffusion, CrossAttnFusion beats AttnPoolMLP in 16 of 18 columns;
  AttnPoolMLP is better on CCO Low-hom. S<sub>min,w</sub> (8.994 vs 9.135),
  and MFO Low-hom. F<sub>max,w</sub> is a tie (.624). CrossAttnFusion is best
  of all methods on all three BPO Low-hom. columns.
- With diffusion, AttnPoolMLP is best on every "All" column and on MFO Low-hom.
  F<sub>max,w</sub> / S<sub>min,w</sub>.
- Both blocks, with all S13 baselines and the best value per column in bold,
  are in `outputs/s13_new_methods/table_s13_cafa5_new_methods.{md,tex}`
  (built by `make_table.py` there; the `.tex` follows Table S13's layout).

### Training

All 15 runs stopped early; none reached the 20-epoch cap. Best epoch (counted
from 1) for seeds 1–5:

| Aspect | Best epoch | Epochs trained | Best val_loss |
|---|---|---|---|
| BPO | 11, 12, 13, 14, 9 | 15, 16, 17, 18, 13 | 0.0105–0.0107 |
| CCO | 7, 9, 7, 9, 11 | 11, 13, 11, 13, 15 | 0.0147–0.0148 |
| MFO | 9, 9, 12, 8, 14 | 13, 13, 16, 12, 18 | 0.0072–0.0074 |

### Replication check: SPROF-GO's own code on the same data

SPROF-GO's repository has no training script. `outputs/sprof_go_esm1b/their_code/`
runs their `model.py` (including their dense max-constraint, Xavier init and
LeakyReLU + LayerNorm output head) and their `label_diffusion.py`, with only
the label counts patched. It uses our child matrix and diffusion reference in
their formats, a training loop following the paper with this run's settings
(batch 16, ≤ 20 epochs, patience 4, lr 2e-4), and the same data. Every change
is listed in `their_code/PATCHES.md`. Seed 1 of each:

| Seed 1 | BPO All F / S / AUPR | BPO Low-hom. | CCO All | CCO Low-hom. | MFO All | MFO Low-hom. |
|---|---|---|---|---|---|---|
| profuse | .312 / 29.558 / .239 | .283 / 22.710 / .205 | .567 / 7.620 / .583 | .466 / 9.233 / .441 | .566 / 8.532 / .505 | .542 / 7.978 / .414 |
| SPROF-GO code | .320 / 29.543 / .241 | .289 / 22.542 / .201 | .588 / 7.483 / .594 | .485 / 9.579 / .442 | .560 / 8.565 / .495 | .579 / 7.289 / .459 |
| profuse + diffusion | .387 / 27.629 / .310 | .301 / 22.417 / .227 | .597 / 7.258 / .612 | .473 / 9.113 / .451 | .609 / 7.846 / .583 | .552 / 7.730 / .449 |
| SPROF-GO code + diffusion | .386 / 27.596 / .312 | .311 / 22.175 / .219 | .603 / 7.238 / .618 | .487 / 9.652 / .449 | .611 / 7.711 / .578 | .579 / 7.186 / .481 |

| Best val_loss (best epoch) | BPO | CCO | MFO |
|---|---|---|---|
| profuse, seed 1 | 0.0105 (11) | 0.0148 (7) | 0.00735 (9) |
| profuse, seeds 1–5 range | 0.0105–0.0107 | 0.0147–0.0148 | 0.00718–0.00735 |
| SPROF-GO code, seed 1 | 0.01052 (13) | 0.01473 (10) | 0.00717 (6) |

- With diffusion, the two implementations agree within .006 F<sub>max,w</sub>
  on "All" in every aspect. Their validation loss falls inside our five-seed
  range for BPO and CCO, and at its low edge for MFO.
- Without diffusion, their code is ahead by up to .021 F<sub>max,w</sub> on
  "All" (CCO) and .037 on MFO Low-hom. (39 proteins). The remaining
  differences are their output head (LeakyReLU + LayerNorm) and Xavier init.
  This is one seed each, so the gap is not separated from seed variance.
- Their loader cannot take proteins without residue embeddings, so their
  model trained without the 10 / 7 / 61 (MFO / BPO / CCO) train proteins
  missing from the store (X5*/X6* accessions). profuse feeds those as empty
  inputs.

### Single models vs ProteinCNN (ESM)

S13's ProteinCNN (ESM) row is a single model; the AttnPoolMLP rows above
average 5 seeds, as SPROF-GO does. Scores of the single AttnPoolMLP models (no
diffusion,
`outputs/sprof_go_esm1b/v2_random/eval/s13/seed*`), F<sub>max,w</sub> range
over seeds 1–5:

| Cell (proteins) | Single seeds F<sub>max,w</sub> | 5-seed mean F / S / AUPR | ProteinCNN (ESM) F / S / AUPR |
|---|---|---|---|
| BPO All | .312–.322 | .330 / 29.03 / .251 | .363 / 28.48 / .289 |
| BPO Low-hom. (52) | .283–.303 | .305 / 22.28 / .219 | .373 / 22.03 / .271 |
| CCO All | .567–.582 | .592 / 7.35 / .595 | .586 / 7.98 / .598 |
| CCO Low-hom. (51) | .450–.517 | .503 / 8.99 / .448 | .508 / 9.42 / .469 |
| MFO All | .566–.586 | .592 / 8.20 / .529 | .607 / 7.90 / .569 |
| MFO Low-hom. (39) | .542–.628 | .624 / 7.29 / .478 | .596 / 7.51 / .469 |

- **MFO Low-hom.:** the 5-seed mean beats ProteinCNN (ESM) because of
  averaging on a 39-protein subset: single seeds span .086 and ProteinCNN's
  .596 lies inside that range. On MFO "All" every single seed is below.
- **CCO:** roughly a tie. Single seeds are just below on "All", their
  Low-hom. range straddles ProteinCNN, and S<sub>min,w</sub> is better even
  for single models (7.56–7.76 vs 7.98 on "All").
- **BPO:** a real gap. Every single seed trails by .04–.05 on "All" and
  .07–.09 on Low-hom.; averaging does not close it. SPROF-GO's own code shows
  the same gap (seed 1: .320 / .289), so it is the architecture, not the port.
- **Model size:** ProteinCNN (ESM) has 723–793M parameters, 703M of them in
  convolution filters (16 kernel widths × 512 filters over all 1,280 ESM
  channels, max-pooled to 8,192-d). AttnPoolMLP has 9.7M (MFO) to 27.3M (BPO),
  with each residue projected to 256 dimensions and a 2,048-d protein vector.
  The single-seed gap on "All" grows with label count (CCO 1,482 terms ≈ −.01,
  MFO 2,482 ≈ −.03, BPO 11,070 ≈ −.05). Widening AttnPoolMLP did not close it,
  but a smaller BP label space largely did (next sections).
- **Training recipes differ:** ProteinCNN (ESM) used AdamW lr 1e-3, batch 16,
  10 epochs (best epoch 3 in all aspects). lr 1e-3 was the worst setting for
  AttnPoolMLP in the sweep.

### Wider AttnPoolMLP on BPO

To test the capacity explanation, BPO was retrained (seed 1, same recipe) with
a wider residue projection or more attention heads; the output MLP widens with
the pooled vector. Model only, no diffusion
(`outputs/sprof_go_esm1b/wide_bpo/`):

| Residue width × heads | Parameters | Best epoch / trained | Best val_loss | BPO All F / S / AUPR | BPO Low-hom. F / S / AUPR |
|---|---|---|---|---|---|
| 256 × 8 (v2, seeds 1–5) | 27.3M | 9–14 / 13–18 | .0105–.0107 | .312–.322 / 29.36–29.61 / .233–.241 | .283–.303 / 22.42–23.04 / .203–.207 |
| 256 × 16 | 62.6M | 10 / 14 | .0105 | .321 / 29.762 / .238 | .312 / 22.594 / .210 |
| 512 × 8 | 63.1M | 5 / 9 | .0105 | .308 / 29.620 / .231 | .300 / 22.806 / .203 |
| 1,024 × 8 | 160.2M | 13 / 17 | .0104 | **.330 / 29.283 / .248** | **.318 / 22.219 / .225** |
| ProteinCNN (ESM) | 793M | 3 / 10 | – | .363 / 28.478 / .289 | .373 / 22.030 / .271 |

- Six times the parameters (1,024 × 8) gains at most +.008 F<sub>max,w</sub>
  on "All" and +.015 on Low-hom. over the best base seed; 512 × 8 gains
  nothing. ProteinCNN (ESM) stays .033 / .055 ahead.
- So the 2,048-d pooled vector is not the main cause of the BPO gap. Remaining
  differences: ProteinCNN's multi-scale convolutions over raw ESM channels
  (local motifs up to 128 residues) vs AttnPoolMLP's per-residue MLP and
  attention pooling; its hierarchy loss (MCLoss) vs plain BCE; and the
  training recipe.
- One seed per variant; the base model's seed-to-seed range on BPO "All" is
  .010.

### BPO: hierarchy loss and label-space size

Two more single-seed BPO runs, same recipe, model only, no diffusion
(`outputs/sprof_go_esm1b/bpo_probes/`):

- **plain BCE:** min10, `objective=bce` instead of MCLoss; the max over
  descendants is still applied at prediction time.
- **min50:** `profuse-cafa5-l-min50`, 4,863 BP terms (the paper used 4,766),
  with MCLoss. Its train/val data are the min50 release's, byte-identical to
  S13's min50 training data.

| Run | Labels | Epochs trained | BPO All F / S / AUPR | BPO Low-hom. F / S / AUPR |
|---|---|---|---|---|
| min10, MCLoss (seeds 1–5) | 11,070 | 13–18 | .312–.322 / 29.36–29.61 / .233–.241 | .283–.303 / 22.42–23.04 / .203–.207 |
| min10, plain BCE | 11,070 | 12 | .314 / 29.735 / .236 | .294 / 23.204 / .196 |
| ProteinCNN (ESM), min10 | 11,070 | 10 | .363 / 28.478 / .289 | .373 / 22.030 / .271 |
| min50, MCLoss | 4,863 | 13 | .343 / 29.091 / .256 | .320 / 22.523 / .220 |
| ProteinCNN (ESM), min50 | 4,863 | – | .372 / 28.081 / .297 | .324 / 23.096 / .240 |

- **Hierarchy loss:** plain BCE lands inside the MCLoss seed range on "All"
  and slightly below it on Low-hom. MCLoss is not the cause of the gap.
- **Label space:** with 4,863 terms the gap to ProteinCNN (ESM) on the same
  label space shrinks from −.051 to −.029 F<sub>max,w</sub> on "All" (seed 1)
  and from about −.08 to −.004 on Low-hom., where S<sub>min,w</sub> is now
  better (22.52 vs 23.10). AttnPoolMLP also scores higher on min50 than on min10
  (.343 vs .312–.322 on "All") under the same unrestricted ground truth,
  while ProteinCNN (ESM) changes less (.363 → .372) and drops on Low-hom.
  (.373 → .324).
- Together with the width runs: AttnPoolMLP's BPO deficit is mostly about the
  11,070-term label space, many of them rare, not about the pooled vector's
  size or the hierarchy loss. At the paper's label-space size it is close to
  ProteinCNN (ESM).
- One seed per run; seed-to-seed spread on BPO is about .01 ("All") and .02
  (Low-hom.).

### Effect of the batch-order fix

The first full run (v1, `outputs/sprof_go_esm1b/`) used the offset sampler:
fixed batches of file-adjacent proteins each epoch, with the chunk order drawn
from `Random(seed + epoch)`, so all seeds saw the same sequence of epoch
orders shifted by one. It also used batch 20 and up to 30 epochs. The reported
run (v2) uses random order, batch 16 and up to 20 epochs. Change v1 → v2
(F<sub>max,w</sub> / S<sub>min,w</sub> / AUPR<sub>w</sub>; positive F and
AUPR, negative S favour v2):

| | BPO All | BPO Low-hom. | CCO All | CCO Low-hom. | MFO All | MFO Low-hom. |
|---|---|---|---|---|---|---|
| 5-seed mean | +.019 / −0.75 / +.018 | +.013 / −1.06 / +.031 | +.013 / −0.45 / +.017 | +.035 / −0.42 / +.025 | +.005 / −0.02 / +.022 | +.034 / −0.48 / +.012 |
| + diffusion | −.002 / −0.33 / +.003 | +.004 / −0.60 / +.026 | +.014 / −0.35 / +.006 | +.020 / −0.35 / +.021 | +.007 / +0.06 / +.009 | +.035 / −0.39 / +.022 |

- v2 is better in 34 of 36 cells; the exceptions are BPO "All"
  F<sub>max,w</sub> with diffusion (−.002) and MFO "All" S<sub>min,w</sub>
  with diffusion (+0.06).
- Best validation loss is lower in every aspect (BPO .0111–.0112 → .0105–.0107,
  CCO .0159–.0161 → .0147–.0148, MFO .0074–.0076 → .0072–.0074).
- v1's best epochs followed the shared order sequence (seed + best epoch = 13
  for every BPO and CCO seed); v2's do not.
- v2 changed batch order, batch size and epoch cap together. The MFO sweep (at
  batch 20) points to batch order as the main effect; no v2 run reached the
  epoch cap.

### Paper setup vs this run

| | SPROF-GO paper | This run |
|---|---|---|
| Embeddings | ProtT5-XL (1,024-d), training sequences ≤ 2,000 residues | ESM-1b (1,280-d), truncated at 1,022 residues |
| BP label space | 4,766 terms (≥ 50 samples) | 11,070 terms (≥ 10 training proteins) |
| Batch / max epochs | 20 / 30 | 16 / 20 |
| BP training time | ~2 h per model on an RTX 3090 | ~4.5 h per model, 15 runs sharing three GPUs |

The BP label space here is 2.3× larger behind the same 2,048-d bottleneck, so
a capacity limit would bite harder here than in the paper's setting
(`profuse-cafa5-l-min50` is the closer match to theirs).

### Earlier checks

- Batch order and learning rate sweep (MFO, seed 1, 3 epochs; validation
  loss at epochs 1 / 2 / 3):

  | Batch order, lr | val_loss |
  |---|---|
  | offset sampler, no within-chunk shuffle, 2e-4 | .0090 / .0079 / .0080 |
  | offset sampler, within-chunk shuffle, 2e-4 | .0083 / .0077 / .0079 |
  | random, 2e-4 | **.0080 / .0076 / .0075** |
  | random, 5e-4 | .0082 / .0078 / .0077 |
  | random, 1e-3 | .0085 / .0081 / .0080 |

- Homology-only label diffusion (no prior) vs DIAMOND, MFO test (446
  proteins, unweighted, `profuse benchmark run` on the l-min10 directory):
  F<sub>max</sub> .621 vs .627, AUPR .593 vs .391, with the same train + val
  reference and DIAMOND settings.
- Unit tests: `tests/models/test_hierarchy.py` and
  `tests/models/test_label_diffusion.py` compare against SPROF-GO's formulas;
  the DIAMOND end-to-end tests are marked `alignment`.

## Open items

- Score single AttnPoolMLP seeds on min50 (12 jobs) for a single-model
  comparison with ProteinCNN (ESM).
- The local `data/benchmarks/profuse-cafa5-l-min50` still has the 15 `X_1`
  test FASTA IDs, which the TSV/FASTA loader cannot read.

- The 10 / 7 / 61 train proteins missing from the ESM-1b residue store
  (X5*/X6* accessions) should be embedded and added.
- Match SPROF-GO's output MLP (LeakyReLU + LayerNorm, Xavier init) and rerun,
  to see whether it accounts for the remaining single-seed gap.
- Run the same pipeline on `profuse-cafa5-l-min50`, the closer match to
  SPROF-GO's ≥ 50-sample label set.
