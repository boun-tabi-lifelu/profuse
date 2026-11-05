# DeepGOPlus Family Experiments

> **Final test set (2026-11-05).** Results here use the earlier profuse-cafa5 val/test files. The final releases keep only each protein's target aspects under the CAFA 5 13-code evidence rule (test: 582 proteins, 10,916 annotations; training unchanged); see [profuse_cafa5_final.md](profuse_cafa5_final.md). The models and predictions behind the paper tables are collected in `outputs/paper_final/`.

This guide covers:

- `deepgoplus`
- `deepgoplus_w_esm1b`

It is the command reference for:

- sequence novelty experiments
- information-content slices
- ontology-depth slices
- term-frequency slices
- support-threshold dataset variants

Use the shared conventions in [experiments_overview.md](experiments_overview.md)
first.

## Shared setup

```bash
export ROOT=$PWD
export ASPECT=MFO
export THRESHOLDS=0.4,0.5,0.7,0.95

export HF_ORG=boun-tabi-lifelu
export HF_TOKEN=...

export IC_FILTERS='ic:0-5;ic:5-10;ic:10-max'
export DEPTH_FILTERS='depth:0-3;depth:4-7;depth:8-max'
export FREQ_FILTERS='frequency:0-10;frequency:10-100;frequency:100-max'
```

Choose one source dataset at a time.

CAFA3:

```bash
export DATASET_CFG=cafa3
export DATASET_ID=cafa3
export SOURCE_DATASET_DIR=$ROOT/data/benchmarks/$DATASET_ID
export GO_OBO=$SOURCE_DATASET_DIR/go.obo
```

ProFuSE-CAFA5:

```bash
export DATASET_CFG=profuse-cafa5
export DATASET_ID=profuse-cafa5
export SOURCE_DATASET_DIR=$ROOT/data/benchmarks/$DATASET_ID
export GO_OBO=$ROOT/data/benchmarks/cafa5/Train/go-basic.obo
```

BLAST-kNN:

```bash
export DATASET_CFG=blast_knn
export DATASET_ID=blast_knn
export SOURCE_DATASET_DIR=$ROOT/data/benchmarks/$DATASET_ID
export GO_OBO=$SOURCE_DATASET_DIR/go.obo
```

## Sequence-similarity split

```bash
export EXPERIMENT_DATASET_ID=${DATASET_ID}_seqsim_40_50_70_95
export EXPERIMENT_DATASET_DIR=$ROOT/data/benchmarks/$EXPERIMENT_DATASET_ID

profuse create-split sequence_similarity \
  --dataset $SOURCE_DATASET_DIR \
  --thresholds $THRESHOLDS \
  --seed 42 \
  --output $EXPERIMENT_DATASET_DIR
```

## Residue-level ESM1b embeddings for `deepgoplus_w_esm1b`

Create residue embeddings once per source dataset.

Keep the exported shards for storage/distribution and let training build a local
memmap cache in `$RES_EMBED_DIR/cache`.

For sequence datasets:

```bash
export RES_EMBED_DIR=$ROOT/data/embeddings/${DATASET_ID}-esm1b-residue-all

python -m profuse.embed_protein \
  dataset=$DATASET_CFG \
  encoder=esm1b \
  pooling=none \
  embedding.level=residue \
  embedding.output_dir=$RES_EMBED_DIR \
  embedding.model_name=ESM-1b \
  embedding.embedding_dim=1280 \
  embedding.write_shards=true \
  embedding.write_manifest=true \
  embedding.write_index=true \
  embedding.write_parquet=false
```

## Train `deepgoplus`

```bash
export RUN=deepgoplus_${EXPERIMENT_DATASET_ID}_${ASPECT,,}

CUDA_VISIBLE_DEVICES=0 python -m profuse.train \
  model=deepgoplus \
  dataset=$DATASET_CFG \
  dataset.source=$EXPERIMENT_DATASET_DIR \
  dataset.format=null \
  dataset.dataset_name=$EXPERIMENT_DATASET_ID \
  dataset.download_if_missing=false \
  dataset.go_obo_path=$GO_OBO \
  dataset.aspect=$ASPECT \
  dataset.num_classes=null \
  model.aspect=$ASPECT \
  trainer.max_epochs=50 \
  exp_name=$RUN \
  save_model.enabled=true \
  save_model.save_local=true \
  save_model.push_to_hub=true \
  save_model.repo_id=$HF_ORG/$RUN \
  save_model.private=true \
  save_model.token=$HF_TOKEN \
  test=false
```

## Train `deepgoplus_w_esm1b`

```bash
export RUN=deepgoplus_w_esm1b_${EXPERIMENT_DATASET_ID}_${ASPECT,,}

CUDA_VISIBLE_DEVICES=0 python -m profuse.train \
  model=deepgoplus_w_esm1b \
  dataset=$DATASET_CFG \
  dataset.source=$EXPERIMENT_DATASET_DIR \
  dataset.format=null \
  dataset.dataset_name=$EXPERIMENT_DATASET_ID \
  dataset.download_if_missing=false \
  dataset.go_obo_path=$GO_OBO \
  dataset.aspect=$ASPECT \
  dataset.num_classes=null \
  model.aspect=$ASPECT \
  model.featuriser.cfg.precomputed_cfg.manifest_path=$RES_EMBED_DIR/manifest.json \
  model.featuriser.cfg.precomputed_cfg.cache_dir=$RES_EMBED_DIR/cache \
  trainer.max_epochs=50 \
  exp_name=$RUN \
  save_model.enabled=true \
  save_model.save_local=true \
  save_model.push_to_hub=true \
  save_model.repo_id=$HF_ORG/$RUN \
  save_model.private=true \
  save_model.token=$HF_TOKEN \
  test=false
```

Notes:
- residue training now defaults to `dataset.loader_profile=low_ram` through `auto`
- `backend=memmap` is the recommended residue runtime backend
- use `dataset.loader_profile=standard` only when RAM is plentiful and you want
  more loader concurrency

## Inference

```bash
export SPLIT=test
export PRED_DIR=$ROOT/predictions/$EXPERIMENT_DATASET_ID/$RUN/$SPLIT
export PRED_CSV=$PRED_DIR/predictions_${ASPECT}_${RUN}.csv

python -m profuse.inference \
  inference.model_dir=$ROOT/models/$EXPERIMENT_DATASET_ID/$ASPECT/$RUN \
  inference.model_filename=checkpoints/best_model.ckpt \
  inference.source=dataset \
  inference.split=$SPLIT \
  inference.output_csv=$PRED_CSV
```

## Overall evaluation

```bash
export RESULTS_DIR=$ROOT/results/$EXPERIMENT_DATASET_ID/$RUN/$ASPECT

profuse benchmark run \
  $EXPERIMENT_DATASET_DIR \
  $PRED_CSV \
  --split test \
  --go-obo $GO_OBO \
  --save-dir $RESULTS_DIR/overall
```

## Sequence novelty subsets

Evaluate the test subsets at `< 0.95`, `< 0.7`, `< 0.5`, and `< 0.4`.

```bash
export SUBSET=70
export IDS_TXT=$EXPERIMENT_DATASET_DIR/test_lt_${SUBSET}.txt
export PRED_SUBSET_CSV=$ROOT/tmp/${RUN}_${ASPECT,,}_lt_${SUBSET}.csv

awk -F, 'NR==FNR{keep[$1]=1; next} FNR==1 || ($1 in keep)' \
  $IDS_TXT \
  $PRED_CSV \
  > $PRED_SUBSET_CSV
```

```bash
profuse benchmark run \
  $EXPERIMENT_DATASET_DIR \
  $PRED_SUBSET_CSV \
  --split test \
  --go-obo $GO_OBO \
  --filter-by-predictions true \
  --save-dir $RESULTS_DIR/lt_${SUBSET}
```

## Information-content, depth, and frequency slices

```bash
profuse benchmark run \
  $EXPERIMENT_DATASET_DIR \
  $PRED_CSV \
  --split test \
  --go-obo $GO_OBO \
  --term-filters "$IC_FILTERS" \
  --save-dir $RESULTS_DIR/information_content
```

```bash
profuse benchmark run \
  $EXPERIMENT_DATASET_DIR \
  $PRED_CSV \
  --split test \
  --go-obo $GO_OBO \
  --term-filters "$DEPTH_FILTERS" \
  --save-dir $RESULTS_DIR/ontology_depth
```

```bash
profuse benchmark run \
  $EXPERIMENT_DATASET_DIR \
  $PRED_CSV \
  --split test \
  --go-obo $GO_OBO \
  --term-filters "$FREQ_FILTERS" \
  --save-dir $RESULTS_DIR/term_frequency
```

## Support-threshold dataset variants

Create the filtered dataset first:

```bash
export BASE_DATASET_ID=$DATASET_ID
export FILTERED_DATASET_ID=${BASE_DATASET_ID}_terms_gt_50

profuse create-dataset \
  --benchmark $BASE_DATASET_ID \
  --name $FILTERED_DATASET_ID \
  --support-threshold 50 \
  --output-dir $ROOT/data \
  --output-format hdf5
```

Then create the sequence-similarity split from the filtered dataset directory:

```bash
export SOURCE_DATASET_DIR=$ROOT/data/benchmarks/$FILTERED_DATASET_ID
export EXPERIMENT_DATASET_ID=${FILTERED_DATASET_ID}_seqsim_40_50_70_95
export EXPERIMENT_DATASET_DIR=$ROOT/data/benchmarks/$EXPERIMENT_DATASET_ID

profuse create-split sequence_similarity \
  --dataset $SOURCE_DATASET_DIR \
  --thresholds $THRESHOLDS \
  --seed 42 \
  --output $EXPERIMENT_DATASET_DIR
```

Train, infer, and evaluate exactly as above, but with:

```bash
export DATASET_ID=$FILTERED_DATASET_ID
export GO_OBO=$ROOT/data/benchmarks/$FILTERED_DATASET_ID/go.obo
```

## Paper baseline table: cut vs unrestricted ground truth

The paper's baseline table compares BLASTp, DIAMOND and MMseqs2 with
ProteinCNN (One-Hot) = `deepgoplus` and ProteinCNN (ESM) = `deepgoplus_w_esm1b`
on four benchmarks: `profuse-cafa3-min{10,50}` and `profuse-cafa5-min{10,50}`.
Each benchmark is reported as "All" and "Low-hom." (the `subset_seq_30`
output directory).

- There is one run per cell; the prediction files are in
  `/cta/share/users/profuse/predictions-new/<family>/<method dir>/`.
- The paper numbers were produced by
  `scripts/run_deepgoplus_prediction_benchmarks.sh`, which writes to
  `results/deepgoplus_predictions_new/`.
- Metrics are read from `metrics_best.csv`:
  - F<sub>w</sub> = column `f_w` in row `f_w`
  - S<sub>w</sub> = column `s_w` in row `s_w`
  - AUPR<sub>w</sub> = column `aupr_w` in row `aupr_w`

The paper numbers use the **cut** ground truth (`profuse-<family>-l-min<N>`):
test annotations restricted to that variant's training vocabulary. The
**unres** ground truth uses the full test annotations of the base benchmark.
Every method's predictions stay inside the min10 or min50 vocabulary,
including the alignment baselines, which transfer only filtered training
annotations. So under `unres` all methods lose the same unreachable labels.

For CAFA5, `unres` scores the test *file* with `profuse evaluate`. Loading the
`profuse-cafa5` directory drops 15 test proteins, whose FASTA IDs were exported
as `X_1` (see "Ground truths" in
[cafa3_cafa5_drift.md](cafa3_cafa5_drift.md)). The file gives 460 / 489 / 475
test proteins (MFO / BPO / CCO). The prediction files in `predictions-new`
already cover them.

| Family | `cut` GT (paper) | `unres` GT | OBO | IA | Low-hom. manifest |
| --- | --- | --- | --- | --- | --- |
| `cafa3` | `profuse-cafa3-l-min<N>` (directory) | `cafa3` (directory) | `cafa3/go.obo` | `cafa3/IA_computed.txt` | `cafa3/test.csv` |
| `profuse-cafa5` | `profuse-cafa5-l-min<N>` (directory) | `profuse-cafa5/test_annotations.tsv` (file) | `cafa5/go-basic.obo` | `cafa5/IA.txt` | `cut`: `profuse-cafa5/test_trainvalref.csv`; `unres`: extended copy (below) |

All paths are under `data/benchmarks/`.

`test_trainvalref.csv` lists only the 590 min10 test proteins. For `unres`,
extend it to all 606 test proteins using the identity to train+val stored in
`profuse-cafa5/test.txt`. None of the 16 added proteins is below 30%, so the
Low-hom. subset stays at the same 60 proteins:

```bash
python - <<'EOF'
import pandas as pd

B = "data/benchmarks/profuse-cafa5"
full = set(pd.read_csv(f"{B}/test_annotations.tsv", sep="\t").EntryID)
ref = pd.read_csv(f"{B}/test_trainvalref.csv")
t = pd.read_csv(f"{B}/test.txt")   # a CSV despite the extension
t["uid"] = [u[:-2] if u not in full and u.endswith("_1") and u[:-2] in full else u for u in t.uid]
x = t.set_index("uid")["temporal_similarity_stratified_seq_max_to_reference"]
add = pd.DataFrame({"uid": sorted(full - set(ref.uid))})
for thr in (30, 40, 50, 70, 95):
    add[f"seq_{thr}"] = [bool(x[u] < thr / 100) for u in add.uid]
for c in ("seq_hard", "seq_medium", "seq_easy"):
    add[c] = False
pd.concat([ref, add[ref.columns]]).to_csv("outputs/baselines_lowhom/profuse-cafa5_test_full_trainvalref.csv", index=False)
EOF
```

Score the 60 prediction files (5 methods × 4 benchmarks × 3 aspects) under both
ground truths. `--test-subset seq_30` limits the subsets to the one the table
reports:

```bash
export ROOT=$PWD
export PRED_ROOT=/cta/share/users/profuse/predictions-new

score () {  # FAMILY MIN METHOD PRED_CSV GT
  local B=$ROOT/data/benchmarks
  local OBO=$B/cafa3/go.obo IA=$B/cafa3/IA_computed.txt CSV=$B/cafa3/test.csv
  if [[ $1 == profuse-cafa5 ]]; then
    OBO=$B/cafa5/go-basic.obo IA=$B/cafa5/IA.txt CSV=$B/profuse-cafa5/test_trainvalref.csv
  fi
  local GT_DIR=$B/$1
  [[ $5 == cut ]] && GT_DIR=$B/profuse-${1#profuse-}-l-min$2
  local OUT=$ROOT/outputs/baselines_lowhom/$5/$1/min$2/$3/$(basename "$4" .csv)
  [[ -f $OUT/subset_seq_30/metrics_best.csv ]] && return 0
  mkdir -p "$OUT"
  if [[ $1 == profuse-cafa5 && $5 == unres ]]; then
    profuse evaluate $B/profuse-cafa5/test_annotations.tsv "$4" \
      --go-obo "$OBO" --ia-file "$IA" \
      --test-subset-manifest $ROOT/outputs/baselines_lowhom/profuse-cafa5_test_full_trainvalref.csv --test-subset seq_30 \
      --th-step 0.001 --n-cpu 4 \
      --save-dir "$OUT" > "$OUT/eval.log" 2>&1
  else
    profuse benchmark run "$GT_DIR" "$4" \
      --split test --go-obo "$OBO" --ia-file "$IA" \
      --test-subset-manifest "$CSV" --test-subset seq_30 \
      --th-step 0.001 --n-cpu 4 \
      --save-dir "$OUT" > "$OUT/eval.log" 2>&1
  fi
}
export -f score

for FAMILY in cafa3 profuse-cafa5; do
  for MIN in 10 50; do
    for PAIR in deepgoplus:deepgoplus_s${MIN}_02032026 deepgoplus_w_esm1b:deepgoplus_w_esm1b_s${MIN} \
                diamond:diamond_s${MIN} blastknn:blastknn_s${MIN} mmseqs2:mmseqs2_s${MIN}; do
      for PRED in $PRED_ROOT/$FAMILY/${PAIR#*:}/predictions_*.csv; do
        for GT in cut unres; do echo "$FAMILY $MIN ${PAIR%%:*} $PRED $GT"; done
      done
    done
  done
done | xargs -P 12 -L 1 bash -c 'score "$@"' _
```

Build the table for each ground truth:

```bash
python - <<'EOF'
import glob
import pandas as pd

rows = []
for p in glob.glob("outputs/baselines_lowhom/*/*/*/*/*/*/metrics_best.csv"):
    gt, family, mn, method, pred, view = p.split("/")[2:8]
    m = pd.read_csv(p).set_index("best_metric")
    rows.append(dict(
        gt=gt, benchmark=f"{family.replace('profuse-', '')}-{mn}", method=method,
        view="All" if view == "All" else "Low-hom", aspect=pred.split("_")[1],
        f_w=m.loc["f_w", "f_w"], s_w=m.loc["s_w", "s_w"], aupr_w=m.loc["aupr_w", "aupr_w"],
    ))
df = pd.DataFrame(rows)
assert (df.groupby(["gt", "benchmark"]).size() == 30).all(), "expected 5 methods x 3 aspects x 2 views"
t = df.set_index(["gt", "benchmark", "method", "aspect", "view"])[["f_w", "s_w", "aupr_w"]]
print(t.unstack(["aspect", "view"]).sort_index(axis=1).round(3).to_string())
EOF
```

Rows with `gt=cut` reproduce the paper table. For example, `cafa3-min10`
`blastknn` BPO All gives `0.483`, `16.170` and `0.323`.
