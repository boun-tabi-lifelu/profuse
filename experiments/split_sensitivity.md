# ESM1b MLP Experiments 

> **Final test set (2026-11-05).** Results here use the earlier profuse-cafa5 val/test files. The final releases keep only each protein's target aspects under the CAFA 5 13-code evidence rule (test: 582 proteins, 10,916 annotations; training unchanged); see [profuse_cafa5_final.md](profuse_cafa5_final.md). The models and predictions behind the paper tables are collected in `outputs/paper_final/`.

This guide covers pooled ESM1b protein embeddings plus an MLP head through
`model=esm_precomputed_preset`. It includes:

- `profuse-cafa3-l-min10`
- `profuse-cafa3-l-min50`
- preserved-test CAFA3 random train/val variants
- preserved-test CAFA3 sequence-similarity train/val variants
- `profuse-cafa5` on its default split

Use the shared conventions in [experiments_overview.md](experiments_overview.md)
first.

## Related Guides

- [README.md](README.md): experiment-guide index for this directory.
- [experiments_overview.md](experiments_overview.md): shared scope, ownership,
  outputs, dataset preparation, and QA checklist.
- [profuse_cafa3_release_stats.md](profuse_cafa3_release_stats.md): CAFA3
  release-level protein and label counts used for the head-capacity mapping
  below.
- [deepgoplus_family.md](deepgoplus_family.md): `deepgoplus` and
  `deepgoplus_w_esm1b` for sequence novelty, label-distribution, and
  support-threshold experiments.
- [po2go_precomputed.md](po2go_precomputed.md): `po2go_precomputed` for
  sequence novelty, label-distribution, and support-threshold experiments.
- [structure_based.md](structure_based.md): `deepfri` and `deepfri_esm` for
  structural novelty experiments.
- [baselines_temporal_semantic_drift.md](baselines_temporal_semantic_drift.md):
  sequence baselines plus temporal robustness, GO semantic drift, and final
  artifact assembly.

## Important note on model choice

In this checkout, `model=esm_mlp_preset` uses `ESM-2-8M`, not ESM1b. For an
ESM1b-plus-MLP workflow, use `model=esm_precomputed_preset` and point it at
pooled ESM1b protein embeddings.

By default, `esm_precomputed`, `esm_precomputed_preset`, and
`esm_mlp_preset` use the shared `common_mlp` head (`[512]`, dropout `0.1`).
For larger label spaces, use the larger shared heads:

- `common_mlp`: `hidden_dims=[512]`, `dropout=0.1`
- `common_mlp_deep`: `hidden_dims=[512,512]`, `dropout=0.1`
- `common_mlp_large`: `hidden_dims=[1024,512]`, `dropout=0.2`

For `model=esm_precomputed_preset`, the nested classifier is `model.head`, so
this guide uses direct overrides:

- `model.head.hidden_dims=...`
- `model.head.dropout=...`

instead of relying on a config-group swap during CLI composition.

## Head selection by label space

Use train label counts, not total labels across all splits, when selecting MLP
capacity.

The mapping below comes from the released CAFA3 exports summarized in
[profuse_cafa3_release_stats.md](profuse_cafa3_release_stats.md).

| Release / experiment family | Aspect | Train labels | Recommended head |
| --- | --- | ---: | --- |
| `profuse-cafa3` | `MFO` | 5,757 | `common_mlp_deep` |
| `profuse-cafa3` | `BPO` | 15,725 | `common_mlp_large` |
| `profuse-cafa3` | `CCO` | 2,146 | `common_mlp_deep` |
| `profuse-cafa3-L-min10` / `cafa3_terms_gt_10` | `MFO` | 1,807 | `common_mlp_deep` |
| `profuse-cafa3-L-min10` / `cafa3_terms_gt_10` | `BPO` | 8,819 | `common_mlp_deep` |
| `profuse-cafa3-L-min10` / `cafa3_terms_gt_10` | `CCO` | 1,123 | `common_mlp_deep` |
| `profuse-cafa3-L-min50` / `cafa3_terms_gt_50` | `MFO` | 633 | `common_mlp` |
| `profuse-cafa3-L-min50` / `cafa3_terms_gt_50` | `BPO` | 3,642 | `common_mlp` |
| `profuse-cafa3-L-min50` / `cafa3_terms_gt_50` | `CCO` | 533 | `common_mlp` |

For the datasets used in this guide:

- `profuse-cafa3-L-min10`: use `common_mlp_deep` for all aspects
- `profuse-cafa3-L-min50`: use `common_mlp` for all aspects
- `profuse-cafa3-L-min50_random_tv`: use `common_mlp`
- `profuse-cafa3-L-min50_seqsim_tv`: use `common_mlp`

## Shared setup

```bash
export ROOT=$PWD
export ASPECT=MFO
export EPOCHS=50

export CAFA3_EMBED_DIR=$ROOT/data/embeddings/cafa3-esm1b-all
export CAFA5_EMBED_DIR=$ROOT/data/embeddings/profuse-cafa5-esm1b-all
export CAFA5_OBO=$ROOT/data/benchmarks/cafa5/Train/go-basic.obo
```

If `data/benchmarks/profuse-cafa5` does not exist yet, build it with:

```bash
python -m profuse.data_pipeline pipeline=cafa5
```

Create the pooled ESM1b embeddings once per dataset.

Storage/training guidance for pooled protein embeddings:

- keep `$CAFA3_EMBED_DIR` / `$CAFA5_EMBED_DIR` as the archival source of truth
- `embeddings.parquet` is useful for interchange and Hub publishing
- use `backend=in_memory` when the pooled table fits in RAM
- use `backend=memmap` with `cache_dir=$.../cache` when host RAM is tight

```bash
python -m profuse.embed_protein \
  dataset=cafa3 \
  encoder=esm1b \
  pooling=mean \
  embedding.level=protein \
  embedding.output_dir=$CAFA3_EMBED_DIR \
  embedding.model_name=ESM-1b \
  embedding.embedding_dim=1280 \
  embedding.write_shards=true \
  embedding.write_manifest=true \
  embedding.write_index=true \
  embedding.write_parquet=true
```

```bash
python -m profuse.embed_protein \
  dataset=profuse-cafa5 \
  encoder=esm1b \
  pooling=mean \
  +embed_protein=profuse_cafa5_esm1b
```

## Shared head snippets

Pick one block from the mapping above before launching training.

`common_mlp`:

```bash
export HEAD_PRESET=common_mlp
export HEAD_HIDDEN_DIMS='[512]'
export HEAD_DROPOUT=0.1
```

`common_mlp_deep`:

```bash
export HEAD_PRESET=common_mlp_deep
export HEAD_HIDDEN_DIMS='[512,512]'
export HEAD_DROPOUT=0.1
```

`common_mlp_large`:

```bash
export HEAD_PRESET=common_mlp_large
export HEAD_HIDDEN_DIMS='[1024,512]'
export HEAD_DROPOUT=0.2
```

The training commands below include `HEAD_PRESET` in `RUN` so repeated runs
with different head capacities do not overwrite each other.

## Create filtered CAFA3 datasets

Create the filtered CAFA3 datasets once. These dataset directories already
contain the pruned GO annotations, so later training and inference commands
should just point at them directly.

```bash
profuse create-dataset \
  --benchmark cafa3 \
  --name profuse-cafa3-l-min10 \
  --support-threshold 10 \
  --test-targets annotated \
  --output-dir $ROOT/data \
  --output-format hdf5
```

```bash
profuse create-dataset \
  --benchmark cafa3 \
  --name profuse-cafa3-l-min50 \
  --support-threshold 50 \
  --test-targets annotated \
  --output-dir $ROOT/data \
  --output-format hdf5
```

Use either filtered dataset by changing only:

```bash
export DATASET_ID=profuse-cafa3-l-min50
```

or:

```bash
export DATASET_ID=cafa3_terms_gt_10
```

For `profuse-cafa3-l-min10`, select `common_mlp_deep`. For `profuse-cafa3-l-min50`,
select `common_mlp`.

## CAFA3 random train/val variant

Create a random train/val split while preserving the filtered CAFA3 test split:

```bash
export DATASET_ID=profuse-cafa3-l-min50
export DATASET_DIR=$ROOT/data/benchmarks/$DATASET_ID
export GO_OBO=$DATASET_DIR/go.obo
export BENCHMARK_ID=${DATASET_ID}_random_tv
export BENCHMARK_DIR=$ROOT/data/benchmarks/$BENCHMARK_ID

profuse create-split random \
  --dataset $DATASET_DIR \
  --preserve-test \
  --seed 42 \
  --output $BENCHMARK_DIR
```

```bash
find "$DATASET_DIR" -maxdepth 1 -type f \
  \( -name 'test.csv' -o -name 'test_lt_*' -o -name 'test_seq_*' -o -name 'test_struct_*' -o -name 'test_LK*' -o -name 'test_NK_*' \) \
  -exec cp -a {} "$BENCHMARK_DIR"/ \;
```

This variant inherits the `cafa3_terms_gt_50` label space, so use
`common_mlp`.

Train:

```bash
export HEAD_PRESET=common_mlp
export HEAD_HIDDEN_DIMS='[512]'
export HEAD_DROPOUT=0.1
export RUN=esm1b_mlp_preset_${HEAD_PRESET}_${BENCHMARK_ID}_${ASPECT,,}

CUDA_VISIBLE_DEVICES=1 python -m profuse.train \
  model=esm_precomputed_preset \
  dataset=cafa3 \
  dataset.source=$BENCHMARK_DIR \
  dataset.format=null \
  dataset.dataset_name=$BENCHMARK_ID \
  dataset.download_if_missing=false \
  dataset.go_obo_path=$GO_OBO \
  dataset.aspect=$ASPECT \
  model.aspect=$ASPECT \
  model.featuriser.precomputed_cfg.manifest_path=$CAFA3_EMBED_DIR/manifest.json \
  model.featuriser.precomputed_cfg.cache_dir=$CAFA3_EMBED_DIR \
  model.featuriser.precomputed_cfg.local_dir=$CAFA3_EMBED_DIR \
  model.head.hidden_dims="$HEAD_HIDDEN_DIMS" \
  model.head.dropout=$HEAD_DROPOUT \
  trainer.max_epochs=$EPOCHS \
  exp_name=$RUN \
  test=false
```

If you rerun the same workflow from `cafa3_terms_gt_10`, replace the head block
above with `common_mlp_deep`.

Inference:

```bash
export SPLIT=test
```

Run the same command again with `export SPLIT=val` for val predictions.

```bash
export CUDA_VISIBLE_DEVICES=1
python -m profuse.inference \
  inference.model_dir=$ROOT/models/$BENCHMARK_ID/$ASPECT/$RUN \
  inference.model_filename=checkpoints/best_model.ckpt \
  inference.source=dataset \
  inference.split=$SPLIT \
  inference.output_csv=$ROOT/predictions/$BENCHMARK_ID/$RUN/$SPLIT/predictions_${ASPECT}_${RUN}.csv
```

Evaluation:

```bash
profuse benchmark run \
  "$BENCHMARK_DIR" \
  "$ROOT/predictions/$BENCHMARK_ID/$RUN/test/predictions_${ASPECT}_${RUN}.csv" \
  --split test \
  --go-obo "$GO_OBO" \
  --test-subset-manifest "$BENCHMARK_DIR/test.csv" \
  --save-dir "$ROOT/results/$BENCHMARK_ID/$RUN/test/${ASPECT,,}"
```

## CAFA3 sequence-similarity train/val variant

Create a sequence-similarity train/val split while preserving the filtered
CAFA3 test split:

```bash
export DATASET_ID=profuse-cafa3-l-min50
export DATASET_DIR=$ROOT/data/benchmarks/$DATASET_ID
export GO_OBO=$DATASET_DIR/go.obo
export BENCHMARK_ID=${DATASET_ID}_seqsim_tv
export BENCHMARK_DIR=$ROOT/data/benchmarks/$BENCHMARK_ID

profuse create-split sequence_similarity \
  --dataset $DATASET_DIR \
  --preserve-test \
  --thresholds 0.3 \
  --sequence-backend mmseqs \
  --seed 42 \
  --output $BENCHMARK_DIR
```

This variant also inherits the `profuse-cafa3-l-min50` label space, so use
`common_mlp`.

Train:

```bash
export HEAD_PRESET=common_mlp
export HEAD_HIDDEN_DIMS='[512]'
export HEAD_DROPOUT=0.1
export RUN=esm1b_mlp_preset_${HEAD_PRESET}_${BENCHMARK_ID}_${ASPECT,,}

CUDA_VISIBLE_DEVICES=1 python -m profuse.train \
  model=esm_precomputed_preset \
  dataset=cafa3 \
  dataset.source=$BENCHMARK_DIR \
  dataset.format=null \
  dataset.dataset_name=$BENCHMARK_ID \
  dataset.download_if_missing=false \
  dataset.go_obo_path=$GO_OBO \
  dataset.aspect=$ASPECT \
  model.aspect=$ASPECT \
  model.featuriser.precomputed_cfg.manifest_path=$CAFA3_EMBED_DIR/manifest.json \
  model.featuriser.precomputed_cfg.cache_dir=$CAFA3_EMBED_DIR \
  model.featuriser.precomputed_cfg.local_dir=$CAFA3_EMBED_DIR \
  model.head.hidden_dims="$HEAD_HIDDEN_DIMS" \
  model.head.dropout=$HEAD_DROPOUT \
  trainer.max_epochs=$EPOCHS \
  exp_name=$RUN \
  test=false
```

Inference:

```bash
export SPLIT=val
```

Run the same command again with `export SPLIT=test` for test predictions.

```bash
python -m profuse.inference \
  inference.model_dir=$ROOT/models/$BENCHMARK_ID/$ASPECT/$RUN \
  inference.model_filename=checkpoints/best_model.ckpt \
  inference.source=dataset \
  inference.split=$SPLIT \
  inference.output_csv=$ROOT/predictions/$BENCHMARK_ID/$RUN/$SPLIT/predictions_${ASPECT}_${RUN}.csv
```

Evaluation:

```bash
profuse benchmark run \
  "$BENCHMARK_DIR" \
  "$ROOT/predictions/$BENCHMARK_ID/$RUN/test/predictions_${ASPECT}_${RUN}.csv" \
  --split test \
  --go-obo "$GO_OBO" \
  --test-subset-manifest "$BENCHMARK_DIR/test.csv" \
  --save-dir "$ROOT/results/$BENCHMARK_ID/$RUN/test/${ASPECT,,}"
```

## `profuse-cafa5` default split

`profuse-cafa5` already ships with its default split, so no extra split-creation
step is needed.

This guide keeps `profuse-cafa5` on the default `common_mlp` head because the
CAFA3 release-size mapping above does not include its label counts.

Train:

```bash
export BENCHMARK_ID=profuse-cafa5
export BENCHMARK_DIR=$ROOT/data/benchmarks/$BENCHMARK_ID
export HEAD_PRESET=common_mlp
export HEAD_HIDDEN_DIMS='[512]'
export HEAD_DROPOUT=0.1
export RUN=esm1b_mlp_preset_${HEAD_PRESET}_${BENCHMARK_ID}_${ASPECT,,}

CUDA_VISIBLE_DEVICES=1 python -m profuse.train \
  model=esm_precomputed_preset \
  dataset=profuse-cafa5 \
  dataset.aspect=$ASPECT \
  model.aspect=$ASPECT \
  model.featuriser.precomputed_cfg.manifest_path=$CAFA5_EMBED_DIR/manifest.json \
  model.featuriser.precomputed_cfg.cache_dir=$CAFA5_EMBED_DIR \
  model.featuriser.precomputed_cfg.local_dir=$CAFA5_EMBED_DIR \
  model.head.hidden_dims="$HEAD_HIDDEN_DIMS" \
  model.head.dropout=$HEAD_DROPOUT \
  trainer.max_epochs=$EPOCHS \
  exp_name=$RUN \
  test=false
```

Inference:

```bash
export SPLIT=val
```

Run the same command again with `export SPLIT=test` for test predictions.

```bash
python -m profuse.inference \
  inference.model_dir=$ROOT/models/$BENCHMARK_ID/$ASPECT/$RUN \
  inference.model_filename=checkpoints/best_model.ckpt \
  inference.source=dataset \
  inference.split=$SPLIT \
  inference.output_csv=$ROOT/predictions/$BENCHMARK_ID/$RUN/$SPLIT/predictions_${ASPECT}_${RUN}.csv
```

Evaluation:

```bash
profuse benchmark run \
  $BENCHMARK_DIR \
  $ROOT/predictions/$BENCHMARK_ID/$RUN/$SPLIT/predictions_${ASPECT}_${RUN}.csv \
  --split $SPLIT \
  --go-obo $CAFA5_OBO \
  --save-dir $ROOT/results/$BENCHMARK_ID/$RUN/$SPLIT/${ASPECT,,}
```

## Paper Tables 1–2: cut vs unrestricted ground truth

Tables 1–2 report this model on the four CAFA3 train/val variants
(`profuse-cafa3-l-min{10,50}_{random_tv,seqsim_s30_tv}`), trained with
[scripts/seed_split_sensitivity.sh](scripts/seed_split_sensitivity.sh).

- Table 1 is the unseeded run: the run name has no `_seed` suffix, and training
  used `seed=null`.
- Table 2 is the mean ± sample std (`ddof=1`) over the unseeded run and
  `_seed1` to `_seed4`.
- Each metric is read from its own row of `metrics_best.csv`:
  - F<sub>max,w</sub> = column `f_w` in row `f_w`
  - S<sub>min,w</sub> = column `s_w` in row `s_w`
  - AUPR<sub>w</sub> = column `aupr_w` in row `aupr_w`
- "All" is the `All/` output directory and "Low-hom." is `subset_seq_30/`.

The paper numbers are scored against the **cut** ground truth: each variant's
own `test_annotations.tsv`. These annotations are propagated and then
restricted to that variant's training vocabulary, which removes rare test
terms that no model with the vocabulary can predict. The **unres** ground truth
scores the same predictions against the CAFA3 leaf annotations in
`data/benchmarks/cafa3`, which the evaluator propagates over `is_a` and
`part_of`. The two differ only in the test labels:

- the GO file, `IA_computed.txt` and `test.csv` have the same md5 in all of
  these directories;
- the test proteins are the same (MFO / BPO / CCO: 1,085 / 2,130 / 1,094).

The cut raises the scores, more for `min50` than for `min10`.

| GT | Benchmark directory passed to `profuse benchmark run` |
| --- | --- |
| `cut` (paper) | `data/benchmarks/<BENCHMARK_ID>` |
| `unres` | `data/benchmarks/cafa3` |

Score the existing test predictions under both ground truths. Each call takes
about 3 minutes on one core, so the loop runs them in parallel:

```bash
export ROOT=$PWD

score () {  # BENCHMARK_ID RUN ASPECT GT
  local GT_DIR=$ROOT/data/benchmarks/cafa3
  [[ $4 == cut ]] && GT_DIR=$ROOT/data/benchmarks/$1
  local OUT=$ROOT/outputs/split_sensitivity/$4/$1/$2/test/${3,,}
  [[ -f $OUT/subset_seq_30/metrics_best.csv ]] && return 0
  mkdir -p "$OUT"
  profuse benchmark run "$GT_DIR" \
    "$ROOT/predictions/$1/$2/test/predictions_${3}_${2}.csv" \
    --split test \
    --go-obo $ROOT/data/benchmarks/cafa3/go.obo \
    --ia-file $ROOT/data/benchmarks/cafa3/IA_computed.txt \
    --test-subset-manifest $ROOT/data/benchmarks/cafa3/test.csv \
    --test-subset seq_30 \
    --n-cpu 4 \
    --save-dir "$OUT" > "$OUT/eval.log" 2>&1
}
export -f score

for BENCHMARK_ID in profuse-cafa3-l-min10_random_tv profuse-cafa3-l-min10_seqsim_s30_tv \
                    profuse-cafa3-l-min50_random_tv profuse-cafa3-l-min50_seqsim_s30_tv; do
  [[ $BENCHMARK_ID == *min10* ]] && HEAD_PRESET=common_mlp_deep || HEAD_PRESET=common_mlp
  for ASPECT in BPO CCO MFO; do
    for SEED_TAG in "" _seed1 _seed2 _seed3 _seed4; do
      for GT in cut unres; do
        echo "$BENCHMARK_ID esm1b_mlp_preset_${HEAD_PRESET}_${BENCHMARK_ID}${SEED_TAG}_${ASPECT,,} $ASPECT $GT"
      done
    done
  done
done | xargs -P 12 -L 1 bash -c 'score "$@"' _
```

Build Table 1 (unseeded run) and Table 2 (mean ± std) for each ground truth:

```bash
python - <<'EOF'
import glob, re
import pandas as pd

rows = []
for p in glob.glob("outputs/split_sensitivity/*/*/*/test/*/*/metrics_best.csv"):
    gt, bench, run, _, aspect, view = p.split("/")[2:8]
    m = pd.read_csv(p).set_index("best_metric")
    rows.append(dict(
        gt=gt, label=bench.split("-l-")[1].split("_")[0],
        split="random" if "random" in bench else "seqsim",
        view="All" if view == "All" else "Low-hom", aspect=aspect.upper(),
        seed=int((re.search(r"_seed(\d+)_", run) or [None, 0])[1]),
        fmax_w=m.loc["f_w", "f_w"], smin_w=m.loc["s_w", "s_w"], aupr_w=m.loc["aupr_w", "aupr_w"],
    ))
df = pd.DataFrame(rows)
keys, metrics = ["gt", "label", "split", "view", "aspect"], ["fmax_w", "smin_w", "aupr_w"]
assert (df.groupby(keys).size() == 5).all(), "expected 5 runs per cell"
print("Table 1\n", df[df.seed == 0].set_index(keys)[metrics].unstack("aspect").round(3).to_string())
print("Table 2\n", df.groupby(keys)[metrics].agg(["mean", "std"]).round(3).to_string())
EOF
```

Rows with `gt=cut` reproduce the paper tables exactly. For example, min10 /
random / All / BPO gives `0.418±0.016`, `16.875±0.259` and `0.340±0.014`.

## Output layout

These commands write to:

- `models/<benchmark_id>/<aspect>/<run_name>/`
- `predictions/<benchmark_id>/<run_name>/{val,test}/`
- `results/<benchmark_id>/<run_name>/{val,test}/`
- `outputs/split_sensitivity/{cut,unres}/<benchmark_id>/<run_name>/test/<aspect>/{All,subset_seq_30}/`
  (Tables 1–2 rescoring)
