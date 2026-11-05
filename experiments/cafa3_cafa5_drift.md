# ESM1b MLP CAFA3/CAFA5 Data-Ontology Drift

> **Final test set (2026-11-05).** Results here use the earlier profuse-cafa5 val/test files. The final releases keep only each protein's target aspects under the CAFA 5 13-code evidence rule (test: 582 proteins, 10,916 annotations; training unchanged); see [profuse_cafa5_final.md](profuse_cafa5_final.md). The models and predictions behind the paper tables are collected in `outputs/paper_final/`.

This guide follows the style of [esm1b_mlp_split_sensitivity.md](esm1b_mlp_split_sensitivity.md): explicit
setup, explicit condition definitions, and explicit head choices.

Use `model=esm_precomputed_preset` for ESM1b-plus-MLP. In this checkout,
`model=esm_mlp_preset` uses `ESM-2-8M`, not ESM1b.

## Conditions

The CAFA3 side uses the `min10` label-space variant. That is the right
variant here because it is already supported and keeps enough labels to make
ontology effects visible.

| Condition | Train dataset | Train OBO | Test dataset | Test OBO | Change | Measures |
| --- | --- | --- | --- | --- | --- | --- |
| `ref_d3o3_min10` | `profuse-cafa3-l-min10` | CAFA3 `go.obo` | `profuse-cafa3-l-min10` | CAFA3 `go.obo` | none | old data + old ontology baseline |
| `d3o5_min10` | `profuse-cafa3-l-min10` | CAFA5 `go-basic.obo` | `profuse-cafa3-l-min10` | CAFA5 `go-basic.obo` | ontology only | ontology drift with CAFA3 data fixed |
| `d3o3_to_d5o5_min10` | `profuse-cafa3-l-min10` | CAFA3 `go.obo` | `profuse-cafa5-l-min10` | CAFA5 `go-basic.obo` | dataset + ontology | combined old-to-new shift |
| `ref_d5o5_min10` | `profuse-cafa5-l-min10` | CAFA5 `go-basic.obo` | `profuse-cafa5-l-min10` | CAFA5 `go-basic.obo` | none | modern baseline with min10 label space |

Primary comparisons:

- ontology drift: `ref_d3o3_min10` vs `d3o5_min10`
- combined old-to-new shift: `ref_d3o3_min10` vs `d3o3_to_d5o5_min10`
- modern training/evaluation baseline: `ref_d5o5_min10`
- CAFA3-trained vs CAFA5-trained in CAFA5 evaluation space:
  `d3o3_to_d5o5_min10` vs `ref_d5o5_min10`

## Head selection by label space

Use train label counts, not total labels across all splits.

| Dataset / condition family | Aspect | Train labels | Head |
| --- | --- | ---: | --- |
| `profuse-cafa3-l-min10` | `MFO` | 1,807 | `common_mlp_deep` |
| `profuse-cafa3-l-min10` | `BPO` | 8,819 | `common_mlp_deep` |
| `profuse-cafa3-l-min10` | `CCO` | 1,123 | `common_mlp_deep` |
| `profuse-cafa5-l-min10` | `MFO` | 2,453 | `common_mlp_deep` |
| `profuse-cafa5-l-min10` | `BPO` | 11,000 | `common_mlp_large` |
| `profuse-cafa5-l-min10` | `CCO` | 1,468 | `common_mlp_deep` |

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

## Shared setup

```bash
export ROOT=$PWD
export EPOCHS=50

export CAFA3_EMBED_DIR=$ROOT/data/embeddings/cafa3-esm1b-all
export CAFA5_EMBED_DIR=$ROOT/data/embeddings/profuse-cafa5-esm1b-all
export CAFA3_OBO=$ROOT/data/benchmarks/cafa3/go.obo
export CAFA5_OBO=$ROOT/data/benchmarks/cafa5/Train/go-basic.obo
```

If needed, create the base `profuse-cafa5`:

```bash
python -m profuse.data_pipeline pipeline=cafa5
```

Create CAFA3 min10:

```bash
profuse create-dataset \
  --benchmark cafa3 \
  --name profuse-cafa3-l-min10 \
  --support-threshold 10 \
  --test-targets annotated \
  --output-dir "$ROOT/data" \
  --output-format hdf5
```

Create `profuse-cafa5` min10:

```bash
profuse create-dataset \
  --benchmark profuse-cafa5 \
  --name profuse-cafa5-l-min10 \
  --support-threshold 10 \
  --test-targets annotated \
  --output-dir "$ROOT/data" \
  --output-format hdf5
```

Create pooled ESM1b embeddings once per dataset using
[esm1b_mlp_v2.md](esm1b_mlp_v2.md).

## Script

The script runs one condition and one aspect at a time. This keeps it close to
the command blocks below and avoids hiding the experimental choices in a large
matrix runner.

Dry-run one condition/aspect:

```bash
CONDITION=ref_d3o3_min10 \
ASPECT=MFO \
DRY_RUN=1 \
bash experiments/scripts/run/run_esm1b_mlp_cafa3_cafa5_drift.sh
```

Run one condition/aspect:

```bash
CONDITION=d3o5_min10 \
ASPECT=BPO \
CUDA_VISIBLE_DEVICES=0 \
bash experiments/scripts/run/run_esm1b_mlp_cafa3_cafa5_drift.sh
```

Run the full matrix with an explicit shell loop:

```bash
for CONDITION in ref_d3o3_min10 d3o5_min10 d3o3_to_d5o5_min10 ref_d5o5_min10; do
  for ASPECT in MFO BPO CCO; do
    CONDITION=$CONDITION ASPECT=$ASPECT CUDA_VISIBLE_DEVICES=2 RUN_TRAIN=0 \
      bash experiments/scripts/run/run_esm1b_mlp_cafa3_cafa5_drift.sh
  done
done
```

Useful runtime overrides:

```bash
EPOCHS=100 \
TRAIN_BATCH_SIZE=128 \
INFERENCE_BATCH_SIZE=128 \
CUDA_VISIBLE_DEVICES=0 \
CONDITION=ref_d5o5_min10 \
ASPECT=BPO \
bash experiments/scripts/run/run_esm1b_mlp_cafa3_cafa5_drift.sh
```

The script also allows running with seeds. For example, the full matrix can be run as follows: 

```bash
for SEED in 1 2 3; do
  for CONDITION in ref_d3o3_min10 d3o3_to_d5o5_min10 ref_d5o5_min10; do
    for ASPECT in BPO CCO MFO; do
      SEED=$SEED CONDITION=$CONDITION ASPECT=$ASPECT CUDA_VISIBLE_DEVICES=2 \
        bash experiments/scripts/run/run_esm1b_mlp_cafa3_cafa5_drift.sh
    done
  done
done
```

## Manual pattern

For CAFA3-min10 conditions, use `common_mlp_deep` for every aspect:

```bash
export CONDITION=ref_d3o3_min10
export ASPECT=MFO
export BENCHMARK_ID=cafa3_terms_gt_10
export BENCHMARK_DIR=$ROOT/data/benchmarks/$BENCHMARK_ID
export TRAIN_OBO=$CAFA3_OBO
export TEST_OBO=$CAFA3_OBO
export EMBED_DIR=$CAFA3_EMBED_DIR

export HEAD_PRESET=common_mlp_deep
export HEAD_HIDDEN_DIMS='[512,512]'
export HEAD_DROPOUT=0.1
export RUN=esm1b_mlp_${HEAD_PRESET}_${CONDITION}_${ASPECT,,}
```

Train:

```bash
CUDA_VISIBLE_DEVICES=0 python -m profuse.train \
  model=esm_precomputed_preset \
  dataset=cafa3 \
  dataset.source=$BENCHMARK_DIR \
  dataset.format=null \
  dataset.dataset_name=$BENCHMARK_ID \
  dataset.download_if_missing=false \
  dataset.go_obo_path=$TRAIN_OBO \
  dataset.aspect=$ASPECT \
  model.aspect=$ASPECT \
  model.featuriser.precomputed_cfg.manifest_path=$EMBED_DIR/manifest.json \
  model.featuriser.precomputed_cfg.cache_dir=$EMBED_DIR \
  model.featuriser.precomputed_cfg.local_dir=$EMBED_DIR \
  model.head.hidden_dims="$HEAD_HIDDEN_DIMS" \
  model.head.dropout=$HEAD_DROPOUT \
  trainer.max_epochs=$EPOCHS \
  exp_name=$RUN \
  test=false
```

Inference:

```bash
python -m profuse.inference \
  inference.model_dir=$ROOT/models/$BENCHMARK_ID/$ASPECT/$RUN/checkpoints \
  inference.model_filename=best_model.ckpt \
  inference.source=dataset \
  inference.split=test \
  inference.output_csv=$ROOT/predictions/$CONDITION/$RUN/test/predictions_${ASPECT}_${RUN}.csv
```

Evaluation:

```bash
profuse benchmark run \
  "$BENCHMARK_DIR" \
  "$ROOT/predictions/$CONDITION/$RUN/test/predictions_${ASPECT}_${RUN}.csv" \
  --split test \
  --go-obo "$TEST_OBO" \
  --test-subset-manifest "$BENCHMARK_DIR/test.csv" \
  --save-dir "$ROOT/results/$CONDITION/$RUN/test/${ASPECT,,}"
```

## Cross-dataset note

`d3o3_to_d5o5_min10` trains in the CAFA3-min10 label space and evaluates on
`profuse-cafa5-l-min10`. This is still not closed-label: the CAFA3-trained
model cannot predict CAFA5-min10 labels that are absent from CAFA3-min10.

For this condition, the script disables the inference label-space guard and
creates a temporary patched checkpoint config under:

```text
.runtime_model_configs/d3o3_to_d5o5_min10/<ASPECT>/
```

The patch only swaps the precomputed ESM1b embedding manifest from CAFA3 to
CAFA5. It does not modify the original checkpoint.

## Output layout

- `models/<train_dataset_id>/<ASPECT>/<run>/checkpoints/`
- `predictions/<condition>/<run>/test/`
- `results/<condition>/<run>/test/<aspect>/`
- `outputs/cafa3_cafa5_drift/predictions/<condition>/<run>/test/` (regenerated
  predictions, see below)
- `outputs/cafa3_cafa5_drift/eval/{cut,unres}/<condition>/<run>/test/<aspect>/`
  (Tables 3–4 rescoring)
- `outputs/cafa3_cafa5_drift/predictions_fulltest/<condition>/<run>/test/`,
  `infer_dataset/` and `runtime_configs/` (CAFA5 predictions on the full test
  set, see "Ground truths")
- `outputs/paper_unrestricted/` (LaTeX tables, built by `make_tables.py`)

## Paper Tables 3–4: cut vs unrestricted ground truth

Tables 3–4 use the conditions `ref_d3o3_min10` (C3), `d3o3_to_d5o5_min10`
(C3→C5) and `ref_d5o5_min10` (C5). Every model in these tables was trained on
the base min10 splits, whose checkpoints are in `models/profuse-cafa3-l-min10/`
and `models/profuse-cafa5-l-min10/`.

- Table 3 is the unseeded run (no `_seed` suffix), trained on 2026-04-23.
- Table 4 is the mean ± sample std (`ddof=1`) over the unseeded run and
  `_seed1` to `_seed4`, which were trained overnight on 2026-07-26/27.
- Metrics are read from `metrics_best.csv` as in the ESM1b-MLP guide:
  - F<sub>max,w</sub> = column `f_w` in row `f_w`
  - S<sub>min,w</sub> = column `s_w` in row `s_w`
  - AUPR<sub>w</sub> = column `aupr_w` in row `aupr_w`

### Which prediction files the paper numbers use

The seed 1–4 files are not where the run names suggest. The 07-26
base-split batch was copied into `*_seqsim_s30_tv` directories. The later
sequence-similarity reruns from 07-27 (checkpoints in
`models/profuse-cafa3-l-min10_seqsim_s30_tv/`) then overwrote
`predictions/ref_d3o3_min10*/…_seed{1..4}_*` and the matching `results/`
entries. As a result:

- `results/ref_d3o3_min10*/…_seed*` no longer reproduce Table 4;
- `results/invalid_d3o3_to_d5o5_min10_seqsim_s30_tv/` holds the base-split
  C3→C5 seeds.

| Condition | Unseeded run | Seeds 1–4 |
| --- | --- | --- |
| `ref_d3o3_min10` | `predictions/ref_d3o3_min10/<run>/` | regenerate from `models/profuse-cafa3-l-min10/` (below) |
| `d3o3_to_d5o5_min10` | `predictions/d3o3_to_d5o5_min10/<run>/` | `predictions/d3o3_to_d5o5_min10_seqsim_s30_tv/<run>/` |
| `ref_d5o5_min10` | `predictions/ref_d5o5_min10/<run>/` | `predictions/ref_d5o5_min10_seqsim_s30_tv/<run>/` |

Regenerate the C3 seed predictions from the base-split checkpoints. Pass an
absolute `inference.output_csv`: a relative path is resolved inside the
checkpoint directory. Re-running the unseeded checkpoint this way reproduces
its stored prediction file byte for byte.

```bash
export ROOT=$PWD
for ASPECT in BPO CCO MFO; do
  for SEED in 1 2 3 4; do
    RUN=esm1b_mlp_common_mlp_deep_ref_d3o3_min10_seed${SEED}_${ASPECT,,}
    CUDA_VISIBLE_DEVICES=0 python -m profuse.inference \
      inference.model_source=local \
      inference.model_dir=$ROOT/models/profuse-cafa3-l-min10/$ASPECT/$RUN/checkpoints \
      inference.model_filename=best_model.ckpt \
      inference.source=dataset \
      inference.split=test \
      inference.batch_size=128 \
      inference.enforce_label_space_match=true \
      inference.output_csv=$ROOT/outputs/cafa3_cafa5_drift/predictions/ref_d3o3_min10/$RUN/test/predictions_${ASPECT}_${RUN}.csv \
      +inference.dataset.source=$ROOT/data/benchmarks/profuse-cafa3-l-min10 \
      +inference.dataset.format=null \
      +inference.dataset.dataset_name=null \
      +inference.dataset.download_if_missing=false \
      +inference.dataset.go_obo_path=$ROOT/data/benchmarks/cafa3/go.obo \
      +inference.dataset.aspect=$ASPECT \
      +inference.dataset.transform_labels=true \
      +inference.dataset.dataset_type=sequence
  done
done
```

### Ground truths

The paper numbers use the **cut** ground truth: the test annotations of the
min10 dataset, restricted to that dataset's training vocabulary. The **unres**
ground truth uses the full test annotations of the base benchmark.

C3→C5 is always scored against the same ground truth as C5, never against the
CAFA3 vocabulary. CAFA5 terms that the CAFA3-trained model has no output for
therefore count as misses (see diagnostic 1 below). This is intended: the gap
is a limitation of the model, so it should show up in its scores.

**CAFA5 unres: score the test file, not the benchmark directory.** 15
`profuse-cafa5` proteins are listed in both the validation and the test split.
The exported `test_sequences.fasta` and `test.txt` name their test copies
`X_1`, while `test_annotations.tsv` uses `X`. As a result:

- loading the `profuse-cafa5` directory silently drops these proteins;
- `profuse-cafa5-l-min10` was built without them (446 / 474 / 461 test
  proteins, while `profuse-cafa5-l-min50` keeps 460 / 489 / 475);
- the stored C3→C5 and C5 predictions cover only the min10 test proteins.

For `unres`, the CAFA5 conditions are therefore scored with `profuse evaluate`
on `profuse-cafa5/test_annotations.tsv`, using predictions regenerated on the
full test set (below). The `cut` numbers keep the min10 protein set, as in the
paper.

| Condition | OBO | IA | `cut` GT (paper) | `unres` GT |
| --- | --- | --- | --- | --- |
| `ref_d3o3_min10` | `cafa3/go.obo` | `cafa3/IA_computed.txt` | `profuse-cafa3-l-min10` (directory) | `cafa3` (directory) |
| `d3o3_to_d5o5_min10`, `ref_d5o5_min10` | `cafa5/go-basic.obo` | `cafa5/IA.txt` | `profuse-cafa5-l-min10` (directory) | `profuse-cafa5/test_annotations.tsv` (file) |

All paths are under `data/benchmarks/`. The scored test proteins
(MFO / BPO / CCO) are:

- CAFA3, both ground truths: 1,085 / 2,130 / 1,094
- CAFA5 `cut`: 446 / 474 / 461
- CAFA5 `unres`: 460 / 489 / 475

Build a test-only copy of `profuse-cafa5` with the original FASTA IDs restored
and no validation split. The loader needs a training split, so a 200-protein
slice is included; its content is not used:

```bash
python - <<'EOF'
import shutil
from pathlib import Path
import pandas as pd

src, D = Path("data/benchmarks/profuse-cafa5"), Path("outputs/cafa3_cafa5_drift/infer_dataset/profuse-cafa5-test")
D.mkdir(parents=True, exist_ok=True)
shutil.copy(src / "test_annotations.tsv", D)
full = set(pd.read_csv(src / "test_annotations.tsv", sep="\t").EntryID)
with open(D / "test_sequences.fasta", "w") as out:          # restore X_1 -> X
    for line in open(src / "test_sequences.fasta"):
        if line.startswith(">"):
            pid = line[1:].split()[0]
            if pid not in full and pid.endswith("_1") and pid[:-2] in full:
                line = ">" + pid[:-2] + line[1 + len(pid):]
        out.write(line)
tr = pd.read_csv(src / "train_annotations.tsv", sep="\t")
keep = set(list(dict.fromkeys(tr.EntryID))[:200])
tr[tr.EntryID.isin(keep)].to_csv(D / "train_annotations.tsv", sep="\t", index=False)
with open(D / "train_sequences.fasta", "w") as out:
    write = False
    for line in open(src / "train_sequences.fasta"):
        if line.startswith(">"):
            write = line[1:].split()[0] in keep
        if write:
            out.write(line)
EOF
```

Regenerate the C3→C5 and C5 predictions on the full test set (30 jobs, about a
minute each). The C3→C5 checkpoints are the base-split CAFA3 ones, with their
config patched to read CAFA5 embeddings. Do not reuse
`.runtime_model_configs/`: its seed links now point to the seqsim-trained
reruns. On the proteins both files cover, the new predictions match the stored
ones to within 1e-5.

```bash
export ROOT=$PWD

infer () {  # CONDITION RUN ASPECT GPU
  local MODEL_DIR=$ROOT/models/profuse-cafa5-l-min10/$3/$2/checkpoints
  if [[ $1 == d3o3_to_d5o5_min10 ]]; then
    local SRC=$ROOT/models/profuse-cafa3-l-min10/$3/$2/checkpoints E=$ROOT/data/embeddings/profuse-cafa5-esm1b-all
    MODEL_DIR=$ROOT/outputs/cafa3_cafa5_drift/runtime_configs/$1/$3/$2
    mkdir -p "$MODEL_DIR"
    ln -sfn "$(realpath "$SRC/best_model.ckpt")" "$MODEL_DIR/best_model.ckpt"
    python -c "import sys; from omegaconf import OmegaConf as O; c = O.load(sys.argv[1]); p = c.model.featuriser.precomputed_cfg; p.manifest_path, p.cache_dir, p.local_dir = sys.argv[3] + '/manifest.json', sys.argv[3], sys.argv[3]; O.save(c, sys.argv[2])" \
      "$SRC/config.yaml" "$MODEL_DIR/config.yaml" "$E"
  fi
  CUDA_VISIBLE_DEVICES=$4 python -m profuse.inference \
    inference.model_source=local \
    inference.model_dir=$MODEL_DIR \
    inference.model_filename=best_model.ckpt \
    inference.source=dataset \
    inference.split=test \
    inference.batch_size=128 \
    inference.enforce_label_space_match=false \
    inference.output_csv=$ROOT/outputs/cafa3_cafa5_drift/predictions_fulltest/$1/$2/test/predictions_${3}_${2}.csv \
    +inference.dataset.source=$ROOT/outputs/cafa3_cafa5_drift/infer_dataset/profuse-cafa5-test \
    +inference.dataset.format=null \
    +inference.dataset.dataset_name=null \
    +inference.dataset.download_if_missing=false \
    +inference.dataset.go_obo_path=$ROOT/data/benchmarks/cafa5/go-basic.obo \
    +inference.dataset.aspect=$3 \
    +inference.dataset.transform_labels=true \
    +inference.dataset.dataset_type=sequence
}
export -f infer

i=0
for CONDITION in ref_d5o5_min10 d3o3_to_d5o5_min10; do
  for ASPECT in BPO CCO MFO; do
    HEAD_PRESET=common_mlp_deep
    [[ $CONDITION == ref_d5o5_min10 && $ASPECT == BPO ]] && HEAD_PRESET=common_mlp_large
    for SEED_TAG in "" _seed1 _seed2 _seed3 _seed4; do
      echo "$CONDITION esm1b_mlp_${HEAD_PRESET}_${CONDITION}${SEED_TAG}_${ASPECT,,} $ASPECT $((i++ % 3))"
    done
  done
done | xargs -P 6 -L 1 bash -c 'infer "$@"' _
```

Score the 15 runs per condition under both ground truths:

```bash
export ROOT=$PWD

score () {  # CONDITION RUN ASPECT PRED GT
  local B=$ROOT/data/benchmarks
  local OUT=$ROOT/outputs/cafa3_cafa5_drift/eval/$5/$1/$2/test/${3,,}
  [[ -f $OUT/metrics_best.csv ]] && return 0
  mkdir -p "$OUT"
  if [[ $1 == ref_d3o3_min10 ]]; then
    local GT_DIR=$B/cafa3
    [[ $5 == cut ]] && GT_DIR=$B/profuse-cafa3-l-min10
    profuse benchmark run "$GT_DIR" "$4" --split test \
      --go-obo $B/cafa3/go.obo --ia-file $B/cafa3/IA_computed.txt --n-cpu 4 \
      --save-dir "$OUT" > "$OUT/eval.log" 2>&1
  elif [[ $5 == cut ]]; then
    profuse benchmark run $B/profuse-cafa5-l-min10 "$4" --split test \
      --go-obo $B/cafa5/go-basic.obo --ia-file $B/cafa5/IA.txt --n-cpu 4 \
      --save-dir "$OUT" > "$OUT/eval.log" 2>&1
  else
    profuse evaluate $B/profuse-cafa5/test_annotations.tsv "$4" \
      --go-obo $B/cafa5/go-basic.obo --ia-file $B/cafa5/IA.txt --th-step 0.001 --n-cpu 4 \
      --save-dir "$OUT" > "$OUT/eval.log" 2>&1
  fi
}
export -f score

for ASPECT in BPO CCO MFO; do
  for CONDITION in ref_d3o3_min10 d3o3_to_d5o5_min10 ref_d5o5_min10; do
    HEAD_PRESET=common_mlp_deep
    [[ $CONDITION == ref_d5o5_min10 && $ASPECT == BPO ]] && HEAD_PRESET=common_mlp_large
    for SEED_TAG in "" _seed1 _seed2 _seed3 _seed4; do
      RUN=esm1b_mlp_${HEAD_PRESET}_${CONDITION}${SEED_TAG}_${ASPECT,,}
      for GT in cut unres; do
        if [[ $GT == unres && $CONDITION != ref_d3o3_min10 ]]; then
          PRED_DIR=$ROOT/outputs/cafa3_cafa5_drift/predictions_fulltest/$CONDITION
        elif [[ -z $SEED_TAG ]]; then
          PRED_DIR=$ROOT/predictions/$CONDITION
        elif [[ $CONDITION == ref_d3o3_min10 ]]; then
          PRED_DIR=$ROOT/outputs/cafa3_cafa5_drift/predictions/$CONDITION
        else
          PRED_DIR=$ROOT/predictions/${CONDITION}_seqsim_s30_tv
        fi
        echo "$CONDITION $RUN $ASPECT $PRED_DIR/$RUN/test/predictions_${ASPECT}_${RUN}.csv $GT"
      done
    done
  done
done | xargs -P 12 -L 1 bash -c 'score "$@"' _
```

Build Table 3 (unseeded run) and Table 4 (mean ± std) for each ground truth.
`mi_w` and `ru_w` are taken at the S<sub>min,w</sub> threshold, for the
misinformation / remaining-uncertainty decomposition:

```bash
python - <<'EOF'
import glob, re
import pandas as pd

rows = []
for p in glob.glob("outputs/cafa3_cafa5_drift/eval/*/*/*/test/*/metrics_best.csv"):
    gt, cond, run, _, aspect = p.split("/")[3:8]
    m = pd.read_csv(p).set_index("best_metric")
    rows.append(dict(
        gt=gt, cond=cond, aspect=aspect.upper(),
        seed=int((re.search(r"_seed(\d+)_", run) or [None, 0])[1]),
        fmax_w=m.loc["f_w", "f_w"], smin_w=m.loc["s_w", "s_w"], aupr_w=m.loc["aupr_w", "aupr_w"],
        mi_w=m.loc["s_w", "mi_w"], ru_w=m.loc["s_w", "ru_w"],
    ))
df = pd.DataFrame(rows)
keys, metrics = ["gt", "cond", "aspect"], ["fmax_w", "smin_w", "aupr_w", "mi_w", "ru_w"]
assert (df.groupby(keys).size() == 5).all(), "expected 5 runs per cell"
print("Table 3\n", df[df.seed == 0].set_index(keys)[metrics].unstack("aspect").round(3).to_string())
print("Table 4\n", df.groupby(keys)[metrics].agg(["mean", "std"]).round(3).to_string())
EOF
```

Rows with `gt=cut` reproduce the paper tables exactly. For example, C3→C5 BPO
gives `0.334±0.006`, `28.374±0.216` and `0.257±0.005` in Table 4.

## Post-Hoc Diagnostics

These checks quantify the label-space and ontology effects behind the `d3o3_to_d5o5_min10` transfer setting. Unless noted otherwise, benchmark-side measurements use the full benchmark label space under the evaluation OBO, and recall-ceiling measurements use the benchmark test split.

### 1. Label-space mismatch against the CAFA5 benchmark

| Aspect | |GO_model| | |GO_benchmark| | |intersect| | |benchmark-model| | % benchmark unpredictable | |model-benchmark| | % model irrelevant |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MFO | 1,807 | 2,482 | 1,645 | 837 | 33.7% | 162 | 9.0% |
| BPO | 8,819 | 11,070 | 8,102 | 2,968 | 26.8% | 717 | 8.1% |
| CCO | 1,123 | 1,482 | 992 | 490 | 33.1% | 131 | 11.7% |

This is the direct label-overlap version of the main claim: the CAFA3-trained model cannot score labels it never had output units for, and the mismatch is worst in BPO.

### 2. Coverage / recall ceiling on the CAFA5 test split

| Aspect | Test proteins | % proteins with missing truth labels | Avg unreachable truth fraction | Median unreachable truth fraction | Micro unreachable truth fraction | Micro recall ceiling |
| --- | --- | --- | --- | --- | --- | --- |
| MFO | 446 | 44.4% | 9.0% | 0.0% | 10.3% | 89.7% |
| BPO | 474 | 43.5% | 3.7% | 0.0% | 3.5% | 96.5% |
| CCO | 461 | 99.3% | 17.8% | 12.5% | 13.8% | 86.2% |

The micro recall ceiling is the upper bound imposed by missing output labels alone. This explains why cross-benchmark transfer can lose Fmax and AUPR while pushing Smin upward.

### 3. Train-label frequency distribution (why `min10` to `min50` hurts some ontologies more)

| Dataset | Aspect | Train labels | Rare labels (10-49) | % rare | 10-19 | 20-49 | 50-99 | 100+ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D3 min10 | MFO | 1,807 | 1,150 | 63.6% | 657 | 493 | 221 | 403 |
| D5 min10 | MFO | 2,481 | 1,600 | 64.5% | 873 | 727 | 321 | 532 |
| D3 min10 | BPO | 8,819 | 5,137 | 58.2% | 2,562 | 2,575 | 1,260 | 2,344 |
| D5 min10 | BPO | 11,069 | 6,137 | 55.4% | 2,987 | 3,150 | 1,767 | 3,096 |
| D3 min10 | CCO | 1,123 | 588 | 52.4% | 306 | 282 | 140 | 389 |
| D5 min10 | CCO | 1,482 | 771 | 52.0% | 405 | 366 | 207 | 490 |

The `10-49` bucket is the part of the tail that would disappear under a `min50` filter. BPO carries the heaviest tail in both datasets, while MFO is materially more concentrated.

### 4. GO graph statistics for CAFA3 vs CAFA5 ontologies

| Ontology | Aspect | Nodes | Edges | Avg depth | Branching factor | Avg shortest path length* |
| --- | --- | --- | --- | --- | --- | --- |
| CAFA3 go.obo | MFO | 9,989 | 12,186 | 5.220 | 5.985 | 8.865 |
| CAFA3 go.obo | BPO | 28,282 | 60,454 | 5.485 | 3.928 | 7.873 |
| CAFA3 go.obo | CCO | 3,877 | 7,291 | 3.803 | 5.591 | 5.161 |
| CAFA5 go-basic.obo | MFO | 11,263 | 13,747 | 4.963 | 6.712 | 8.152 |
| CAFA5 go-basic.obo | BPO | 27,942 | 55,956 | 5.416 | 3.818 | 8.357 |
| CAFA5 go-basic.obo | CCO | 4,043 | 6,498 | 3.701 | 5.029 | 5.293 |

*Average shortest path length is sampled on the largest undirected connected component using 256 source nodes. The directionality and edge set still come from the GO DAG (`is_a` + `part_of`).

This does not support a blanket 'CAFA5 is structurally simpler' story. The ontology changed, but the stronger measurable effect here is label-space mismatch plus long-tail drift, especially in BPO.

### 5. Prediction entropy

| Condition | Aspect | Mean norm entropy | Median norm entropy | Mean top-1 mass | Fmax | AUPR | Smin |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ref_d3o3_min10 | MFO | 0.460 | 0.465 | 0.128 | 0.567 | 0.546 | 4.963 |
| d3o5_min10 | MFO | 0.484 | 0.490 | 0.115 | 0.556 | 0.537 | 5.212 |
| d3o3_to_d5o5_min10 | MFO | 0.474 | 0.480 | 0.121 | 0.584 | 0.541 | 4.437 |
| ref_d5o5_min10 | MFO | 0.456 | 0.453 | 0.138 | 0.630 | 0.615 | 4.427 |
| ref_d3o3_min10 | BPO | 0.634 | 0.641 | 0.026 | 0.480 | 0.408 | 21.825 |
| d3o5_min10 | BPO | 0.642 | 0.642 | 0.026 | 0.465 | 0.398 | 21.793 |
| d3o3_to_d5o5_min10 | BPO | 0.642 | 0.645 | 0.022 | 0.368 | 0.309 | 32.059 |
| ref_d5o5_min10 | BPO | 0.632 | 0.638 | 0.025 | 0.399 | 0.342 | 29.103 |
| ref_d3o3_min10 | CCO | 0.525 | 0.532 | 0.078 | 0.620 | 0.648 | 7.425 |
| d3o5_min10 | CCO | 0.515 | 0.521 | 0.080 | 0.603 | 0.643 | 6.676 |
| d3o3_to_d5o5_min10 | CCO | 0.534 | 0.535 | 0.073 | 0.669 | 0.701 | 5.821 |
| ref_d5o5_min10 | CCO | 0.487 | 0.488 | 0.100 | 0.665 | 0.726 | 6.011 |

Entropy is computed per protein after normalizing the full score vector to sum to 1. Lower entropy means a sharper prediction distribution. For BPO, the cross-benchmark condition is sharper than the in-domain CAFA3 reference while still scoring worse on the CAFA5 benchmark, which is consistent with 'more confident but less compatible with the benchmark label space.'

### Takeaways

- Strongest label-space mismatch is `MFO`: `33.7%` of CAFA5 benchmark labels are absent from the CAFA3-trained model space.
- The tightest recall ceiling is also `CCO`: only `86.2%` micro recall is reachable before scoring starts.
- On the shared CAFA5 benchmark, BPO shifts from `Fmax=0.399, AUPR=0.342, Smin=29.103` for `ref_d5o5_min10` to `Fmax=0.368, AUPR=0.309, Smin=32.059` for `d3o3_to_d5o5_min10`.
- BPO prediction entropy goes `0.634` (`ref_d3o3_min10`) -> `0.642` (`d3o3_to_d5o5_min10`) -> `0.632` (`ref_d5o5_min10`).
