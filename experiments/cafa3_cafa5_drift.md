# ESM1b MLP CAFA3/CAFA5 Data-Ontology Drift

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
