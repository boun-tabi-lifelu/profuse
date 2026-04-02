# NeurIPS 2026 Evaluations & Datasets Outline for ProFuSE

## Working title

**ProFuSE: Component-Isolated Evaluation for Protein Function Prediction Across Data, Model, and Metric Pipelines**

Alternative short title:

**ProFuSE: An Executable Evaluation Framework for Protein Function Prediction**

## One-sentence thesis

Protein function prediction conclusions depend heavily on data curation, split protocol, model composition, and evaluation settings; ProFuSE makes those factors executable, auditable, and isolatable inside one benchmark framework.

## Scope recommendation

- Main benchmark: `profuse-cafa5`
- Main ontology in the paper body: `BPO`
- Appendix sanity check: `MFO`
- Keep `CCO` out of the core story unless results are already available
- Main empirical emphasis: `sequence baselines + neural sequence models + evaluation sensitivity`
- Keep `structure` as an appendix extension unless you add a dedicated `PDBch` block

## Paper outline

### 1. Introduction

- Protein function benchmarks often entangle dataset construction, split protocol, model choice, and evaluation settings.
- Reported gains are hard to interpret when those axes move together.
- ProFuSE is an executable framework that factorizes the full protein-function benchmarking pipeline.
- Main claim: ProFuSE enables controlled studies showing that benchmark conclusions change materially when only one pipeline component is changed.

### 2. Related Work

- CAFA and CAFA-style evaluation
- Sequence alignment baselines and neural protein-function predictors
- Existing model-specific repositories
- General benchmark tooling versus domain-specific executable evaluation frameworks

### 3. ProFuSE

#### 3.1 Pipeline decomposition

- Dataset download and curation
- Split creation
- Feature and embedding generation
- Baseline and neural training
- Benchmark-aware evaluation

#### 3.2 Isolation interfaces

- Data-level controls: benchmark source, evidence filtering, support threshold, split type
- Model-level controls: encoder, feature source, fusion, prediction head
- Evaluation-level controls: ontology version, IA file, novelty subsets, term slices

#### 3.3 Reproducibility surface

- Hydra configs
- Stable CLI entrypoints
- Saved predictions and metrics artifacts

### 4. Experimental questions

#### Q1. How much do conclusions depend on split protocol?

- Hold model fixed
- Change only `random`, `sequence_similarity`, and `temporal` splits

#### Q2. Can ProFuSE isolate model-component effects?

- Hold dataset and evaluator fixed
- Compare sequence-only, sequence-plus-PLM, and sequence-plus-GO-fusion models

#### Q3. How much do conclusions depend on the evaluator?

- Hold predictions fixed
- Change only the evaluation view: aggregate metrics, novelty subsets, term slices, and GO version

### 5. Experimental setup

- Primary dataset: `profuse-cafa5`
- Primary aspect: `BPO`
- Metrics: `Fmax`, `Smin`, `AUPR`
- Additional diagnostics: novelty subsets and term slices
- Seed: `42`
- Training budget: `50` epochs for final runs

### 6. Results

#### 6.1 Split sensitivity

- Same models across three split regimes
- Show absolute score drop and any model-ranking changes

#### 6.2 Model-component isolation

- Within-family comparison for sequence representation
- Within-family comparison for GO-aware fusion

#### 6.3 Evaluation sensitivity

- Aggregate metrics versus novelty-aware evaluation
- Aggregate metrics versus term-slice evaluation
- Same predictions under different GO versions

### 7. Discussion

- Protein-function benchmarks should be treated as full evaluation pipelines, not single numbers
- ProFuSE is useful because it turns hidden benchmark assumptions into explicit, runnable knobs

### 8. Limitations

- Current core study emphasizes sequence-first workflows
- Structure is supported but not the main empirical focus unless the appendix block is added
- Results are domain-specific to protein function prediction, though the evaluation lesson is broader

### 9. Reproducibility statement

- All experiments are executable via CLI/Hydra
- All predictions and result tables are saved as files
- Exact split and ontology choices are recorded in commands and config

## Main figures and tables

### Table 1. ProFuSE pipeline decomposition

Columns:

- pipeline stage
- controlled variable
- fixed artifact
- runnable interface

Rows:

- dataset creation
- split creation
- feature generation
- model training
- evaluation

Purpose:

- Establish the system contribution before showing results

### Figure 1. Split sensitivity on `profuse-cafa5`

Models:

- `mmseqs2`
- `deepgoplus`

Splits:

- `random`
- `sequence_similarity`
- `temporal`

Y-axis:

- `Fmax`

Optional second panel:

- `Smin`

Purpose:

- Support Q1 with the smallest credible study

### Table 2. Split sensitivity summary

Rows:

- split type

Columns:

- `mmseqs2 Fmax`
- `deepgoplus Fmax`
- `mmseqs2 AUPR`
- `deepgoplus AUPR`

Source files:

- `metrics_best.csv` under each result directory

### Table 3. Sequence representation ablation

Rows:

- `deepgoplus`
- `deepgoplus_w_esm1b`

Columns:

- `overall Fmax`
- `overall Smin`
- `lt_70 Fmax`
- `lt_40 Fmax`

Purpose:

- Isolate the effect of adding residue-level PLM features to the same basic model family

### Table 4. GO-fusion ablation

Rows:

- `esm_precomputed_preset`
- `po2go_precomputed`

Columns:

- `overall Fmax`
- `AUPR`
- `ic:0-5 Fmax`
- `ic:10-max Fmax`

Purpose:

- Isolate the effect of GO-aware crossmodal modeling relative to protein-embedding-only prediction

### Figure 2. Novelty subset performance

Models:

- `deepgoplus`
- `deepgoplus_w_esm1b`
- `po2go_precomputed`

Subsets:

- `< 0.95`
- `< 0.7`
- `< 0.5`
- `< 0.4`

Purpose:

- Show whether gains persist on increasingly novel proteins

### Figure 3. Term-slice heatmap

Slices:

- `ic:0-5`
- `ic:5-10`
- `ic:10-max`

Models:

- `esm_precomputed_preset`
- `po2go_precomputed`

Cell value:

- `Fmax` or `AUPR`

Purpose:

- Show that aggregate results hide meaningful term-difficulty differences

### Table 5. GO semantic drift without retraining

Rows:

- model

Columns:

- `GO 2020-06-01 Fmax`
- `GO 2024-11-03 Fmax`
- delta

Purpose:

- Support the E&D-specific claim that evaluation assumptions themselves change conclusions

## Outputs to collect

For every evaluated run, keep:

- prediction CSV
- `metrics_best.csv`
- `metrics_all.csv`
- `metrics_terms_best.csv` when term slices are used
- the exact command line

## Exact command blocks

## 0. Environment and data preparation

Run from the repo root.

```bash
export ROOT=$PWD
export ASPECT=BPO
export EPOCHS=50
export THRESHOLDS=0.4,0.5,0.7,0.95
export GO_OBO=$ROOT/data/benchmarks/cafa5/Train/go-basic.obo
```

```bash
pip install -e .
pip install -e ".[training,hf]"
```

```bash
profuse download-dataset --benchmark cafa5
```

```bash
python -m profuse.data_pipeline pipeline=cafa5
```

```bash
export SOURCE_DATASET_DIR=$ROOT/data/benchmarks/profuse-cafa5
export TEMPORAL_DATASET_ID=profuse-cafa5
export TEMPORAL_DATASET_DIR=$ROOT/data/benchmarks/$TEMPORAL_DATASET_ID
```

Create the non-temporal comparison splits:

```bash
export RANDOM_DATASET_ID=profuse-cafa5_random_42
export RANDOM_DATASET_DIR=$ROOT/data/benchmarks/$RANDOM_DATASET_ID

profuse create-split random \
  --dataset $SOURCE_DATASET_DIR \
  --seed 42 \
  --output $RANDOM_DATASET_DIR
```

```bash
export SEQSIM_DATASET_ID=profuse-cafa5_seqsim_40_50_70_95
export SEQSIM_DATASET_DIR=$ROOT/data/benchmarks/$SEQSIM_DATASET_ID

profuse create-split sequence_similarity \
  --dataset $SOURCE_DATASET_DIR \
  --thresholds $THRESHOLDS \
  --seed 42 \
  --output $SEQSIM_DATASET_DIR
```

Note:

- The paper should use a true random split here, not `--preserve-test`, because Q1 is about changing the test protocol itself.

## 1. Experiment block A: split sensitivity

This block produces Figure 1 and Table 2.

For each split, set:

```bash
export EXPERIMENT_DATASET_ID=$RANDOM_DATASET_ID
export EXPERIMENT_DATASET_DIR=$RANDOM_DATASET_DIR
```

or:

```bash
export EXPERIMENT_DATASET_ID=$SEQSIM_DATASET_ID
export EXPERIMENT_DATASET_DIR=$SEQSIM_DATASET_DIR
```

or:

```bash
export EXPERIMENT_DATASET_ID=$TEMPORAL_DATASET_ID
export EXPERIMENT_DATASET_DIR=$TEMPORAL_DATASET_DIR
```

### A1. `mmseqs2` baseline

```bash
export RUN=mmseqs2_${EXPERIMENT_DATASET_ID}_${ASPECT,,}
export PRED_DIR=$ROOT/predictions/$EXPERIMENT_DATASET_ID/$RUN/test
export PRED_CSV=$PRED_DIR/predictions_${ASPECT}_mmseqs2.csv
```

```bash
python -m profuse.baseline \
  mode=train_eval \
  baseline=default \
  baseline.baseline_type=mmseqs2 \
  dataset.source=$EXPERIMENT_DATASET_DIR \
  dataset.format=null \
  dataset.dataset_name=$EXPERIMENT_DATASET_ID \
  dataset.download_if_missing=false \
  dataset.go_obo_path=$GO_OBO \
  dataset.aspect=$ASPECT \
  exp_name=$RUN \
  output_dir=$PRED_DIR \
  baseline.work_dir=$ROOT/models/$EXPERIMENT_DATASET_ID/$ASPECT/$RUN \
  baseline.push_to_hub=false
```

```bash
profuse benchmark run \
  $EXPERIMENT_DATASET_DIR \
  $PRED_CSV \
  --split test \
  --go-obo $GO_OBO \
  --save-dir $ROOT/results/$EXPERIMENT_DATASET_ID/$RUN/${ASPECT,,}/overall
```

### A2. `deepgoplus`

```bash
export RUN=deepgoplus_${EXPERIMENT_DATASET_ID}_${ASPECT,,}
```

```bash
python -m profuse.train \
  model=deepgoplus \
  dataset=profuse-cafa5 \
  dataset.source=$EXPERIMENT_DATASET_DIR \
  dataset.format=null \
  dataset.dataset_name=$EXPERIMENT_DATASET_ID \
  dataset.download_if_missing=false \
  dataset.go_obo_path=$GO_OBO \
  dataset.aspect=$ASPECT \
  dataset.num_classes=null \
  model.aspect=$ASPECT \
  trainer.max_epochs=$EPOCHS \
  exp_name=$RUN \
  test=false
```

```bash
python -m profuse.inference \
  inference.model_dir=$ROOT/models/$EXPERIMENT_DATASET_ID/$ASPECT/$RUN \
  inference.model_filename=checkpoints/best_model.ckpt \
  inference.source=dataset \
  inference.split=test \
  inference.output_csv=$ROOT/predictions/$EXPERIMENT_DATASET_ID/$RUN/test/predictions_${ASPECT}_${RUN}.csv
```

```bash
profuse benchmark run \
  $EXPERIMENT_DATASET_DIR \
  $ROOT/predictions/$EXPERIMENT_DATASET_ID/$RUN/test/predictions_${ASPECT}_${RUN}.csv \
  --split test \
  --go-obo $GO_OBO \
  --save-dir $ROOT/results/$EXPERIMENT_DATASET_ID/$RUN/${ASPECT,,}/overall
```

## 2. Experiment block B: model-component isolation on the hardest split

Use the sequence-similarity split as the primary fixed setting.

```bash
export EXPERIMENT_DATASET_ID=$SEQSIM_DATASET_ID
export EXPERIMENT_DATASET_DIR=$SEQSIM_DATASET_DIR
```

### B1. Sequence representation ablation: `deepgoplus` vs `deepgoplus_w_esm1b`

Create residue-level ESM1b embeddings once:

```bash
export RES_EMBED_DIR=$ROOT/data/embeddings/profuse-cafa5-esm1b-residue-all
```

```bash
python -m profuse.embed_protein \
  dataset=profuse-cafa5 \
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

Train `deepgoplus_w_esm1b`:

```bash
export RUN=deepgoplus_w_esm1b_${EXPERIMENT_DATASET_ID}_${ASPECT,,}
```

```bash
python -m profuse.train \
  model=deepgoplus_w_esm1b \
  dataset=profuse-cafa5 \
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
  trainer.max_epochs=$EPOCHS \
  exp_name=$RUN \
  test=false
```

```bash
python -m profuse.inference \
  inference.model_dir=$ROOT/models/$EXPERIMENT_DATASET_ID/$ASPECT/$RUN \
  inference.model_filename=checkpoints/best_model.ckpt \
  inference.source=dataset \
  inference.split=test \
  inference.output_csv=$ROOT/predictions/$EXPERIMENT_DATASET_ID/$RUN/test/predictions_${ASPECT}_${RUN}.csv
```

Overall evaluation:

```bash
export PRED_CSV=$ROOT/predictions/$EXPERIMENT_DATASET_ID/$RUN/test/predictions_${ASPECT}_${RUN}.csv

profuse benchmark run \
  $EXPERIMENT_DATASET_DIR \
  $PRED_CSV \
  --split test \
  --go-obo $GO_OBO \
  --save-dir $ROOT/results/$EXPERIMENT_DATASET_ID/$RUN/${ASPECT,,}/overall
```

Novelty subsets:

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
  --save-dir $ROOT/results/$EXPERIMENT_DATASET_ID/$RUN/${ASPECT,,}/lt_${SUBSET}
```

Repeat the same subset evaluation with `SUBSET=40` for Table 3.

### B2. GO-fusion ablation: `esm_precomputed_preset` vs `po2go_precomputed`

Create protein-level ESM1b embeddings once:

```bash
export PROT_EMBED_DIR=$ROOT/data/embeddings/profuse-cafa5-esm1b-all
```

```bash
python -m profuse.embed_protein \
  dataset=profuse-cafa5 \
  encoder=esm1b \
  pooling=mean \
  embedding.level=protein \
  embedding.output_dir=$PROT_EMBED_DIR \
  embedding.model_name=ESM-1b \
  embedding.embedding_dim=1280 \
  embedding.write_shards=true \
  embedding.write_manifest=true \
  embedding.write_index=true \
  embedding.write_parquet=true
```

Train `esm_precomputed_preset`:

```bash
export RUN=esm1b_mlp_preset_${EXPERIMENT_DATASET_ID}_${ASPECT,,}
```

```bash
python -m profuse.train \
  model=esm_precomputed_preset \
  dataset=profuse-cafa5 \
  dataset.source=$EXPERIMENT_DATASET_DIR \
  dataset.format=null \
  dataset.dataset_name=$EXPERIMENT_DATASET_ID \
  dataset.download_if_missing=false \
  dataset.go_obo_path=$GO_OBO \
  dataset.aspect=$ASPECT \
  model.aspect=$ASPECT \
  model.featuriser.precomputed_cfg.manifest_path=$PROT_EMBED_DIR/manifest.json \
  model.featuriser.precomputed_cfg.cache_dir=$PROT_EMBED_DIR \
  model.featuriser.precomputed_cfg.local_dir=$PROT_EMBED_DIR \
  trainer.max_epochs=$EPOCHS \
  exp_name=$RUN \
  test=false
```

```bash
python -m profuse.inference \
  inference.model_dir=$ROOT/models/$EXPERIMENT_DATASET_ID/$ASPECT/$RUN \
  inference.model_filename=checkpoints/best_model.ckpt \
  inference.source=dataset \
  inference.split=test \
  inference.output_csv=$ROOT/predictions/$EXPERIMENT_DATASET_ID/$RUN/test/predictions_${ASPECT}_${RUN}.csv
```

Train `po2go_precomputed`:

```bash
export RUN=po2go_precomputed_${EXPERIMENT_DATASET_ID}_${ASPECT,,}
```

```bash
python -m profuse.train \
  model=po2go_precomputed \
  dataset=profuse-cafa5 \
  dataset.source=$EXPERIMENT_DATASET_DIR \
  dataset.format=null \
  dataset.dataset_name=$EXPERIMENT_DATASET_ID \
  dataset.download_if_missing=false \
  dataset.go_obo_path=$GO_OBO \
  dataset.aspect=$ASPECT \
  dataset.num_classes=null \
  model.aspect=$ASPECT \
  model.featuriser.cfg.precomputed_cfg.manifest_path=$PROT_EMBED_DIR/manifest.json \
  model.featuriser.cfg.precomputed_cfg.cache_dir=$PROT_EMBED_DIR \
  model.featuriser.cfg.precomputed_cfg.local_dir=$PROT_EMBED_DIR \
  trainer.max_epochs=$EPOCHS \
  exp_name=$RUN \
  test=false
```

```bash
python -m profuse.inference \
  inference.model_dir=$ROOT/models/$EXPERIMENT_DATASET_ID/$ASPECT/$RUN \
  inference.model_filename=checkpoints/best_model.ckpt \
  inference.source=dataset \
  inference.split=test \
  inference.output_csv=$ROOT/predictions/$EXPERIMENT_DATASET_ID/$RUN/test/predictions_${ASPECT}_${RUN}.csv
```

Evaluate both runs overall:

```bash
export PRED_CSV=$ROOT/predictions/$EXPERIMENT_DATASET_ID/$RUN/test/predictions_${ASPECT}_${RUN}.csv

profuse benchmark run \
  $EXPERIMENT_DATASET_DIR \
  $PRED_CSV \
  --split test \
  --go-obo $GO_OBO \
  --save-dir $ROOT/results/$EXPERIMENT_DATASET_ID/$RUN/${ASPECT,,}/overall
```

Term-slice evaluation for Figure 3 and Table 4:

```bash
profuse benchmark run \
  $EXPERIMENT_DATASET_DIR \
  $PRED_CSV \
  --split test \
  --go-obo $GO_OBO \
  --term-filters "ic:0-5;ic:5-10;ic:10-max" \
  --save-dir $ROOT/results/$EXPERIMENT_DATASET_ID/$RUN/${ASPECT,,}/information_content
```

## 3. Experiment block C: evaluation sensitivity with fixed predictions

This block produces Figure 2, Figure 3, and Table 5.

Use the prediction files already produced in block B.

### C1. Novelty-subset evaluation

Use any fixed prediction CSV, then run:

```bash
export RUN=po2go_precomputed_${EXPERIMENT_DATASET_ID}_${ASPECT,,}
export PRED_CSV=$ROOT/predictions/$EXPERIMENT_DATASET_ID/$RUN/test/predictions_${ASPECT}_${RUN}.csv
```

For each threshold in `95`, `70`, `50`, `40`:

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
  --save-dir $ROOT/results/$EXPERIMENT_DATASET_ID/$RUN/${ASPECT,,}/lt_${SUBSET}
```

### C2. Term-slice evaluation

```bash
profuse benchmark run \
  $EXPERIMENT_DATASET_DIR \
  $PRED_CSV \
  --split test \
  --go-obo $GO_OBO \
  --term-filters "ic:0-5;ic:5-10;ic:10-max" \
  --save-dir $ROOT/results/$EXPERIMENT_DATASET_ID/$RUN/${ASPECT,,}/information_content
```

### C3. GO semantic drift without retraining

Use a prediction file generated on the default temporal split, not on the sequence-similarity split.
The simplest choice is to reuse a temporal run from block A:

```bash
export EXPERIMENT_DATASET_ID=$TEMPORAL_DATASET_ID
export EXPERIMENT_DATASET_DIR=$TEMPORAL_DATASET_DIR
export RUN=deepgoplus_${EXPERIMENT_DATASET_ID}_${ASPECT,,}
export PRED_CSV=$ROOT/predictions/$EXPERIMENT_DATASET_ID/$RUN/test/predictions_${ASPECT}_${RUN}.csv
```

Older GO snapshot:

```bash
profuse benchmark run \
  $TEMPORAL_DATASET_DIR \
  $PRED_CSV \
  --split test \
  --go-obo-version 2020-06-01 \
  --save-dir $ROOT/results/semantic_drift/$RUN/$ASPECT/go_2020_06_01
```

Newer GO snapshot:

```bash
profuse benchmark run \
  $TEMPORAL_DATASET_DIR \
  $PRED_CSV \
  --split test \
  --go-obo-version 2024-11-03 \
  --save-dir $ROOT/results/semantic_drift/$RUN/$ASPECT/go_2024_11_03
```

## 4. Optional appendix block: structural support

Only include this if you want to explicitly headline sequence-versus-structure coverage in the title or abstract.

- Benchmark: `PDBch`
- Model family: `deepfri` or `deepfri_esm`
- Role: appendix validation that ProFuSE extends beyond sequence-only evaluation

## What not to do

- Do not run every model family on every benchmark
- Do not make the paper a model zoo
- Do not center the paper on raw leaderboard performance
- Do not claim full structure coverage in the main contribution unless you include the appendix block

## Suggested artifact appendix

- one page listing every command
- directory structure for predictions and results
- exact metric files used to assemble each table and figure
