# NeurIPS 2026 Evaluations & Datasets Outline for ProFuSE

## Ambitious version

This file is a larger-scope companion to:

- [neurips_2026_eval_datasets_outline.md](./neurips_2026_eval_datasets_outline.md)

Keep the existing outline as the lower-risk plan. Use this one if you want the paper to make a broader claim:

**ProFuSE is not just a benchmark runner; it is an executable framework for stress-testing how protein-function conclusions change across dataset construction, split protocol, representation choice, label space, structure availability, and evaluation semantics.**

## Working title

**ProFuSE: Executable Benchmark Decomposition for Protein Function Prediction**

Alternative title:

**Benchmarking the Benchmark in Protein Function Prediction with ProFuSE**

## Central thesis

Protein-function prediction performance is not a single-model property. It is an emergent property of a pipeline spanning data curation, split construction, feature generation, model composition, label-space definition, and evaluator settings. ProFuSE exposes each of those layers as executable controls and makes their effects measurable in one framework.

## What is more ambitious here

Compared with the concise outline, this plan:

- uses three benchmark families instead of one
- includes a label-space sensitivity section
- includes a structure-native section in the main paper, not just the appendix
- includes both representation and GO-fusion isolation
- includes semantic drift as a first-class results section
- includes a higher-capacity confirmation run

## Recommended paper framing

This should still be written as an `evaluation framework` paper, not a `new SOTA model` paper.

The paper’s empirical goal is:

1. show that many benchmark conclusions move when hidden pipeline assumptions change
2. show that ProFuSE makes those changes controlled and auditable
3. show that the same framework spans sequence, sequence-plus-PLM, GO-aware fusion, and structure-aware pipelines

## Paper outline

### 1. Introduction

- Protein-function prediction papers often compare end-to-end methods under partially incompatible benchmark pipelines.
- Small changes in split design, ontology version, term support, or evaluator granularity can change apparent conclusions.
- Existing repositories usually expose one method or one benchmark, not a controlled decomposition of the whole pipeline.
- ProFuSE is an executable framework that isolates data, split, feature, model, and evaluator choices in a unified protein-function benchmark stack.

### 2. Background and problem statement

#### 2.1 Why protein-function benchmarks are fragile

- temporal leakage
- homology leakage
- label-space instability
- ontology evolution
- aggregate metrics that hide term- and novelty-level behavior

#### 2.2 What existing workflows do not isolate cleanly

- dataset construction and filtering
- split creation
- sequence versus structure features
- GO-aware fusion
- evaluation views

### 3. ProFuSE

#### 3.1 Pipeline architecture

- dataset download and curation
- split creation
- embedding generation
- baseline and neural training
- benchmark-aware evaluation

#### 3.2 Isolation surface

- data controls
- split controls
- representation controls
- label-space controls
- evaluator controls

#### 3.3 Reproducibility model

- config composition
- saved artifacts
- exact CLI/Hydra commands

### 4. Experimental program

#### 4.1 Protocol sensitivity across benchmark regimes

- `cafa3_terms_gt_50_random_tv`
- `cafa3_terms_gt_50_seqsim_s40_tv`
- `profuse-cafa5`

Question:

- how much do rankings and absolute scores move when the protocol changes?

#### 4.2 Model-component isolation under a fixed benchmark

Fixed benchmark:

- `cafa3_terms_gt_50_seqsim_s40_tv`

Models:

- `deepgoplus`
- `deepgoplus_w_esm1b`
- `esm_precomputed_preset`
- `po2go_precomputed`

Question:

- what do sequence CNN, residue PLM augmentation, pooled PLM embeddings, and GO-aware fusion each contribute when everything else is fixed?

#### 4.3 Label-space sensitivity

Benchmarks:

- `cafa3_terms_gt_10_random_tv`
- `cafa3_terms_gt_50_random_tv`

Question:

- how much of model behavior is really sensitivity to the retained term set and support floor?

#### 4.4 Structure-native generalization

Benchmark:

- `pdbch_structsim_40_50_70_95`

Models:

- `deepfri`
- `deepfri_esm`

Question:

- does ProFuSE still support the same evaluation logic when the core signal is structural rather than sequence-only?

#### 4.5 Evaluation sensitivity and semantic drift

Fixed predictions:

- reuse prediction files from the preceding sections

Views:

- overall metrics
- novelty subsets
- term slices
- GO-version re-evaluation

Question:

- how often do evaluator choices change the scientific conclusion without any retraining?

### 5. Results

#### 5.1 Split protocol changes both absolute performance and rankings

#### 5.2 Component-isolated gains are uneven across novelty regimes

#### 5.3 Label-space definition materially changes the problem itself

#### 5.4 Structural benchmarks reveal different failure modes

#### 5.5 Evaluator settings can reverse or flatten apparent gains

### 6. Discussion

- Benchmarks should be treated as executable scientific objects.
- Protein-function evaluation should report protocol sensitivity, not just a single leaderboard row.
- ProFuSE can serve as an auditing layer for future model papers.

### 7. Limitations

- compute cost rises quickly for the full matrix
- structure experiments depend on external structural assets and Foldseek
- the framework broadens the analysis surface, but does not eliminate biological uncertainty

### 8. Reproducibility and artifact statement

- exact commands
- versioned ontology and IA inputs
- saved predictions
- saved metric tables

## Main figures and tables

### Figure 1. ProFuSE decomposition map

Panels:

- pipeline schematic
- isolation axes: data, split, features, model, evaluation

Purpose:

- make the systems contribution explicit before the empirical sections

### Table 1. Experimental matrix

Columns:

- benchmark
- split protocol
- label space
- modality
- models
- evaluation views

Purpose:

- communicate the scope of the study compactly

### Figure 2. Protocol sensitivity across benchmark regimes

Rows:

- `mmseqs2`
- `deepgoplus`

Columns:

- `cafa3_terms_gt_50_random_tv`
- `cafa3_terms_gt_50_seqsim_s40_tv`
- `profuse-cafa5`

Metric:

- `Fmax`

Purpose:

- show that benchmark protocol is itself a strong experimental variable

### Table 2. Ranking instability across split protocols

Rows:

- benchmark/split condition

Columns:

- model rank order by `Fmax`
- model rank order by `AUPR`

Purpose:

- make the E&D claim concrete: “best model” is protocol-dependent

### Figure 3. Component-isolation results on fixed sequence-similarity benchmark

Models:

- `deepgoplus`
- `deepgoplus_w_esm1b`
- `esm_precomputed_preset`
- `po2go_precomputed`

Panels:

- overall `Fmax`
- novelty subset `lt_70`
- novelty subset `lt_40`

Purpose:

- isolate representation and GO-fusion effects under a fixed benchmark

### Table 3. Label-space sensitivity

Rows:

- `esm_precomputed_preset`
- `po2go_precomputed`

Columns:

- `gt10 Fmax`
- `gt50 Fmax`
- delta
- `gt10 AUPR`
- `gt50 AUPR`

Purpose:

- show that retained term support meaningfully changes the task

### Figure 4. Structural novelty degradation curves

Models:

- `deepfri`
- `deepfri_esm`

Thresholds:

- `< 0.95`
- `< 0.7`
- `< 0.5`
- `< 0.4`

Purpose:

- bring structure into the main empirical narrative

### Figure 5. Evaluator-sensitivity heatmap

Rows:

- models

Columns:

- overall
- `ic:0-5`
- `ic:5-10`
- `ic:10-max`
- `frequency:0-10`
- `frequency:10-100`
- `frequency:100-max`

Cell:

- `Fmax` or normalized delta from overall

Purpose:

- show that aggregate metrics hide where models actually differ

### Table 4. GO semantic drift without retraining

Rows:

- selected models from temporal benchmark

Columns:

- `GO 2020-06-01 Fmax`
- `GO 2024-11-03 Fmax`
- delta

Purpose:

- demonstrate evaluator and ontology drift as first-class benchmark variables

### Table A1. Run budget

Columns:

- experiment block
- number of train runs
- number of inference passes
- number of benchmark evaluations

Purpose:

- make the compute budget explicit and credible

## Core empirical claims

If the paper works, it should support these claims:

1. benchmark protocol changes can be as important as architecture changes
2. model improvements are not uniform across novelty or term-difficulty regimes
3. label-space pruning changes both absolute performance and relative rankings
4. sequence-only conclusions do not transfer cleanly to structure-native settings
5. re-evaluation under different ontology snapshots can change conclusions without retraining

## Recommended run strategy

Use this paper in three tiers.

### Tier 1. Must-have runs

- protocol sensitivity
- fixed-benchmark component isolation
- evaluator sensitivity on fixed predictions

### Tier 2. Strong paper runs

- label-space sensitivity
- structure-native section

### Tier 3. Nice-to-have confirmation

- `interlabelgo_preset` as a high-capacity sequence confirmation line

## Outputs to preserve

For every evaluated run:

- prediction CSV
- `metrics_best.csv`
- `metrics_all.csv`
- `metrics_terms_best.csv` for slice runs
- exact command line
- ontology and IA path/version

## Exact command blocks

## 0. Global setup

Run from the repo root.

```bash
export ROOT=$PWD
export EPOCHS=50
```

Use `BPO` as the main paper aspect, then rerun key tables for `MFO`.

```bash
export ASPECT=BPO
```

```bash
pip install -e .
pip install -e ".[training,hf]"
```

## 1. Data preparation

Download the benchmark families:

```bash
profuse download-dataset --benchmark cafa3
profuse download-dataset --benchmark cafa5
profuse download-dataset --benchmark pdbch
```

Build the processed temporal benchmark:

```bash
python -m profuse.data_pipeline pipeline=cafa5
```

Useful roots:

```bash
export CAFA3_DIR=$ROOT/data/benchmarks/cafa3
export PROT_CAFA5_DIR=$ROOT/data/benchmarks/profuse-cafa5
export PDBCH_DIR=$ROOT/data/benchmarks/PDBch
```

## 2. Label-space variants on CAFA3

Create the support-threshold variants:

```bash
profuse create-dataset \
  --benchmark cafa3 \
  --name cafa3_terms_gt_10 \
  --support-threshold 10 \
  --test-targets annotated \
  --output-dir $ROOT/data \
  --output-format hdf5
```

```bash
profuse create-dataset \
  --benchmark cafa3 \
  --name cafa3_terms_gt_50 \
  --support-threshold 50 \
  --test-targets annotated \
  --output-dir $ROOT/data \
  --output-format hdf5
```

Paths:

```bash
export CAFA3_GT10_DIR=$ROOT/data/benchmarks/cafa3_terms_gt_10
export CAFA3_GT50_DIR=$ROOT/data/benchmarks/cafa3_terms_gt_50
```

Create preserved-test train/val variants for the main CAFA3 support-threshold benchmark:

```bash
export BENCHMARK_ID=cafa3_terms_gt_50_random_tv
export BENCHMARK_DIR=$ROOT/data/benchmarks/$BENCHMARK_ID

profuse create-split random \
  --dataset $CAFA3_GT50_DIR \
  --preserve-test \
  --seed 42 \
  --output $BENCHMARK_DIR
```

```bash
export BENCHMARK_ID=cafa3_terms_gt_50_seqsim_s40_tv
export BENCHMARK_DIR=$ROOT/data/benchmarks/$BENCHMARK_ID

profuse create-split sequence_similarity \
  --dataset $CAFA3_GT50_DIR \
  --preserve-test \
  --thresholds 0.4 \
  --seed 42 \
  --output $BENCHMARK_DIR
```

Create the random preserved-test variants for label-space sensitivity:

```bash
export BENCHMARK_ID=cafa3_terms_gt_10_random_tv
export BENCHMARK_DIR=$ROOT/data/benchmarks/$BENCHMARK_ID

profuse create-split random \
  --dataset $CAFA3_GT10_DIR \
  --preserve-test \
  --seed 42 \
  --output $BENCHMARK_DIR
```

```bash
export BENCHMARK_ID=cafa3_terms_gt_50_random_tv
export BENCHMARK_DIR=$ROOT/data/benchmarks/$BENCHMARK_ID

profuse create-split random \
  --dataset $CAFA3_GT50_DIR \
  --preserve-test \
  --seed 42 \
  --output $BENCHMARK_DIR
```

## 3. Additional split benchmarks

Create the full sequence-similarity benchmark on `profuse-cafa5`:

```bash
export THRESHOLDS=0.4,0.5,0.7,0.95
export CAFA5_SEQSIM_ID=profuse-cafa5_seqsim_40_50_70_95
export CAFA5_SEQSIM_DIR=$ROOT/data/benchmarks/$CAFA5_SEQSIM_ID

profuse create-split sequence_similarity \
  --dataset $PROT_CAFA5_DIR \
  --thresholds $THRESHOLDS \
  --seed 42 \
  --output $CAFA5_SEQSIM_DIR
```

Create the structure-native benchmark:

```bash
export PDBCH_STRUCTSIM_ID=pdbch_structsim_40_50_70_95
export PDBCH_STRUCTSIM_DIR=$ROOT/data/benchmarks/$PDBCH_STRUCTSIM_ID
export PDBCH_STRUCTURES_DIR=$PDBCH_DIR/pdb

profuse create-split structural_similarity \
  --dataset $PDBCH_DIR \
  --structures-dir $PDBCH_STRUCTURES_DIR \
  --thresholds $THRESHOLDS \
  --seed 42 \
  --output $PDBCH_STRUCTSIM_DIR
```

## 4. Embedding preparation

Protein-level ESM1b embeddings for CAFA3:

```bash
export CAFA3_PROT_EMBED_DIR=$ROOT/data/embeddings/cafa3-esm1b-all

python -m profuse.embed_protein \
  dataset=cafa3 \
  encoder=esm1b \
  pooling=mean \
  embedding.level=protein \
  embedding.output_dir=$CAFA3_PROT_EMBED_DIR \
  embedding.model_name=ESM-1b \
  embedding.embedding_dim=1280 \
  embedding.write_shards=true \
  embedding.write_manifest=true \
  embedding.write_index=true \
  embedding.write_parquet=false
```

Residue-level ESM1b embeddings for CAFA3:

```bash
export CAFA3_RES_EMBED_DIR=$ROOT/data/embeddings/cafa3-esm1b-residue-all

python -m profuse.embed_protein \
  dataset=cafa3 \
  encoder=esm1b \
  pooling=none \
  embedding.level=residue \
  embedding.output_dir=$CAFA3_RES_EMBED_DIR \
  embedding.model_name=ESM-1b \
  embedding.embedding_dim=1280 \
  embedding.write_shards=true \
  embedding.write_manifest=true \
  embedding.write_index=true \
  embedding.write_parquet=true
```

Residue-level ESM1b embeddings for PDBch:

```bash
export PDBCH_RES_EMBED_DIR=$ROOT/data/embeddings/pdbch-esm1b-residue-all

python -m profuse.embed_protein \
  dataset.dataset_name=pdbch \
  dataset.format=pdb \
  dataset.source=$PDBCH_DIR \
  dataset.dataset_type=structure \
  dataset.structure_raw_dir=$PDBCH_DIR/pdb \
  dataset.structure_processed_dir=$PDBCH_DIR/pdb/processed \
  dataset.structure_build_if_missing=true \
  encoder=esm1b \
  pooling=none \
  embedding.level=residue \
  embedding.output_dir=$PDBCH_RES_EMBED_DIR \
  embedding.model_name=ESM-1b \
  embedding.embedding_dim=1280 \
  embedding.write_shards=true \
  embedding.write_manifest=true \
  embedding.write_index=true \
  embedding.write_parquet=false
```

Protein-level ESM1b embeddings for `profuse-cafa5`:

```bash
export CAFA5_PROT_EMBED_DIR=$ROOT/data/embeddings/profuse-cafa5-esm1b-all

python -m profuse.embed_protein \
  dataset=profuse-cafa5 \
  encoder=esm1b \
  pooling=mean \
  embedding.level=protein \
  embedding.output_dir=$CAFA5_PROT_EMBED_DIR \
  embedding.model_name=ESM-1b \
  embedding.embedding_dim=1280 \
  embedding.write_shards=true \
  embedding.write_manifest=true \
  embedding.write_index=true \
  embedding.write_parquet=true
```

## 5. Experiment block A: protocol sensitivity

Purpose:

- Figure 2
- Table 2

Use three benchmark regimes:

- `cafa3_terms_gt_50_random_tv`
- `cafa3_terms_gt_50_seqsim_s40_tv`
- `profuse-cafa5`

For CAFA3 random:

```bash
export EXPERIMENT_DATASET_ID=cafa3_terms_gt_50_random_tv
export EXPERIMENT_DATASET_DIR=$ROOT/data/benchmarks/$EXPERIMENT_DATASET_ID
export GO_OBO=$CAFA3_GT50_DIR/go.obo
export DATASET_CFG=cafa3
```

For CAFA3 sequence-similarity:

```bash
export EXPERIMENT_DATASET_ID=cafa3_terms_gt_50_seqsim_s40_tv
export EXPERIMENT_DATASET_DIR=$ROOT/data/benchmarks/$EXPERIMENT_DATASET_ID
export GO_OBO=$CAFA3_GT50_DIR/go.obo
export DATASET_CFG=cafa3
```

For temporal:

```bash
export EXPERIMENT_DATASET_ID=profuse-cafa5
export EXPERIMENT_DATASET_DIR=$ROOT/data/benchmarks/$EXPERIMENT_DATASET_ID
export GO_OBO=$ROOT/data/benchmarks/cafa5/Train/go-basic.obo
export DATASET_CFG=profuse-cafa5
```

### A1. `mmseqs2`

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
  dataset=$DATASET_CFG \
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

## 6. Experiment block B: fixed-benchmark component isolation

Purpose:

- Figure 3

Fixed benchmark:

```bash
export EXPERIMENT_DATASET_ID=cafa3_terms_gt_50_seqsim_s40_tv
export EXPERIMENT_DATASET_DIR=$ROOT/data/benchmarks/$EXPERIMENT_DATASET_ID
export GO_OBO=$CAFA3_GT50_DIR/go.obo
```

### B1. `deepgoplus`

```bash
export RUN=deepgoplus_${EXPERIMENT_DATASET_ID}_${ASPECT,,}

python -m profuse.train \
  model=deepgoplus \
  dataset=cafa3 \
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

### B2. `deepgoplus_w_esm1b`

```bash
export RUN=deepgoplus_w_esm1b_${EXPERIMENT_DATASET_ID}_${ASPECT,,}

python -m profuse.train \
  model=deepgoplus_w_esm1b \
  dataset=cafa3 \
  dataset.source=$EXPERIMENT_DATASET_DIR \
  dataset.format=null \
  dataset.dataset_name=$EXPERIMENT_DATASET_ID \
  dataset.download_if_missing=false \
  dataset.go_obo_path=$GO_OBO \
  dataset.aspect=$ASPECT \
  dataset.num_classes=null \
  model.aspect=$ASPECT \
  model.featuriser.cfg.precomputed_cfg.manifest_path=$CAFA3_RES_EMBED_DIR/manifest.json \
  model.featuriser.cfg.precomputed_cfg.cache_dir=$CAFA3_RES_EMBED_DIR \
  model.featuriser.cfg.precomputed_cfg.local_dir=$CAFA3_RES_EMBED_DIR \
  trainer.max_epochs=$EPOCHS \
  exp_name=$RUN \
  test=false
```

### B3. `esm_precomputed_preset`

```bash
export RUN=esm1b_mlp_preset_${EXPERIMENT_DATASET_ID}_${ASPECT,,}

python -m profuse.train \
  model=esm_precomputed_preset \
  dataset=cafa3 \
  dataset.source=$EXPERIMENT_DATASET_DIR \
  dataset.format=null \
  dataset.dataset_name=$EXPERIMENT_DATASET_ID \
  dataset.download_if_missing=false \
  dataset.go_obo_path=$GO_OBO \
  dataset.aspect=$ASPECT \
  model.aspect=$ASPECT \
  model.featuriser.precomputed_cfg.manifest_path=$CAFA3_PROT_EMBED_DIR/manifest.json \
  model.featuriser.precomputed_cfg.cache_dir=$CAFA3_PROT_EMBED_DIR \
  model.featuriser.precomputed_cfg.local_dir=$CAFA3_PROT_EMBED_DIR \
  trainer.max_epochs=$EPOCHS \
  exp_name=$RUN \
  test=false
```

### B4. `po2go_precomputed`

```bash
export RUN=po2go_precomputed_${EXPERIMENT_DATASET_ID}_${ASPECT,,}

python -m profuse.train \
  model=po2go_precomputed \
  dataset=cafa3 \
  dataset.source=$EXPERIMENT_DATASET_DIR \
  dataset.format=null \
  dataset.dataset_name=$EXPERIMENT_DATASET_ID \
  dataset.download_if_missing=false \
  dataset.go_obo_path=$GO_OBO \
  dataset.aspect=$ASPECT \
  dataset.num_classes=null \
  model.aspect=$ASPECT \
  model.featuriser.cfg.precomputed_cfg.manifest_path=$CAFA3_PROT_EMBED_DIR/manifest.json \
  model.featuriser.cfg.precomputed_cfg.cache_dir=$CAFA3_PROT_EMBED_DIR \
  model.featuriser.cfg.precomputed_cfg.local_dir=$CAFA3_PROT_EMBED_DIR \
  trainer.max_epochs=$EPOCHS \
  exp_name=$RUN \
  test=false
```

Inference pattern for each of the four runs:

```bash
python -m profuse.inference \
  inference.model_dir=$ROOT/models/$EXPERIMENT_DATASET_ID/$ASPECT/$RUN \
  inference.model_filename=checkpoints/best_model.ckpt \
  inference.source=dataset \
  inference.split=test \
  inference.output_csv=$ROOT/predictions/$EXPERIMENT_DATASET_ID/$RUN/test/predictions_${ASPECT}_${RUN}.csv
```

Overall evaluation pattern:

```bash
export PRED_CSV=$ROOT/predictions/$EXPERIMENT_DATASET_ID/$RUN/test/predictions_${ASPECT}_${RUN}.csv

profuse benchmark run \
  $EXPERIMENT_DATASET_DIR \
  $PRED_CSV \
  --split test \
  --go-obo $GO_OBO \
  --save-dir $ROOT/results/$EXPERIMENT_DATASET_ID/$RUN/${ASPECT,,}/overall
```

Novelty subset evaluation for `lt_70` and `lt_40`:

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

## 7. Experiment block C: label-space sensitivity

Purpose:

- Table 3

Run the same model on:

- `cafa3_terms_gt_10_random_tv`
- `cafa3_terms_gt_50_random_tv`

### C1. `esm_precomputed_preset` on `gt10`

```bash
export EXPERIMENT_DATASET_ID=cafa3_terms_gt_10_random_tv
export EXPERIMENT_DATASET_DIR=$ROOT/data/benchmarks/$EXPERIMENT_DATASET_ID
export GO_OBO=$CAFA3_GT10_DIR/go.obo
export RUN=esm1b_mlp_preset_${EXPERIMENT_DATASET_ID}_${ASPECT,,}

python -m profuse.train \
  model=esm_precomputed_preset \
  dataset=cafa3 \
  dataset.source=$EXPERIMENT_DATASET_DIR \
  dataset.format=null \
  dataset.dataset_name=$EXPERIMENT_DATASET_ID \
  dataset.download_if_missing=false \
  dataset.go_obo_path=$GO_OBO \
  dataset.aspect=$ASPECT \
  model.aspect=$ASPECT \
  model.featuriser.precomputed_cfg.manifest_path=$CAFA3_PROT_EMBED_DIR/manifest.json \
  model.featuriser.precomputed_cfg.cache_dir=$CAFA3_PROT_EMBED_DIR \
  model.featuriser.precomputed_cfg.local_dir=$CAFA3_PROT_EMBED_DIR \
  trainer.max_epochs=$EPOCHS \
  exp_name=$RUN \
  test=false
```

### C2. `esm_precomputed_preset` on `gt50`

```bash
export EXPERIMENT_DATASET_ID=cafa3_terms_gt_50_random_tv
export EXPERIMENT_DATASET_DIR=$ROOT/data/benchmarks/$EXPERIMENT_DATASET_ID
export GO_OBO=$CAFA3_GT50_DIR/go.obo
export RUN=esm1b_mlp_preset_${EXPERIMENT_DATASET_ID}_${ASPECT,,}

python -m profuse.train \
  model=esm_precomputed_preset \
  dataset=cafa3 \
  dataset.source=$EXPERIMENT_DATASET_DIR \
  dataset.format=null \
  dataset.dataset_name=$EXPERIMENT_DATASET_ID \
  dataset.download_if_missing=false \
  dataset.go_obo_path=$GO_OBO \
  dataset.aspect=$ASPECT \
  model.aspect=$ASPECT \
  model.featuriser.precomputed_cfg.manifest_path=$CAFA3_PROT_EMBED_DIR/manifest.json \
  model.featuriser.precomputed_cfg.cache_dir=$CAFA3_PROT_EMBED_DIR \
  model.featuriser.precomputed_cfg.local_dir=$CAFA3_PROT_EMBED_DIR \
  trainer.max_epochs=$EPOCHS \
  exp_name=$RUN \
  test=false
```

Inference and evaluation pattern for both:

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

Optional stronger variant:

- repeat this block for `po2go_precomputed` to test whether label-space sensitivity is model-dependent

## 8. Experiment block D: structure-native generalization

Purpose:

- Figure 4

Fixed benchmark:

```bash
export EXPERIMENT_DATASET_ID=$PDBCH_STRUCTSIM_ID
export EXPERIMENT_DATASET_DIR=$PDBCH_STRUCTSIM_DIR
export GO_OBO=$PDBCH_DIR/go-basic.obo
```

### D1. `deepfri`

```bash
export RUN=deepfri_${EXPERIMENT_DATASET_ID}_${ASPECT,,}

python -m profuse.train \
  model=deepfri \
  dataset=pdb \
  dataset.source=$EXPERIMENT_DATASET_DIR \
  dataset.format=null \
  dataset.dataset_name=$EXPERIMENT_DATASET_ID \
  dataset.download_if_missing=false \
  dataset.go_obo_path=$GO_OBO \
  dataset.aspect=$ASPECT \
  dataset.num_classes=null \
  model.aspect=$ASPECT \
  trainer.max_epochs=100 \
  exp_name=$RUN \
  test=false
```

### D2. `deepfri_esm`

```bash
export RUN=deepfri_esm_${EXPERIMENT_DATASET_ID}_${ASPECT,,}

python -m profuse.train \
  model=deepfri_esm \
  dataset=pdb \
  dataset.source=$EXPERIMENT_DATASET_DIR \
  dataset.format=null \
  dataset.dataset_name=$EXPERIMENT_DATASET_ID \
  dataset.download_if_missing=false \
  dataset.go_obo_path=$GO_OBO \
  dataset.aspect=$ASPECT \
  dataset.num_classes=null \
  model.aspect=$ASPECT \
  model.featuriser.cfg.precomputed_cfg.manifest_path=$PDBCH_RES_EMBED_DIR/manifest.json \
  model.featuriser.cfg.precomputed_cfg.cache_dir=$PDBCH_RES_EMBED_DIR/cache \
  trainer.max_epochs=100 \
  exp_name=$RUN \
  test=false
```

Inference pattern:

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

Structural novelty subset evaluation:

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

Repeat with `SUBSET=40` for the degradation curve endpoints.

## 9. Experiment block E: evaluator sensitivity

Purpose:

- Figure 5
- Table 4

Use fixed prediction files from:

- block B for sequence-similarity sensitivity
- block D for structure-native sensitivity
- block A temporal runs for semantic drift

### E1. Information-content slices

```bash
profuse benchmark run \
  $EXPERIMENT_DATASET_DIR \
  $PRED_CSV \
  --split test \
  --go-obo $GO_OBO \
  --term-filters "ic:0-5;ic:5-10;ic:10-max" \
  --save-dir $ROOT/results/$EXPERIMENT_DATASET_ID/$RUN/${ASPECT,,}/information_content
```

### E2. Frequency slices

```bash
profuse benchmark run \
  $EXPERIMENT_DATASET_DIR \
  $PRED_CSV \
  --split test \
  --go-obo $GO_OBO \
  --term-filters "frequency:0-10;frequency:10-100;frequency:100-max" \
  --save-dir $ROOT/results/$EXPERIMENT_DATASET_ID/$RUN/${ASPECT,,}/term_frequency
```

### E3. Depth slices

```bash
profuse benchmark run \
  $EXPERIMENT_DATASET_DIR \
  $PRED_CSV \
  --split test \
  --go-obo $GO_OBO \
  --term-filters "depth:0-3;depth:4-7;depth:8-max" \
  --save-dir $ROOT/results/$EXPERIMENT_DATASET_ID/$RUN/${ASPECT,,}/ontology_depth
```

### E4. GO semantic drift without retraining

Use a temporal prediction file, for example:

```bash
export EXPERIMENT_DATASET_ID=profuse-cafa5
export EXPERIMENT_DATASET_DIR=$ROOT/data/benchmarks/$EXPERIMENT_DATASET_ID
export RUN=deepgoplus_${EXPERIMENT_DATASET_ID}_${ASPECT,,}
export PRED_CSV=$ROOT/predictions/$EXPERIMENT_DATASET_ID/$RUN/test/predictions_${ASPECT}_${RUN}.csv
```

Older GO snapshot:

```bash
profuse benchmark run \
  $EXPERIMENT_DATASET_DIR \
  $PRED_CSV \
  --split test \
  --go-obo-version 2020-06-01 \
  --save-dir $ROOT/results/semantic_drift/$RUN/$ASPECT/go_2020_06_01
```

Newer GO snapshot:

```bash
profuse benchmark run \
  $EXPERIMENT_DATASET_DIR \
  $PRED_CSV \
  --split test \
  --go-obo-version 2024-11-03 \
  --save-dir $ROOT/results/semantic_drift/$RUN/$ASPECT/go_2024_11_03
```

## 10. Optional block F: high-capacity confirmation with InterLabelGO

This block is optional but useful if reviewers ask whether the conclusions survive a stronger sequence model.

Fixed benchmark:

```bash
export DATASET_ID=cafa3_terms_gt_50
export DATASET_DIR=$ROOT/data/benchmarks/$DATASET_ID
export RUN=interlabelgo_${DATASET_ID}_${ASPECT,,}
```

```bash
python -m profuse.train \
  model=interlabelgo_preset \
  objective=interlabelgo_paper \
  objective.ia_file=$DATASET_DIR/IA.txt \
  dataset=cafa3 \
  dataset.source=$DATASET_DIR \
  dataset.format=null \
  dataset.dataset_name=$DATASET_ID \
  dataset.download_if_missing=false \
  dataset.go_obo_path=$DATASET_DIR/go.obo \
  dataset.aspect=$ASPECT \
  exp_name=$RUN \
  test=false
```

```bash
python -m profuse.inference \
  inference.model_dir=$ROOT/models/$DATASET_ID/$ASPECT/$RUN \
  inference.model_filename=checkpoints/best_model.ckpt \
  inference.source=dataset \
  inference.split=test \
  inference.output_csv=$ROOT/predictions/$DATASET_ID/$RUN/test/predictions_${ASPECT}_${RUN}.csv
```

```bash
profuse benchmark run \
  $DATASET_DIR \
  $ROOT/predictions/$DATASET_ID/$RUN/test/predictions_${ASPECT}_${RUN}.csv \
  --split test \
  --go-obo $DATASET_DIR/go.obo \
  --save-dir $ROOT/results/$DATASET_ID/$RUN/test/${ASPECT,,}
```

## Suggested paper flow

If you need to cut scope late, cut in this order:

1. remove block F
2. keep block D but move it to the appendix
3. keep only `BPO` in the main paper and move `MFO` to appendix
4. keep block E semantic drift even if some slice analyses are reduced

## What this version buys you

If completed well, this version supports a stronger claim than the concise outline:

**ProFuSE exposes benchmark design itself as a scientific variable, and this matters across sequence, structure, label-space definition, and ontology evolution.**
