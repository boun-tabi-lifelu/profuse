# Structure-Based Experiments

This note covers the structure-based PDBch experiments:

- `deepfri`
- `deepfri_esm`
- structure-based `FoldseekBaseline`

Use the shared conventions in [experiments_overview.md](experiments_overview.md)
first. The current training path is script-first: the model scripts delegate to
`experiments/scripts/run/train_and_benchmark_splits.sh`, which trains MFO, BPO,
and CCO and immediately benchmarks each prediction file.

## Shared Setup

```bash
export ROOT=$PWD
export PROFUSE_DATA_DIR=$ROOT/data
export BENCHMARK_TASK=pdbch
export BENCHMARK_ID=pdbch
export PDBCH_DIR=$ROOT/data/benchmarks/PDBch
export GO_OBO=$ROOT/data/raw/go/2020-06-01/go-basic.obo
export STRUCTURES_DIR=$PDBCH_DIR/pdb
export STRUCTURE_SUFFIX=.pdb
```

`STRUCTURES_DIR` must contain files named as `<protein_id>$STRUCTURE_SUFFIX`.
Use `.cif` instead when the local PDBch structures are stored as mmCIF/CIF
files.

## Train And Benchmark `deepfri`

```bash
bash experiments/scripts/deepfri/lifelu/pdbch/run_deepfri_struct.sh \
  --go-obo "$GO_OBO"
```

The script writes predictions under:

```text
predictions/pdbch/deepfri_struct/
```

and metrics under:

```text
results/pdbch/deepfri_struct/
```

## Train And Benchmark `deepfri_esm`

```bash
bash experiments/scripts/deepfri/lifelu/pdbch/run_deepfri_esm.sh \
  --go-obo "$GO_OBO"
```

The wrapper uses `model=deepfri_esm` and the PDB dataset config. If residue ESM
embeddings are precomputed for the local dataset, pass the appropriate Hydra
overrides through the script:

```bash
bash experiments/scripts/deepfri/lifelu/pdbch/run_deepfri_esm.sh \
  --go-obo "$GO_OBO" \
  --train-override model.featuriser.cfg.precomputed_cfg.manifest_path=/path/to/manifest.json \
  --train-override model.featuriser.cfg.precomputed_cfg.cache_dir=/path/to/cache
```

Residue training defaults to the low-RAM loader profile through `auto`; keep the
memmap cache on local storage when possible.

## Runtime Structural Splits

To run the same model over a structure-aware runtime split, pass the split
options to the shared wrapper. The split implementation uses
`FoldseekBaseline` internally for structural similarity.

```bash
bash experiments/scripts/deepfri/lifelu/pdbch/run_deepfri_struct.sh \
  --go-obo "$GO_OBO" \
  --run-tag deepfri_struct_structsim \
  --exp-prefix deepfri_struct_pdbch_structsim \
  --split-type structural_similarity \
  --split-structures-dir "$STRUCTURES_DIR" \
  --split-query-suffix "$STRUCTURE_SUFFIX" \
  --split-thresholds 0.4,0.5,0.7,0.95 \
  --split-num-workers 8
```

The runtime split artifacts are written per aspect under:

```text
predictions/pdbch/deepfri_struct_structsim/splits/
```

## Structure-Based Foldseek Baseline

`FoldseekBaseline` is a structure-based function-transfer baseline. It uses
Foldseek structural alignments, not sequence alignments, to search test
structures against the training structures and transfer GO terms from aligned
training proteins.

Foldseek is exposed as a first-class baseline through `profuse.baseline` and
`profuse train-baseline`. The baseline runner stages train/test structures from
`pdbch` record metadata, builds the Foldseek database on the train split, and
writes predictions in the same CSV format used by the other baselines. See
`experiments/foldseek_pdbch.md` for the standalone Foldseek workflow.

```bash
export ASPECT=MFO
export RUN=foldseek_${ASPECT,,}
export FOLDSEEK_WORK=$ROOT/models/pdbch/$ASPECT/$RUN
export FOLDSEEK_PRED_DIR=$ROOT/predictions/pdbch/$RUN
export FOLDSEEK_RESULTS_DIR=$ROOT/results/pdbch/foldseek/$ASPECT

python -m profuse.baseline \
  mode=train_eval \
  baseline=foldseek \
  dataset=pdb \
  dataset.source=$PDBCH_DIR \
  dataset.aspect=$ASPECT \
  exp_name=$RUN \
  baseline.scoring_scheme=best_hit \
  baseline.k=300 \
  baseline.e_value=1e-3 \
  baseline.foldseek_sensitivity=9.5 \
  baseline.structure_suffix=$STRUCTURE_SUFFIX \
  baseline.similarity_metric=pident \
  baseline.work_dir=$FOLDSEEK_WORK \
  output_dir=$FOLDSEEK_PRED_DIR
```

Evaluate the Foldseek predictions with the same benchmark command used for
DeepFRI:

```bash
profuse benchmark run \
  "$PDBCH_DIR" \
  "$FOLDSEEK_PRED_DIR/predictions_${ASPECT}_foldseek.csv" \
  --split test \
  --go-obo "$GO_OBO" \
  --save-dir "$FOLDSEEK_RESULTS_DIR/overall"
```

For a TM-score-weighted structural transfer line, keep the same command but
switch both `baseline.similarity_metric=tm_score` and
`baseline.scoring_scheme=tm_score`.

Repeat the Foldseek baseline for `BPO` and `CCO` by changing `ASPECT`. Keep the
same PDBch split, ontology, and evaluation command so the line is comparable to
`deepfri` and `deepfri_esm`.
