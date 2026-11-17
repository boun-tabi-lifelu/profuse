# Split Creation Tutorial

Splits can be created in four ways:
- `profuse create-split` (CLI)
- `python -m profuse.create_split` (Hydra)
- `python -m profuse.data_pipeline` (end-to-end benchmark pipelines)
- Python API (`TemporalSplit`, `RandomSplit`, etc.)

## Split types

CLI supports:
- `random`
- `sequence_similarity`
- `structural_similarity`
- `similarity_stratified`
- `temporal` (2-way or 3-way)
- `species`

Hydra split creation uses the same builder as the CLI and supports:
- `random`
- `species`
- `sequence_similarity`
- `structural_similarity`
- `similarity_stratified`
- `temporal`
- `three_way_temporal`
- `temporal_similarity_stratified`

## Output files

In the split output directory, profuse writes:
- `train.txt`, `val.txt`, `test.txt`
- `train_annotations.tsv` / `val_annotations.tsv` / `test_annotations.tsv` (format-dependent)
- `*_sequences.fasta` (if enabled)
- `test.csv` when test subsets are produced
- `test_<subset>.txt` and matching annotation / FASTA files for each named test subset

For similarity-based splits, `test.csv` records subset membership:
- cumulative novelty columns:
  - sequence: `seq_30`, `seq_40`, `seq_50`, ...
  - structure: `struct_30`, `struct_50`, ...
- disjoint difficulty buckets:
  - MMseqs sequence splits: `seq_hard`, `seq_medium`, `seq_easy`
  - structural similarity splits: `struct_hard`, `struct_medium`, `struct_easy`
  - combined similarity splits: `easy`, `remote`, `intermediate`, `hard`
- the reference set used to score these subsets:
  - subset-only runs on existing splits: `--dataset-similarity-partition train` or `train,val`
  - newly generated sequence/structural splits: `--test-subset-reference train` or `train,val`

## 1) CLI approach (`profuse create-split`)

### Sequence-similarity split

```bash
profuse create-split sequence_similarity \
  --dataset exp_seq_only \
  --thresholds 0.4,0.7,0.95
```

Notes:
- MMseqs is the default backend for `sequence_similarity`.
- CD-HIT is used with `--sequence-backend cdhit`.
- The cumulative `lt_*` / `seq_*` novelty subsets are also written.
- MMseqs sequence splits also write disjoint difficulty subsets:
  - `seq_hard`: similarity `< 0.30`
  - `seq_medium`: `0.30 <= similarity < 0.70`
  - `seq_easy`: `>= 0.70`
- By default, test subset membership is scored against the generated `train` split.
  `--test-subset-reference train,val` measures novelty against the full non-test
  reference set.

Subset-only example against an existing benchmark split:

```bash
profuse create-split sequence_similarity \
  --dataset cafa3 \
  --dataset-partition test \
  --dataset-similarity-partition train,val
```

### Structural-similarity split

```bash
profuse create-split structural_similarity \
  --dataset pdb_dataset \
  --thresholds 0.6,0.8,0.95
```

Structural similarity splits write the cumulative `lt_*` subsets and:
- `struct_hard`
- `struct_medium`
- `struct_easy`

These structural difficulty buckets are disjoint views derived from each test protein's
maximum similarity to the selected non-test reference set. As with sequence
splits, `--test-subset-reference train,val` switches generated structural test
subsets from train-only scoring to train+val scoring.

For the subset-only structural path used to score an existing `test` partition
against `train`, `--num-workers` sets the CLI parallelism:

```bash
profuse create-split structural_similarity \
  --dataset pdbch \
  --dataset-partition test \
  --dataset-similarity-partition train \
  --structures-dir "$PROFUSE_DATA_DIR/benchmarks/pdbch/pdb" \
  --num-workers 8 \
  --output "$OUTPUT_TMP"
```

Foldseek GPU search is enabled automatically when a CUDA device is visible.
To choose one or more GPUs, set `CUDA_VISIBLE_DEVICES` before the command:

```bash
CUDA_VISIBLE_DEVICES=0 profuse create-split structural_similarity ...
CUDA_VISIBLE_DEVICES=0,1 profuse create-split structural_similarity ...
```

Worker counts:
- On GPU, start with `--num-workers 4` or `8`. This path launches several Foldseek searches on the same device, so large worker counts can saturate it.
- On CPU-only runs, larger `--num-workers` values can be used.

### Temporal split (2-way)

```bash
profuse create-split temporal \
  --dataset blast_knn_t0 \
  --dataset-2 blast_knn_t1
```

### Temporal split (3-way)

```bash
profuse create-split temporal \
  --dataset cafa5_t0 \
  --dataset-2 cafa5_t1 \
  --dataset-3 cafa5_t2
```

### Temporal similarity stratified split

This split combines temporal novelty with fixed sequence / structure difficulty rules.
It uses normalized sequence identity plus Foldseek `tm_score`.

```bash
profuse create-split temporal_similarity_stratified \
  --dataset blast_knn_t0 \
  --dataset-2 blast_knn_t1 \
  --structures-dir path/to/structures
```

The fixed NK categories are:
- `NK_easy`: `seq >= 0.7` or `tm_score >= 0.8`
- `NK_remote`: `seq < 0.3` and `0.5 <= tm_score < 0.8`
- `NK_hard`: `seq < 0.3` and `tm_score < 0.5`
- `NK_intermediate`: remaining NK proteins in the mid-range sequence band
- `LK`: retained as a separate subset

### Non-temporal combined similarity stratified split

This split first creates a regular train/val/test split, then buckets the test
set against the selected non-test reference set using both sequence identity
and Foldseek `tm_score`.

```bash
profuse create-split similarity_stratified \
  --dataset blast_knn_t0 \
  --structures-dir path/to/structures
```

The fixed categories are:
- `easy`: `seq >= 0.7` or `tm_score >= 0.8`
- `remote`: `seq < 0.3` and `tm_score >= 0.5`
- `hard`: `seq < 0.3` and `tm_score < 0.5`
- `intermediate`: all remaining test proteins

This split also writes the per-axis difficulty subsets that are already implied
by the same max-to-reference scores:
- `seq_hard`, `seq_medium`, `seq_easy`
- `struct_hard`, `struct_medium`, `struct_easy`

### Random split with custom ratios

```bash
profuse create-split random \
  --dataset exp_seq_only \
  --test-ratio 0.15 \
  --val-ratio 0.15 \
  --seed 123
```

## 2) Hydra approach (`python -m profuse.create_split`)

Hydra uses:
- Base config: `profuse/conf/create_split.yaml`
- Split configs: `profuse/conf/split_creation/` and `experiments/configs/split_creation/`

### Run experiment presets

```bash
python -m profuse.create_split split_creation=cafa5_split
python -m profuse.create_split split_creation=blastknn_split
python -m profuse.create_split split_creation=cafa6_split
```

### Species split via Hydra overrides

```bash
python -m profuse.create_split \
  'split_creation.datasets.paths=[data/benchmarks/exp_seq_only/dataset.json]' \
  split_creation.split.type=species \
  +split_creation.split.species=human \
  +split_creation.split.test_species=mouse \
  split_creation.split.annotation_format=cafa5 \
  split_creation.split.output_name=exp_seq_only_species
```

`species` and `test_species` are not keys of the default split config and are added with `+`. Without a preset, `split.output_name` (the output directory under `<data_dir>/benchmarks/`) and `split.annotation_format` must be set.

### Override paths and output

```bash
python -m profuse.create_split \
  split_creation=cafa5_split \
  'split_creation.datasets.paths=[data/benchmarks/cafa5_t0/dataset.json,data/benchmarks/cafa5_t1/dataset.json,data/benchmarks/cafa5_t2/dataset.json]' \
  split_creation.split.output_name=my_cafa5_split
```

## 3) End-to-end pipeline approach

To create the datasets and the split of a benchmark in one run:

```bash
python -m profuse.data_pipeline pipeline=cafa5
python -m profuse.data_pipeline pipeline=blastknn
```

Each pipeline composes a dataset-creation preset and a split-creation preset.

## 4) Python API approach

The split strategies in `profuse.data.split` (`RandomSplit`, `SpeciesSplit`, `SequenceSimilaritySplit`, `StructuralSimilaritySplit`, `SimilarityStratifiedSplit`, `TemporalSplit`, `ThreeWayTemporalSplit`, `TemporalSimilarityStratifiedSplit`) hold the split parameters. `run_split_from_paths` loads the datasets, applies a strategy and writes the output files; the CLI and Hydra entry points call it.

```python
from profuse.data.split import RunnerConfig, TemporalSplit, run_split_from_paths

result = run_split_from_paths(
    TemporalSplit(val_ratio=0.1, seed=42),
    RunnerConfig(
        dataset="data/benchmarks/blast_knn_t0/dataset.json",
        dataset_t1="data/benchmarks/blast_knn_t1/dataset.json",
        output_path="data/benchmarks/profuse-blastknn",
        protein_ids=True,
        annotations=True,
        annotation_format="cafa5",
        sequences=True,
    ),
)
print(len(result.train.records), len(result.val.records), len(result.test.records))
print({name: len(subset.records) for name, subset in result.test_subsets.items()})  # NK, LK
```

`RunnerConfig.dataset_t2` adds the third release for `ThreeWayTemporalSplit`. A strategy also splits datasets held in memory; `SplitArtifactWriter.save` writes the result:

```python
from pathlib import Path

from profuse.data.dataset import ProteinDataset
from profuse.data.split import SplitArtifactWriter, SplitContext, SplitSaveOptions, TemporalSplit

t0, t1 = ProteinDataset(), ProteinDataset()
t0.load("data/benchmarks/blast_knn_t0/dataset.json", format="json")
t1.load("data/benchmarks/blast_knn_t1/dataset.json", format="json")

result = TemporalSplit(val_ratio=0.1, seed=42).split(t0, SplitContext(dataset_t1=t1))
SplitArtifactWriter.save(
    result,
    SplitSaveOptions(
        output_path=Path("data/benchmarks/profuse-blastknn"),
        annotations=True,
        annotation_format="cafa5",
        sequences=True,
    ),
)
```

`SplitCreator` in `profuse/create_split.py` builds the strategy and `RunnerConfig` from a Hydra `split_creation` config.
