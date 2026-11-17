# Split Creation Tutorial

This tutorial explains split creation with:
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

Under split output directory, profuse writes files such as:
- `train.txt`, `val.txt`, `test.txt`
- `train_annotations.tsv` / `val_annotations.tsv` / `test_annotations.tsv` (format-dependent)
- `*_sequences.fasta` (if enabled)
- `test.csv` when test subsets are produced
- `test_<subset>.txt` and matching annotation / FASTA files for each named test subset

For similarity-based splits, `test.csv` is the easiest way to consume subset membership:
- legacy cumulative novelty columns remain available:
  - sequence: `seq_30`, `seq_40`, `seq_50`, ...
  - structure: `struct_30`, `struct_50`, ...
- disjoint difficulty buckets are also written:
  - MMseqs sequence splits: `seq_hard`, `seq_medium`, `seq_easy`
  - structural similarity splits: `struct_hard`, `struct_medium`, `struct_easy`
  - combined similarity splits: `easy`, `remote`, `intermediate`, `hard`
- The reference scope used to score those subsets is configurable:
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
- CD-HIT is still supported with `--sequence-backend cdhit`.
- The traditional `lt_*` / `seq_*` cumulative novelty subsets are still written for compatibility.
- MMseqs sequence splits additionally emit disjoint difficulty subsets:
  - `seq_hard`: similarity `< 0.30`
  - `seq_medium`: `0.30 <= similarity < 0.70`
  - `seq_easy`: `>= 0.70`
- By default, test subset membership is scored against the generated `train` split.
  Use `--test-subset-reference train,val` if you want novelty measured against
  the full non-test reference set.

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

Structural similarity splits keep the cumulative `lt_*` subsets and also emit:
- `struct_hard`
- `struct_medium`
- `struct_easy`

These structural difficulty buckets are disjoint views derived from each test protein's
maximum similarity to the selected non-test reference set. As with sequence
splits, `--test-subset-reference train,val` switches generated structural test
subsets from train-only scoring to train+val scoring.


For the subset-only structural path used to score an existing `test` partition
against `train`, increase CLI parallelism with `--num-workers`:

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

Practical tuning guidance:
- On GPU, start with `--num-workers 4` or `8`.
- Avoid very large worker counts on GPU, because this path launches multiple Foldseek searches and can saturate the same device.
- On CPU-only runs, increasing `--num-workers` further is often more beneficial.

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
  split_creation.split.species=human \
  split_creation.split.test_species=mouse
```

### Override paths and output

```bash
python -m profuse.create_split \
  split_creation=cafa5_split \
  'split_creation.datasets.paths=[data/benchmarks/cafa5_t0/dataset.json,data/benchmarks/cafa5_t1/dataset.json,data/benchmarks/cafa5_t2/dataset.json]' \
  split_creation.split.output_name=my_cafa5_split
```

## 3) End-to-end pipeline approach

If your split should follow a standard benchmark protocol, run the pipeline:

```bash
python -m profuse.data_pipeline pipeline=cafa5
python -m profuse.data_pipeline pipeline=blastknn
```

This composes dataset creation and split creation from matching pipeline presets.

## 4) Python API approach

Direct class-level usage from `profuse.data.split`:

```python
from profuse.data.split import TemporalSplit

split = TemporalSplit(
    dataset_path="data/benchmarks/blast_knn_t0/dataset.json",
    dataset_path_2="data/benchmarks/blast_knn_t1/dataset.json",
    output_path="data/benchmarks/profuse-blastknn",
)
split.split_and_save(
    protein_ids=True,
    annotations=True,
    annotation_format="cafa5",
    sequences=True,
)
```

## Practical guidance

1. Use temporal splits for publication-grade benchmark reporting.
2. Use sequence/structure similarity splits to stress-test generalization and consume
   `test.csv` for explicit difficulty views.
3. Keep split configs versioned in `experiments/configs/split_creation/` for reproducibility.
