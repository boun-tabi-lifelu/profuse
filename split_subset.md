# Split Subset Changes

## What changed

- `SequenceSimilaritySplit` now supports a subset-only mode.
- `StructuralSimilaritySplit` now supports a subset-only mode.
- Existing datasets can be subsetted against a single reference dataset through `SplitContext` instead of forcing a new split.
- Split saving now writes a `test.csv` manifest when test subsets exist.

## New subset-only flow

The following context field is used to support operating on an already split dataset:

- `similarity_dataset`

Behavior:

- The primary `dataset` argument is the dataset being subsetted.
- `similarity_dataset` is the reference dataset used for similarity computation.
- This is intended for cases like: subset `test` against `train`.
- Runner-level partition selection is also supported so benchmark datasets with embedded
  split metadata can be addressed directly.

## Sequence similarity subsets

- Thresholds are normalized so both fractional and percent-style inputs work.
  Examples:
  - `0.3` -> `30`
  - `30` -> `30`
- Subsets are still monotonic:
  - `lt_30` subset is contained in `lt_40`
  - `lt_40` is contained in `lt_50`
- In the manifest, sequence subset columns are written as:
  - `seq_30`
  - `seq_40`
  - `seq_50`

## Structural similarity subsets

- Structural subset-only mode reuses a single similarity/reference dataset.
- It does not run all-vs-all clustering when an existing split is already supplied.
- Test proteins without matching structures stay in `test`, but they are excluded from structural subset columns.
- In the manifest, structural subset columns are written as:
  - `struct_30`
  - `struct_50`
  - `struct_90`

## Saving behavior

The existing split artifacts are still preserved:

- `train.txt`
- `val.txt`
- `test.txt`
- annotation files
- FASTA files
- `test_<subset>.txt` and related outputs

New behavior:

- When test subsets exist, a `test.csv` file is also written.
- `test.csv` contains one row per test protein.
- Each subset column is a boolean membership flag.

## RunnerConfig additions

The split runner now accepts:

- `dataset_similarity`
- `dataset_partition`
- `dataset_similarity_partition`
- `save_test_subset_manifest`
- `test_subset_manifest_name`

This makes it possible to generate new subset annotations for an existing dataset split without rebuilding the split itself.

## Tests added

Added focused tests for:

- sequence subset-only mode with `test.csv` output
- structural subset-only mode using a single similarity/reference dataset

## Verification status

- `python -m py_compile profuse/data/split.py` passed
- `python -m py_compile tests/data/test_split.py` passed

Full `pytest` execution was not completed in this environment because optional dependencies used at import time were unavailable.
