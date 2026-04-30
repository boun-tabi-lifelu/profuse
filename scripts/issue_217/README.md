# Issue 217 workflow scripts

This folder contains a reproducible shell workflow for:

1. Creating a 3-way temporal split from CAFA t0/t1/t2.
2. Downloading AFDB structures needed for structural novelty scoring.
3. Creating temporal similarity stratified NK/LK buckets.

Defaults mirror issue #217 and can be overridden with environment variables.

## Prerequisites

- `profuse` CLI available on PATH.
- `mmseqs` and `foldseek` available on PATH for `temporal_similarity_stratified`.
- CAFA release datasets present under `data/benchmarks` (or your `PROFUSE_DATA_DIR`).

## Quick start

```bash
bash scripts/issue_217/run_all.sh
```

## Scripts

- `01_create_three_way_temporal.sh`
- `02_download_structures.sh`
- `03_create_temporal_similarity_stratified.sh`
- `run_all.sh`

## Configuration overrides

You can override defaults by exporting env vars before running scripts.

```bash
export ROOT_DIR=/absolute/path/to/profuse
export DATA_DIR="$ROOT_DIR/data"
export BENCHMARKS_DIR="$DATA_DIR/benchmarks"
export DATASET_T0=cafa_t0
export DATASET_T1=cafa_t1
export DATASET_T2=cafa_t2
export THREE_WAY_OUT="$BENCHMARKS_DIR/cafa_t0_t1_t2_three_way_temporal"
export STRATIFIED_OUT="$BENCHMARKS_DIR/cafa_t0_t1_t2_temporal_similarity_stratified"
export STRUCTURES_SOURCE_DIR="$BENCHMARKS_DIR/cafa_t2/structures"
export NUM_WORKERS=8
export DOWNLOAD_WORKERS=16
export AFDB_VERSION=6
```

## Notes

- Issue #217 shows the structure download command before split creation. In practice,
  this bundle creates the split first and then downloads structures, so the
  `--dataset-file` input already exists.
- If `STRUCTURES_SOURCE_DIR` already exists, structure download is skipped.