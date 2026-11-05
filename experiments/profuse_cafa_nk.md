# NK Disjoint Difficulty Subsets for ProFuSE-CAFA5

> **Final test set (2026-11-05).** Results here use the earlier profuse-cafa5 val/test files. The final releases keep only each protein's target aspects under the CAFA 5 13-code evidence rule (test: 582 proteins, 10,916 annotations; training unchanged); see [profuse_cafa5_final.md](profuse_cafa5_final.md). The models and predictions behind the paper tables are collected in `outputs/paper_final/`.

This guide walks through the full pipeline for creating and evaluating
**NK disjoint difficulty subsets** (LK, NK_easy, NK_intermediate, NK_remote,
NK_hard) on the `profuse-cafa5` benchmark, starting from a clean environment.

The split uses two signals simultaneously:

| Signal | Tool | Metric |
|--------|------|--------|
| Sequence novelty | MMseqs2 | Percent identity (pident) |
| Structural novelty | Foldseek | TM-score |

Together these signals determine whether a test protein's difficulty is
*limited known* (high annotation overlap with train), *easy*, *intermediate*,
*remote*, or *hard* NK — see [Bucket Definitions](#bucket-definitions) for
exact thresholds.

---

## Prerequisites

```bash
# ProFuSE installed in editable mode
pip install -e ".[dev]"

# External tools on PATH
mmseqs --version   # MMseqs2 ≥ 13
foldseek --version # Foldseek ≥ 7

profuse --help
```

Set up shared variables once for the whole session:

```bash
export ROOT=$PWD                          # repo root; all paths are relative to this
export ASPECT=MFO                         # one of MFO | BPO | CCO
export SEED=42
export NUM_WORKERS=16                     # parallel workers for MMseqs2 / Foldseek

export BENCHMARKS=$ROOT/data/benchmarks
export STRUCTURES=$BENCHMARKS/profuse-cafa5-structures  # AFDB CIF files land here
export SPLIT_OUT=$BENCHMARKS/profuse-cafa5-nk           # NK split artifacts
export GO_OBO=$BENCHMARKS/cafa5/Train/go-basic.obo      # bundled ontology
```

---

## Step 1 — Download ProFuSE-CAFA5

```bash
# Fetches profuse-cafa5-filtered.zip from GitHub Releases and unpacks it
# under $BENCHMARKS/profuse-cafa5/
profuse download-dataset --benchmark profuse-cafa5
```

After this command:

```
data/benchmarks/
  profuse-cafa5/           ← train/val/test FASTA + annotation TSVs
  cafa5/Train/go-basic.obo ← bundled GO ontology ($GO_OBO)
```

`profuse-cafa5` is a **sequence-only** benchmark. The three temporal releases
(t0 = train, t1 = val, t2 = test) are encoded as flat FASTA + TSV files; no
structure entries are pre-populated in the records.

---

## Step 2 — Download AlphaFold DB Structures

The `temporal_similarity_stratified` split requires CIF structure files for
every protein so that Foldseek can compute TM-scores.

```bash
# --dataset-file       : load the profuse-cafa5 directory (auto-detects format)
# --download-structures: explicit opt-in (structures are never downloaded implicitly)
# --structure-source afdb: treat every record key as a UniProt accession and
#                          fetch the corresponding AlphaFold model
# --structure-format cif : Foldseek reads mmCIF natively
# --afdb-version 4       : AlphaFold DB v4
# --max-workers          : parallel HTTP workers; tune to your bandwidth
# --output-dir           : parent directory; files land in $STRUCTURES/structures/
profuse download-dataset \
  --dataset-file $BENCHMARKS/profuse-cafa5 \
  --download-structures \
  --structure-source afdb \
  --structure-format cif \
  --afdb-version 4 \
  --max-workers $NUM_WORKERS \
  --output-dir $STRUCTURES
```

Files are written as `<UniProtAC>.cif` under `$STRUCTURES/structures/`.
Proteins with no AlphaFold model are logged to `$STRUCTURES/structures/afdb_failed.txt`
are retained by default during bucketing with `struct_max_to_reference = 0.0`,
are flagged in split metadata and `test.csv` via `has_usable_structure=false`,
and usually land in `NK_hard` or `NK_intermediate` unless sequence similarity
alone places them in `NK_easy`. Use `--omit-structurally-unknown` below if you
want to exclude them from the temporal test split instead.

### Option B — Bulk download via AFDB FTP (HPC clusters)

```bash
# Example: mirror the human shard from EBI FTP
rsync -avz \
  rsync.ebi.ac.uk::pub/databases/alphafold/latest/UP000005640_9606_HUMAN_v4.tar \
  $STRUCTURES/

tar -xf $STRUCTURES/UP000005640_9606_HUMAN_v4.tar \
  --wildcards "*.cif.gz" -C $STRUCTURES/structures/

gunzip $STRUCTURES/structures/*.cif.gz
```

After either option, set:

```bash
export STRUCT_DIR=$STRUCTURES/structures   # passed to --structures-dir below
```

---

## Step 3 — Create the NK Disjoint Split

The `temporal_similarity_stratified` strategy:

1. Performs a temporal split: t0 → train, t1 → val, t2 → test.
2. Runs MMseqs2 to compute max sequence identity between each test protein and
   the combined train+val reference.
3. Runs Foldseek TM-score search between test and the same reference.
4. Classifies each test protein into one of five disjoint buckets based on
   its NK/LK flag and joint sequence/structure novelty scores.

```bash
# --dataset profuse-cafa5  : source dataset under $BENCHMARKS
# --structures-dir         : directory with .cif files from Step 2
# --val-ratio 0.1          : fraction of t0 held out as validation
# --seed                   : for reproducibility
# --output                 : where split artifacts are written
# --omit-structurally-unknown : optional, drops test proteins with no usable structure
profuse create-split temporal_similarity_stratified \
  --dataset profuse-cafa5 \
  --structures-dir $STRUCT_DIR \
  --val-ratio 0.1 \
  --seed $SEED \
  --output $SPLIT_OUT
```

> This step is compute-intensive (MMseqs2 + Foldseek). On a 16-core machine
> with ~200 k proteins expect 30–60 min.

Output files in `$SPLIT_OUT/`:

| File | Contents |
|------|----------|
| `dataset.json` | Full split with per-protein partition, NK/LK flag, seq/struct scores, bucket label |
| `test.csv` | Manifest with one row per test protein and a `NK_bucket` column |
| `test_LK.txt` | UniProt IDs in the LK subset |
| `test_NK_easy.txt` | UniProt IDs in the NK_easy subset |
| `test_NK_intermediate.txt` | UniProt IDs in the NK_intermediate subset |
| `test_NK_remote.txt` | UniProt IDs in the NK_remote subset |
| `test_NK_hard.txt` | UniProt IDs in the NK_hard subset |

---

## Bucket Definitions

Each test protein is first classified as **NK** (newly annotated — first
appears in t2) or **LK** (present in t0 with annotations). NK proteins are
further split by joint sequence/structure novelty against the train+val
reference:

| Bucket | Condition |
|--------|-----------|
| **LK** | Not NK (present and annotated before the test release) |
| **NK_easy** | NK and (seq\_id ≥ 0.70 **or** TM-score ≥ 0.80) |
| **NK_remote** | NK and seq\_id < 0.30 and TM-score ≥ 0.50 |
| **NK_hard** | NK and seq\_id < 0.30 and TM-score < 0.50 |
| **NK_intermediate** | NK and none of the above |

Similarity is measured against the **combined train+val** set (everything
known before the test release).

---

## Step 4 — Train and Predict

Use `$SPLIT_OUT` as the dataset source for any baseline or model.

```bash
export RUN=mmseqs2_profuse-cafa5-nk_${ASPECT,,}
export PRED_DIR=$ROOT/predictions/profuse-cafa5-nk/$RUN/test
export PRED_CSV=$PRED_DIR/predictions_${ASPECT}_mmseqs2.csv

python -m profuse.baseline \
  mode=train_eval \
  baseline=mmseqs2 \
  baseline.baseline_type=mmseqs2 \
  dataset.source=$SPLIT_OUT \
  dataset.format=null \
  dataset.dataset_name=profuse-cafa5-nk \
  dataset.download_if_missing=false \
  dataset.go_obo_path=$GO_OBO \
  dataset.aspect=$ASPECT \
  exp_name=$RUN \
  output_dir=$PRED_DIR \
  baseline.work_dir=$ROOT/models/profuse-cafa5-nk/$ASPECT/$RUN
```

---

## Step 5 — Overall Evaluation

```bash
export RESULTS_DIR=$ROOT/results/profuse-cafa5-nk/$RUN/$ASPECT

profuse benchmark run \
  $SPLIT_OUT \
  $PRED_CSV \
  --split test \
  --go-obo $GO_OBO \
  --save-dir $RESULTS_DIR/overall
```

---

## Step 6 — Per-Bucket Evaluation

Define a helper to filter a prediction CSV to a subset ID list:

```bash
filter_preds() {
  local ids_file=$1 pred_csv=$2 out_csv=$3
  awk -F, 'NR==FNR{keep[$1]=1; next} FNR==1 || ($1 in keep)' \
    "$ids_file" "$pred_csv" > "$out_csv"
}
```

Then run for each bucket:

```bash
for SUBSET in LK NK_easy NK_intermediate NK_remote NK_hard; do
  PRED_SUB=$ROOT/tmp/${RUN}_${ASPECT,,}_${SUBSET,,}.csv
  filter_preds $SPLIT_OUT/test_${SUBSET}.txt $PRED_CSV $PRED_SUB
  profuse benchmark run \
    $SPLIT_OUT $PRED_SUB \
    --split test \
    --go-obo $GO_OBO \
    --filter-by-predictions true \
    --save-dir $RESULTS_DIR/${SUBSET,,}
done
```

---

## Step 7 — Loop Over All Three Aspects

```bash
for ASPECT in MFO BPO CCO; do
  export RUN=mmseqs2_profuse-cafa5-nk_${ASPECT,,}
  export PRED_DIR=$ROOT/predictions/profuse-cafa5-nk/$RUN/test
  export PRED_CSV=$PRED_DIR/predictions_${ASPECT}_mmseqs2.csv
  export RESULTS_DIR=$ROOT/results/profuse-cafa5-nk/$RUN/$ASPECT

  python -m profuse.baseline \
    mode=train_eval \
    baseline=mmseqs2 \
    baseline.baseline_type=mmseqs2 \
    dataset.source=$SPLIT_OUT \
    dataset.format=null \
    dataset.dataset_name=profuse-cafa5-nk \
    dataset.download_if_missing=false \
    dataset.go_obo_path=$GO_OBO \
    dataset.aspect=$ASPECT \
    exp_name=$RUN \
    output_dir=$PRED_DIR \
    baseline.work_dir=$ROOT/models/profuse-cafa5-nk/$ASPECT/$RUN

  profuse benchmark run \
    $SPLIT_OUT $PRED_CSV \
    --split test --go-obo $GO_OBO \
    --save-dir $RESULTS_DIR/overall

  for SUBSET in LK NK_easy NK_intermediate NK_remote NK_hard; do
    PRED_SUB=$ROOT/tmp/${RUN}_${ASPECT,,}_${SUBSET,,}.csv
    filter_preds $SPLIT_OUT/test_${SUBSET}.txt $PRED_CSV $PRED_SUB
    profuse benchmark run \
      $SPLIT_OUT $PRED_SUB \
      --split test --go-obo $GO_OBO \
      --filter-by-predictions true \
      --save-dir $RESULTS_DIR/${SUBSET,,}
  done
done
```

---

## Directory Layout After All Steps

```
data/benchmarks/
  profuse-cafa5/                    ← downloaded benchmark (FASTA + TSV)
  cafa5/Train/go-basic.obo          ← bundled GO ontology
  profuse-cafa5-structures/
    structures/                     ← AFDB CIF files (<UniProtAC>.cif)
      afdb_failed.txt               ← accessions with no AFDB model (if any)
  profuse-cafa5-nk/                 ← NK disjoint split output
    dataset.json
    test.csv
    test_LK.txt
    test_NK_easy.txt
    test_NK_intermediate.txt
    test_NK_remote.txt
    test_NK_hard.txt

predictions/profuse-cafa5-nk/
  mmseqs2_profuse-cafa5-nk_mfo/test/predictions_MFO_mmseqs2.csv
  ...

results/profuse-cafa5-nk/
  mmseqs2_profuse-cafa5-nk_mfo/MFO/
    overall/
    lk/
    nk_easy/
    nk_intermediate/
    nk_remote/
    nk_hard/
  ...
```

---

## Notes

- **Reproducibility:** re-running `create-split` with the same `--seed` and
  input data produces identical bucket assignments.
- **Missing structures:** proteins without an AFDB model receive
  `tm_score = 0.0` and fall into NK_hard or NK_intermediate. Check
  `afdb_failed.txt` if bucket sizes look unexpectedly large.
- **Neural models:** replace the `python -m profuse.baseline` call in Step 4
  with `profuse train` using the appropriate Hydra config and
  `dataset.source=$SPLIT_OUT`.
- **`$STRUCTURES/structures/`** is read-only during `create-split`; the split
  command never writes to the structures directory.
