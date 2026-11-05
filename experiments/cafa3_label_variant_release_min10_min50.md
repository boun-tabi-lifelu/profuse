# CAFA3 Label-Variant Release: `min10` And `min50`

This note creates and uploads only the two label-space variants:

- `profuse-cafa3-L-min10.zip`
- `profuse-cafa3-L-min50.zip`

It does not create or upload separate random-train/val or sequence-similarity
train/val variants.

Use `--output-format hdf5` in the intermediate `create-dataset` step so the
saved dataset artifact is `dataset.h5` instead of the default `dataset.json`.
Then export split-style release files from that dataset artifact. The release
package itself still contains only the split-style text outputs:

- `train_annotations.tsv`, `val_annotations.tsv`, `test_annotations.tsv`
- `train_sequences.fasta`, `val_sequences.fasta`, `test_sequences.fasta`
- the matching `train.txt`, `val.txt`, `test.txt`
- `test.csv`
- root-level `*.obo` files when present

## Scope

This workflow keeps the CAFA3 protein split fixed and changes only the label
space through training-support thresholds:

- `min10`: keep GO terms with at least 10 propagated training annotations
- `min50`: keep GO terms with at least 50 propagated training annotations

Because this changes the label vocabulary but does not change train/test protein
membership, the test homology manifest can be reused from the base CAFA3
benchmark. If you later change train protein membership with a new train/val
split, do not reuse that manifest; recompute test-to-train homology buckets for
that split instead.

## 1. Create The Label Variants

Run from the repo root:

```bash
cd /cta/users/guludogan/profuse
export ROOT=/cta/users/guludogan/profuse
```

Create the filtered datasets:

```bash
profuse create-dataset \
  --benchmark cafa3 \
  --name cafa3_terms_gt_10 \
  --support-threshold 10 \
  --test-targets annotated \
  --output-dir "$ROOT/data" \
  --output-format hdf5
```

```bash
profuse create-dataset \
  --benchmark cafa3 \
  --name cafa3_terms_gt_50 \
  --support-threshold 50 \
  --test-targets annotated \
  --output-dir "$ROOT/data" \
  --output-format hdf5
```

This keeps the intermediate save away from `dataset.json`. The later packaging
step below uses only the split `.tsv` / `.fasta` files if they exist and does
not include `dataset.h5` in the release zip.

Useful paths:

```bash
export BASE_CAFA3_DIR="$ROOT/data/benchmarks/cafa3"
export CAFA3_MIN10_DIR="$ROOT/data/benchmarks/cafa3_terms_gt_10"
export CAFA3_MIN50_DIR="$ROOT/data/benchmarks/cafa3_terms_gt_50"
```

## 2. Export Split-Style Release Files

The release packager expects a split-style dataset directory with:

- `train.txt`, `train_annotations.tsv`, `train_sequences.fasta`
- `val.txt`, `val_annotations.tsv`, `val_sequences.fasta`
- `test.txt`, `test_annotations.tsv`, `test_sequences.fasta`
- `test.csv`
- optional root-level `*.obo` files

For these label-space variants, export the split files from the `dataset.h5`
artifact and reuse the base CAFA3 `test.csv`:

```bash
export RELEASE_STAGE_ROOT="$ROOT/data/releases/staging"
mkdir -p "$RELEASE_STAGE_ROOT/profuse-cafa3-L-min10" "$RELEASE_STAGE_ROOT/profuse-cafa3-L-min50"
```

Export `min10`:

```bash
python3 scripts/export_split_dataset.py \
  "$CAFA3_MIN10_DIR" \
  --output-dir "$RELEASE_STAGE_ROOT/profuse-cafa3-L-min10" \
  --annotation-format cafa5 \
  --test-subset-manifest "$BASE_CAFA3_DIR/test.csv" \
  --verbose
```

Export `min50`:

```bash
python3 scripts/export_split_dataset.py \
  "$CAFA3_MIN50_DIR" \
  --output-dir "$RELEASE_STAGE_ROOT/profuse-cafa3-L-min50" \
  --annotation-format cafa5 \
  --test-subset-manifest "$BASE_CAFA3_DIR/test.csv" \
  --verbose
```

## 3. Package The Two Release Assets

Build `profuse-cafa3-L-min10.zip`:

```bash
python3 scripts/package_split_dataset.py \
  "$RELEASE_STAGE_ROOT/profuse-cafa3-L-min10" \
  --output-zip "$ROOT/data/releases/profuse-cafa3-L-min10.zip" \
  --archive-root "profuse-cafa3-L-min10" \
  --require-test-csv \
  --verbose
```

Build `profuse-cafa3-L-min50.zip`:

```bash
python3 scripts/package_split_dataset.py \
  "$RELEASE_STAGE_ROOT/profuse-cafa3-L-min50" \
  --output-zip "$ROOT/data/releases/profuse-cafa3-L-min50.zip" \
  --archive-root "profuse-cafa3-L-min50" \
  --require-test-csv \
  --verbose
```

Inspect both archives:

```bash
unzip -l "$ROOT/data/releases/profuse-cafa3-L-min10.zip"
unzip -l "$ROOT/data/releases/profuse-cafa3-L-min50.zip"
```

## 4. Upload Only These Two Assets

Upload `min10`:

```bash
gh release upload v1.0.0 \
  "$ROOT/data/releases/profuse-cafa3-L-min10.zip" \
  --repo boun-tabi-lifelu/profuse-datasets \
  --clobber
```

Upload `min50`:

```bash
gh release upload v1.0.0 \
  "$ROOT/data/releases/profuse-cafa3-L-min50.zip" \
  --repo boun-tabi-lifelu/profuse-datasets \
  --clobber
```

## 5. Recommended Checks

Before uploading, confirm the staged directories contain the expected files:

```bash
find "$RELEASE_STAGE_ROOT/profuse-cafa3-L-min10" -maxdepth 1 -type f | sort
find "$RELEASE_STAGE_ROOT/profuse-cafa3-L-min50" -maxdepth 1 -type f | sort
```

After uploading, inspect the release asset list:

```bash
gh release view v1.0.0 \
  --repo boun-tabi-lifelu/profuse-datasets \
  --json assets
```

## Direct Hugging Face Upload Without Zip

If you want the split-style files on Hugging Face as plain files instead of a
zip archive, upload directly from the export step:

```bash
export HF_ORG=boun-tabi-lifelu
export HF_TOKEN=...
```

Upload `min10`:

```bash
python3 scripts/export_split_dataset.py \
  "$CAFA3_MIN10_DIR" \
  --output-dir "$RELEASE_STAGE_ROOT/profuse-cafa3-L-min10" \
  --annotation-format cafa5 \
  --test-subset-manifest "$BASE_CAFA3_DIR/test.csv" \
  --hf-repo-id "$HF_ORG/profuse-cafa3-L-min10" \
  --hf-private \
  --hf-token "$HF_TOKEN" \
  --verbose
```

Upload `min50`:

```bash
python3 scripts/export_split_dataset.py \
  "$CAFA3_MIN50_DIR" \
  --output-dir "$RELEASE_STAGE_ROOT/profuse-cafa3-L-min50" \
  --annotation-format cafa5 \
  --test-subset-manifest "$BASE_CAFA3_DIR/test.csv" \
  --hf-repo-id "$HF_ORG/profuse-cafa3-L-min50" \
  --hf-private \
  --hf-token "$HF_TOKEN" \
  --verbose
```

These commands upload the same files produced by the split export:

- `train.txt`, `val.txt`, `test.txt`
- `train_annotations.tsv`, `val_annotations.tsv`, `test_annotations.tsv`
- `train_sequences.fasta`, `val_sequences.fasta`, `test_sequences.fasta`
- root-level `*.obo` files when present
- `test.csv`

## Notes

- Reusing `cafa3/test.csv` here is intentional. The label threshold changes the
  prediction label space, not the train/test protein identities.
- `scripts/export_split_dataset.py` is the step that creates the missing
  `train.txt`, `val.txt`, `test.txt`, `*_annotations.tsv`, and
  `*_sequences.fasta` files from the filtered dataset artifact.
- Do not reuse this homology manifest for later random or sequence-similarity
  train/val variants if the actual train protein set changes.
- `gh release upload --clobber` only replaces an existing asset with the same
  name, but it deletes the old asset before re-uploading the new one.

## Releases with unrestricted test sets

`scripts/build_label_variant_releases.py --protocol unrestricted` builds a second release set under
`data/releases_unrestricted/`. Within each family, every archive ships the
same full benchmark test set, instead of test annotations restricted to that
variant's training vocabulary. The set has 11 archives:

- CAFA3 min10/min50 and their `random_tv` / `seqsim_s30_tv` splits;
- `profuse-cafa5`, CAFA5 min10/min50, and the min10 `random_tv` / `seqsim_s30_tv`
  splits.

The archives also fix the 15 CAFA5 test IDs exported as `X_1` and bundle the
paper's `IA.txt`. `data/releases_unrestricted/README.md` describes the contents,
test-set definitions and checks.

The archives, README and checksums are uploaded to the **private** Hugging Face
dataset repo `lifelu/profuse-datasets-unrestricted`. With `--protocol cut`, the same
script builds the paper-protocol versions (test annotations cut to each training
label space, 10 archives) under `data/releases_cut/`. Those are uploaded to the
private repo `lifelu/profuse-datasets-cut`. They are not on the GitHub
release, and the registered benchmark URLs in `profuse/data/benchmarks/builtin.py`
still point to the earlier archives.
