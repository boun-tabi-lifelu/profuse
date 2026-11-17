# CAFA6 Datasets with ProFuSE

ProFuSE provides two CAFA6 benchmarks, both in the standard split layout written by `create-split`
(`train`/`val`/`test` files plus test subsets and a `test.csv` manifest):

- **`cafa6`**: the official CAFA6 data. The Kaggle training set and the organizers' May 2026 ground
  truth, with the No/Limited/Partial Knowledge (NK/LK/PK) settings as test subsets.
- **`profuse-cafa6`**: a temporal benchmark built with the CAFA5 pipeline on the CAFA6 timeline (GOA
  226 → 229 → 232), with NK/LK validation and test sets.

Neither needs CAFA6-specific code: the official files are converted once by a data-preparation script,
and `profuse-cafa6` is configuration for the existing dataset and split creation.

## CAFA6 timeline and data sources

| Date | Event | Source |
| --- | --- | --- |
| 2025-06-18 | Training annotations and test superset: UniProtKB/Swiss-Prot **2025_03**, GO **2025-06-01** | Kaggle data page |
| 2025-10-15 | Competition launch | Kaggle |
| 2025-12-04 | Known annotations cutoff (t0): UniProt-GOA **229** | figshare README |
| 2026-01-28 | Known annotations cutoff (t0): Swiss-Prot **2026_01** | figshare README |
| 2026-02-02 | Submission deadline | Kaggle |
| 2026-04-30 | Ground truth (t1): UniProt-GOA **232** | figshare README |
| 2026-06-01 | Final evaluation | Kaggle |

- Kaggle: <https://www.kaggle.com/competitions/cafa-6-protein-function-prediction/data> (CC BY-SA 4.0)
- Final evaluation data: <https://figshare.com/articles/dataset/CAFA6_Kaggle_Evaluation_Data/32861969>
  (DOI `10.6084/m9.figshare.32861969`, CC BY 4.0)

The training set holds proteins with experimental, high-throughput, TAS or IC annotations from
eukaryotes and 14 selected prokaryotes. The test superset holds the Swiss-Prot proteins of the same taxa
(224,309 proteins). The ground truth holds new annotations gained between t0 and t1 by the 224,121
superset proteins whose sequence did not change. Only terms present in both the frozen graph and the t1
graph (the terms of interest) are scored. UniProtKB-SubCell and RHEA annotations are excluded.

## Official CAFA6 benchmark (`cafa6`)

```bash
profuse download-dataset --benchmark cafa6
```

### Building it from the original files

The original files are kept unchanged under `data/raw/cafa6/`:

```
data/raw/cafa6/
├── kaggle/     # Kaggle competition data (Train/, Test/, go-basic.obo, IA.tsv, ...)
└── figshare/   # organizers' final-evaluation files (May2026_groundtruth_*.tsv, IA.tsv, ...)
```

Download the Kaggle data with your Kaggle account (you must accept the competition rules first), then
run the preparation script. It downloads the figshare files, checks their MD5s and writes the benchmark:

```bash
kaggle competitions download -c cafa-6-protein-function-prediction
python experiments/scripts/prepare_cafa6.py --kaggle cafa-6-protein-function-prediction.zip

# also write the release archives cafa6.zip and cafa6-raw.zip
python experiments/scripts/prepare_cafa6.py --package dist/
```

### Layout

```
data/benchmarks/cafa6/
├── train.txt, train_annotations.tsv, train_sequences.fasta   # Kaggle training set
├── val.txt, val_annotations.tsv, val_sequences.fasta         # empty: CAFA6 has no validation set
├── test.txt, test_annotations.tsv, test_sequences.fasta      # NK + LK + PK ground truth
├── test_NK*, test_LK*, test_PK*                              # one setting each
├── test.csv                                                  # subset manifest (uid, LK, NK, PK)
├── test_PK_known_annotations.tsv                             # annotations public at t0 (PK only)
├── go-basic.obo, IA.tsv                                      # organizers' graph and IA weights
├── terms_of_interest.txt, excluded_terms.txt                 # scored terms / the rest of the graph
├── superset.txt, superset_sequences.fasta                    # Kaggle test superset
└── metadata.json                                             # sources, checksums, counts
```

| Setting | Proteins | MFO | BPO | CCO |
| --- | ---: | ---: | ---: | ---: |
| NK | 749 | 578 | 155 | 112 |
| LK | 485 | 193 | 198 | 138 |
| PK | 6,951 | 1,837 | 3,046 | 2,716 |
| All | 8,023 | 2,608 | 3,399 | 2,966 |

The training set has 82,404 proteins. Annotation files list the terms as published; the loader and the
evaluator propagate them with the GO graph. A PK protein is also a training protein, so the loaded test
copy is stored under `<uid>_1`.

### Scoring

Score all settings together, with a protein-level view per setting:

```bash
B=data/benchmarks/cafa6
profuse benchmark run cafa6 predictions.tsv \
  --test-subset-manifest $B/test.csv \
  --exclude-terms "$(paste -sd, $B/excluded_terms.txt)" \
  --allow-orphans False --max-terms 500 --th-step 0.001 \
  --save-dir results/cafa6
```

The organizers assign NK/LK/PK per aspect, while the manifest assigns proteins: a protein that is LK in
one aspect and PK in another is in both views. For the official per-setting numbers, score each
setting's own annotation file:

```bash
for s in NK LK PK; do
  profuse evaluate $B/test_${s}_annotations.tsv predictions.tsv \
    --go-obo $B/go-basic.obo --ia-file $B/IA.tsv \
    --exclude-terms "$(paste -sd, $B/excluded_terms.txt)" \
    --allow-orphans False --max-terms 500 --th-step 0.001 \
    --save-dir results/cafa6_$s
done
```

`--exclude-terms` with `excluded_terms.txt` reproduces the organizers' terms-of-interest filter
(`cafaeval -toi`).

The organizers also drop, for each PK protein, the terms it already had at t0 (`cafaeval -known`, from
`test_PK_known_annotations.tsv`). The ProFuSE evaluator has no such option, so PK scores here count
predictions of already-known terms as false positives and are lower than the official ones.

`IA.tsv` is the figshare file. It matches the size of the file currently on Kaggle (992.56 kB); an
earlier copy of the Kaggle data (2025-10-14) shipped a different `IA.tsv`.

## Temporal benchmark (`profuse-cafa6`)

`profuse-cafa6` follows the [CAFA5 three-way temporal pipeline](cafa5_dataset_creation.md) on
UniProt-GOA releases at the CAFA6 milestones. GOA is the source of Kaggle's training set and of the
official ground truth:

| Snapshot | GOA release | Date | Role |
| --- | --- | --- | --- |
| t0 | 226 | 2025-05-03 | Training set: last release before Kaggle's training set (Swiss-Prot 2025_03) |
| t1 | 229 | 2025-12-04 | Validation targets: the organizers' GOA knowledge cutoff, before the deadline |
| t2 | 232 | 2026-04-30 | Test targets: the organizers' ground truth |

The test interval t1 → t2 is the official CAFA6 evaluation window, so the test set holds the NK and LK
targets of the official ground truth (for the 13 evidence codes below). Validation uses t0 → t1.

All snapshots use GO 2025-06-01 (the frozen CAFA6 graph) and the 13 CAFA evidence codes. They keep only
the proteins of the Kaggle test superset, which contains every training protein, and take their
sequences from it: `superset.txt` and `superset_sequences.fasta` come with the `cafa6` benchmark. This
plays the role of `--filter-cafa5` and `--seq-sources cafa5` in `profuse-cafa5`. UniProtKB-SubCell and
RHEA annotations are `IEA` in GOA, so the evidence-code filter leaves them out, as the organizers do.

The configuration is in `experiments/configs/dataset_creation/cafa6.yaml` and
`experiments/configs/split_creation/cafa6_split.yaml`. Run the whole pipeline with Hydra:

```bash
export PROFUSE_DATA_DIR=~/profuse/profuse_data
profuse download-dataset --benchmark cafa6        # provides superset.txt and superset_sequences.fasta
python -m profuse.data_pipeline pipeline=cafa6
```

or step by step with the CLI:

```bash
CODES="EXP,IDA,IPI,IMP,IGI,IEP,HTP,HDA,HMP,HGI,HEP,TAS,IC"
B=$PROFUSE_DATA_DIR/benchmarks/cafa6
for v in 0:2025-05-03 1:2025-12-04 2:2026-04-30; do
  profuse create-dataset --name cafa6_t${v%%:*} --goa-version ${v#*:} --go-version 2025-06-01 \
    --evidence-codes $CODES --protein-ids-file $B/superset.txt \
    --seq-sources $B/superset_sequences.fasta --max-workers 8
done
profuse create-split temporal --dataset cafa6_t0 --dataset-2 cafa6_t1 --dataset-3 cafa6_t2 \
  --output $PROFUSE_DATA_DIR/benchmarks/profuse-cafa6
```

Each GOA release is 10–21 GB compressed, so build it on a server. `create-dataset` streams each file
once through `gunzip | grep` to keep the lines with the requested evidence codes
(`raw/goa/release_<date>/goa_uniprot_all-<date>_filtered_by_<codes>.gaf`) and parses only those. The
filtered file is reused on later runs; the raw file can be deleted once it exists.

Use the benchmark with `dataset=profuse-cafa6`, or `dataset=cafa6` for the official data.
