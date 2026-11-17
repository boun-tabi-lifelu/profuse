# Training Alignment-Based Baselines

Alignment-based baselines predict the GO terms of a query protein from the annotated training proteins it aligns to:

1. A database is built from the training proteins and their GO annotations.
2. Each query is aligned against the database, and the top `k` hits are kept.
3. Each GO term carried by a hit is scored from the hits that carry it (the scoring scheme).

`profuse/baseline.py` runs these k-nearest-neighbour baselines with BLAST (`blastp`), DIAMOND or MMseqs2. Their
configs are in `profuse/conf/baseline/` (`blast.yaml`, `diamond.yaml`, `mmseqs2.yaml`; `default.yaml` is MMseqs2).

## Pipeline and components

1. **Dataset loading.** The train, validation and test splits of `dataset.dataset_name` are loaded and restricted to
   `dataset.aspect`. Without a test split, the validation split is predicted; without either, 10% of the training
   proteins are held out at random.
2. **Database build.** The training sequences are written to `<work_dir>/<db_basename>.fasta`, the tool's database is
   built at `<work_dir>/<db_basename>`, and the training annotations are saved to `<work_dir>/train_records.pkl`.
3. **Search.** The queries are aligned against the database. Hits are restricted to training proteins, filtered by
   `e_value` and `coverage_threshold`, and reduced to one per training protein (its highest-bitscore alignment).
4. **Scoring.** The scoring scheme turns the hits into GO term scores.
5. **Output.** The scores are saved as a CSV with the columns `protein_id,go_term_id,score`.

Code:

- `profuse/baseline.py`: entry point; builds the database and predicts (`mode=train_eval`), or predicts with an
  existing database (`mode=inference`).
- `ProteinDatasetManager` (`profuse/data/dataset_manager.py`): loads the benchmark splits, protein sequences and GO
  annotations.
- `profuse/models/baselines/`: `blast.py`, `diamond.py` and `mmseqs2.py` wrap the tools; `factory.py` builds a
  baseline from its config; `scoring.py` defines the scoring schemes.

## Scoring schemes

For a query, let `K` be its hits and `K(q)` the hits whose training protein is annotated with term `q`. For a hit,
`ID = pident / 100`, `qID = ID * alnlen / qlen`, `tID = ID * alnlen / slen` and `aID = ID`. The schemes S1–S11
follow Zhang & Freddolino (2024), *Briefings in Bioinformatics* 25(4).

| `scoring_scheme` | Score of term `q` |
|---|---|
| `best_hit` | 1.0 for every term of the first hit |
| `bitscore` (S1) | `Σ_{K(q)} bitscore / Σ_K bitscore` |
| `bitscore_identity` (S2, config default) | `Σ_{K(q)} bitscore * ID / Σ_K bitscore * ID` |
| `query_norm_identity`, `template_norm_identity`, `aligned_norm_identity`, `identity` (S3–S6) | `Σ_{K(q)} x / Σ_K x` with `x` = qID, tID, aID, ID |
| `template_frequency` (S7) | `|K(q)| / |K|` |
| `max_query_norm_identity`, `max_template_norm_identity`, `max_aligned_norm_identity`, `max_identity` (S8–S11) | `max_{K(q)} x` with `x` = qID, tID, aID, ID |
| `tm_score`, `max_tm_score` (S12, S13; Foldseek only) | TM-score in the form of S1, or its maximum |

## Example 1: DIAMOND on CAFA3

```bash
export PROFUSE_DATA_DIR=~/profuse/profuse_data/   # benchmarks and raw data
export TMPDIR=/tmp/profuse_tmp_$$                  # intermediate alignment files
mkdir -p $TMPDIR
trap "rm -rf $TMPDIR" EXIT

python profuse/baseline.py \
    baseline.baseline_type=diamond \
    baseline.scoring_scheme=bitscore \
    dataset.aspect=MFO \
    baseline.num_workers=20 \
    dataset.dataset_name=cafa3 \
    dataset.go_obo_path=go.obo \
    exp_name=diamond \
    mode=train_eval \
    baseline.work_dir=models/cafa3/MFO/diamond \
    output_dir=predictions/cafa3/diamond

profuse benchmark run cafa3 \
    predictions/cafa3/diamond/predictions_MFO_diamond.csv \
    --n-cpu 8 \
    --go-obo $PROFUSE_DATA_DIR/benchmarks/cafa3/go.obo \
    --save-dir results/cafa3/diamond/mfo/
```

| Override | Meaning |
|---|---|
| `baseline.baseline_type` | alignment tool: `blast`, `diamond` or `mmseqs2` |
| `baseline.scoring_scheme` | scoring scheme (above) |
| `baseline.num_workers` | parallel threads for the search |
| `baseline.work_dir` | database directory (`database.dmnd` for DIAMOND, `train_records.pkl`); reused by `mode=inference` |
| `dataset.aspect` | GO aspect: `MFO`, `BPO` or `CCO`; the dataset is restricted to proteins annotated in this aspect |
| `dataset.dataset_name` | benchmark under `$PROFUSE_DATA_DIR/benchmarks/<dataset_name>/` |
| `dataset.go_obo_path` | GO ontology used for annotation propagation, relative to the dataset directory or absolute |
| `mode` | `train_eval`: build the database from the training split and predict the test split; `inference`: predict the sequences in `dataset.fasta_path` |
| `exp_name` | experiment name; part of the default `work_dir`, `models/<dataset_name>/<aspect>/<exp_name>/` |
| `output_dir` | directory of `predictions_<aspect>_<baseline_type>.csv` (default: `work_dir`); an existing file is kept and a suffix `_1`, `_2`, ... is added |

In `mode=inference`, a `work_dir` without `train_records.pkl` is first built from the training split of
`dataset.dataset_name`. To reuse a database, run `mode=inference` with the same `work_dir`:

```bash
python profuse/baseline.py mode=train_eval baseline.work_dir=models/cafa3/MFO/diamond ...
python profuse/baseline.py mode=inference baseline.work_dir=models/cafa3/MFO/diamond ...
```

`profuse benchmark run` loads the CAFA3 test annotations, propagates GO terms over the ontology, computes the CAFA
metrics (Fmax, Smin, AUPR) and writes to `--save-dir`:

- `metrics_best.csv`: the metrics at their optimal thresholds;
- `metrics_full.csv`: precision, recall and F-measure at every threshold.

The prediction file has one row per predicted (protein, GO term) pair:

```text
protein_id,go_term_id,score
T99990000043,GO:0003677,0.95
T99990000043,GO:0003824,0.87
T99990000043,GO:0016787,0.78
...
```

## Configuration

Defaults in `profuse/conf/baseline/`:

| Key | `blast.yaml` | `diamond.yaml` | `mmseqs2.yaml` |
|---|---|---|---|
| `scoring_scheme` | `bitscore_identity` | `bitscore_identity` | `bitscore_identity` |
| `k` | 500 | 25 | 300 |
| `e_value` | 10 | 0.001 | 1e-3 |
| `coverage_threshold` | null | null | null |
| `sensitivity` | – | `sensitive` | `sensitive` |
| executable | `blast_exe: blastp` | `diamond_exe: diamond` | `mmseqs_exe: mmseqs` |
| `num_workers` | 20 | 20 | 20 |

All three set `work_dir: models/${dataset.dataset_name}/${dataset.aspect}/${exp_name}/`, `db_basename: database`,
`hub_repo_prefix: ${env.HF_HUB_REPO_PREFIX}` and the `hub_*` options below.

- `k`: maximum number of hits per query (`-max_target_seqs` for BLAST, `--max-target-seqs` for DIAMOND,
  `--max-seqs` for MMseqs2).
- `e_value`: E-value cutoff (`-evalue`, `--evalue`, `-e`).
- `coverage_threshold`: minimum query coverage of a hit as a fraction; null keeps all hits.
- `sensitivity` for DIAMOND: `default` (no mode flag), `fast`, `mid-sensitive`, `sensitive`, `more-sensitive`,
  `very-sensitive`, `ultra-sensitive`. For MMseqs2 (`-s`): `fast` (1.0), `mid-sensitive` (4.0), `sensitive` (5.7),
  `more-sensitive` (7.5), `ultra-sensitive` (10), or a number.

The tools are called as follows (DIAMOND with `diamond.yaml`, MMseqs2 with `mmseqs2.yaml`):

```bash
diamond makedb --in <work_dir>/database.fasta --db <work_dir>/database
diamond blastp --query <queries.fasta> --db <work_dir>/database --out <result.tsv> --outfmt 6 \
    --evalue 0.001 --max-target-seqs 25 --sensitive --threads 20

mmseqs createdb <work_dir>/database.fasta <work_dir>/database
mmseqs createdb <queries.fasta> <query_db>
mmseqs search <query_db> <work_dir>/database <result_db> <tmp> -e 0.001 -s 5.7 --max-seqs 300 --threads 20
mmseqs convertalis <query_db> <work_dir>/database <result_db> <result.tsv> \
    --format-output "query,target,evalue,bits,qcov,pident,qlen,tlen,alnlen" --threads 20
```

## Example 2: MMseqs2 on CAFA5

```bash
python profuse/baseline.py \
    baseline.baseline_type=mmseqs2 \
    baseline.scoring_scheme=bitscore_identity \
    dataset.aspect=MFO \
    baseline.num_workers=32 \
    dataset.dataset_name=cafa5 \
    dataset.go_obo_path=go.obo \
    exp_name=mmseqs2 \
    mode=train_eval \
    baseline.work_dir=models/cafa5/MFO/mmseqs2 \
    baseline.sensitivity=sensitive \
    baseline.k=50 \
    output_dir=predictions/cafa5/mmseqs2

profuse benchmark run cafa5 \
    predictions/cafa5/mmseqs2/predictions_MFO_mmseqs2.csv \
    --n-cpu 16 \
    --go-obo $PROFUSE_DATA_DIR/benchmarks/cafa5/go.obo \
    --save-dir results/cafa5/mmseqs2/mfo/
```

## All three aspects

```bash
BASELINE="diamond"  # or mmseqs2, blast
DATASET="cafa3"

for ASPECT in MFO BPO CCO; do
    python profuse/baseline.py \
        baseline.baseline_type=$BASELINE \
        baseline.scoring_scheme=bitscore_identity \
        dataset.aspect=$ASPECT \
        baseline.num_workers=20 \
        dataset.dataset_name=$DATASET \
        dataset.go_obo_path=go.obo \
        exp_name=$BASELINE \
        mode=train_eval \
        baseline.work_dir=models/$DATASET/$ASPECT/$BASELINE \
        output_dir=predictions/$DATASET/$BASELINE

    profuse benchmark run $DATASET \
        predictions/$DATASET/$BASELINE/predictions_${ASPECT}_${BASELINE}.csv \
        --n-cpu 8 \
        --go-obo $PROFUSE_DATA_DIR/benchmarks/$DATASET/go.obo \
        --save-dir results/$DATASET/$BASELINE/${ASPECT,,}/
done
```

## Hugging Face Hub artifacts

`mode=train_eval` can push the baseline artifacts to the Hub:

```bash
profuse baseline \
    mode=train_eval \
    baseline=mmseqs2 \
    dataset.dataset_name=cafa5 \
    dataset.aspect=MFO \
    exp_name=mmseqs2_cafa5_mfo \
    baseline.push_to_hub=true \
    baseline.hub_repo_id=your-org/profuse-cafa5-mfo-mmseqs2 \
    baseline.hub_private=true \
    baseline.hub_token=${HF_TOKEN}
```

`mode=inference` can load it from the Hub:

```bash
profuse baseline \
    mode=inference \
    baseline=mmseqs2 \
    baseline.load_from_hub=true \
    baseline.hub_repo_id=your-org/profuse-cafa5-mfo-mmseqs2 \
    dataset.fasta_path=data/queries.fasta \
    output_dir=predictions/mmseqs2_hf
```

- `baseline.hub_repo_id` selects the repository. If it is unset, the repository is
  `<hub_repo_prefix>/<dataset_name>_<baseline_type>`.
- `baseline.hub_revision`, `baseline.hub_cache_dir` and `baseline.hub_local_files_only` pin a revision or load
  offline.

## Troubleshooting

- `ValueError: Training database not found and cfg.dataset.dataset_name is not set.` (`mode=inference`): run
  `mode=train_eval` with the same `work_dir` first, or set `dataset.dataset_name` so that the database is built.
- `FileNotFoundError` for `diamond`, `mmseqs` or `blastp`: install the tool or give its path, e.g.
  `baseline.diamond_exe=/usr/local/bin/diamond` (likewise `mmseqs_exe`, `blast_exe`).
- Slow search: increase `baseline.num_workers` or use a less sensitive `baseline.sensitivity`.

Baseline predictions can be combined with neural models; see [Training Ensemble Models](ensemble_training.md).
