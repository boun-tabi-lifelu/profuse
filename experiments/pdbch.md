# PDBch: StructGNN and Foldseek

The PDBch results of the paper: StructGNN, a
DeepFRI-style three-layer GAT on the 10 Å C-alpha contact map with one-hot (`model=structgnn`) or ESM-1b
(`model=structgnn_esm`) residue features, MFO, BPO and CCO with seeds 1-5, against the Foldseek structural baseline
with two transfer rules. The settings of the reported runs are in the paper guide,
[paper_reproduction.md](paper_reproduction.md): [StructGNN](paper_reproduction.md#structgnn-one-hot-esm-on-pdbch),
[Foldseek](paper_reproduction.md#alignment-baselines) and [PDBch scoring](paper_reproduction.md#evaluation). This page has the PDBch workflow, its scripts, and the Foldseek
baseline beyond the paper's runs (Hugging Face Hub artifacts, inference on new structures). All commands run from the
repository root with the environment of the paper guide ([Environment](paper_reproduction.md#environment), `WANDB_MODE=disabled`).

| | Setting |
|---|---|
| Data | `data/benchmarks/pdbch` (DeepFRI nrPDB-GO release with chain structures in `pdb/`); labels are used as released, without propagation; label spaces MFO / BPO / CCO = 489 / 1,943 / 320 terms |
| StructGNN | GAT, 3 layers of 512 (4 heads, concatenated), edges: C-alpha pairs closer than 10 Å (`edge_types: [eps_10.0]`), mean pooling, MLP head with one hidden layer of 512 (dropout 0.3); BCE |
| Optimisation | AdamW, lr 1e-3 for all aspects, weight decay 0, batch 32, at most 100 epochs, early stopping on the validation loss with patience 10 (best-`val_loss` checkpoint), seeds 1-5 |
| Foldseek | training chains of the aspect as the database, `k=300`, E-value 1e-3, sensitivity 9.5; transfer weights bit score × identity (`bitscore_identity`) or TM-score (`tm_score`) |
| Scoring | GO 2019-11-01, IA from the propagated PDBch training annotations, roots excluded, every test chain ([paper guide](paper_reproduction.md#evaluation)) |

`profuse download-dataset --benchmark pdbch` downloads the DeepFRI release into `data/benchmarks/pdbch`.

## ESM-1b residue embeddings (StructGNN (ESM) only)

Residue shards (`data/embeddings/pdb_esm1b`, `manifest.json` and `shard_*.pt`) from
`experiments/scripts/embed_pdbch_esm1b.sh`, then a memmap over all shards
(about 138 GB) whose index is re-keyed from PDBch file keys (`154L-A_1`)
to the dataset's record uids (`154l_A`):

```bash
E=data/embeddings/pdb_esm1b
python -c "from profuse.features.residue_store import ResidueMemmapStore as S; \
  S.build_from_shards(manifest_path='$E/manifest.json', out_dir='$E/memmap', base_name='embeddings')"
cp $E/memmap/embeddings_index.json $E/memmap/embeddings_index.filekey.json      # keep the file-keyed index
python -c "import json; from profuse.data.io.pdbch import normalize_pdbch_uid as u; p='$E/memmap/embeddings_index.json'; \
  m=json.load(open(p)); m['index']={u(k.rsplit('_',1)[0]): v for k, v in m['index'].items()}; json.dump(m, open(p, 'w'))"
```

Without the re-keyed index the loader finds no embedding for any chain and trains on zero features. Training
itself does not fail; `run_structgnn_esm_pdbch.sh` checks its log for `ids missing from index` and fails the run.

## StructGNN training

One wrapper per model, both over `experiments/scripts/run/train_and_benchmark_splits.sh`, each running the paper
guide's [StructGNN](paper_reproduction.md#structgnn-one-hot-esm-on-pdbch) command for every aspect in `ASPECTS` (default `MFO BPO CCO`) with seed `SEED` (default 1):

- `experiments/scripts/structgnn/run_structgnn_onehot_pdbch.sh`: StructGNN (One-hot).
- `experiments/scripts/structgnn/run_structgnn_esm_pdbch.sh`: StructGNN (ESM), reading the memmap [built above](#esm-1b-residue-embeddings-structgnn-esm-only) from
  `ESM_STORE` (default `data/embeddings/pdb_esm1b/memmap`) in `NUM_WORKERS` dataloader workers (default 8).

Both read PDBch from `PDBCH_DIR` (default `data/benchmarks/pdbch`) and Python from `PYTHON_BIN`; the GPU is chosen
with `CUDA_VISIBLE_DEVICES`. After training, each aspect is scored with `profuse benchmark run pdbch`, which is not the
paper's scoring; `--skip-benchmark` trains only. `--dry-run` prints the commands; appending `--cfg job` to a printed
training command prints its composed config, and `--train-override key=value` adds a Hydra override. The 30 reported
runs:

```bash
mkdir -p logs/pdbch
for kind in onehot esm; do for A in MFO BPO CCO; do for S in 1 2 3 4 5; do
  SEED=$S ASPECTS=$A bash experiments/scripts/structgnn/run_structgnn_${kind}_pdbch.sh --skip-benchmark \
    > logs/pdbch/structgnn_${kind}_pdbch_s${S}_${A,,}.log 2>&1
done; done; done
```

- Runs write `models/pdbch/<A>/structgnn_<kind>_pdbch_s<seed>_<a>/` (checkpoint, label map) and, at the end of
  training (`test=true`), the test predictions
  `predictions/pdbch/structgnn_<kind>/predictions_<A>_structgnn_<kind>_pdbch_s<seed>_<a>.csv`.
- The loader builds each chain's graph on first use and caches it in `$PDBCH_DIR/graphs/`. Concurrent runs on an empty
  cache would write the same files: run one job per aspect alone before starting the others.
- Several runs share a GPU: the reported runs used three per GPU (48 GB). torch uses every core by default, so set
  `OMP_NUM_THREADS` (e.g. 8) per run. StructGNN (ESM) reads the residue memmap in 8 dataloader workers
  (about 6 it/s instead of 0.35-0.7 it/s) and read a local copy of the memmap (`ESM_STORE` can point to one).

## Foldseek baseline

`FoldseekBaseline` (`baseline=foldseek`) searches the test structures against the training structures with Foldseek
and transfers the GO terms of the structural neighbours, as the sequence baselines (`diamond`, `mmseqs2`, `blast`) do
with sequence hits. For PDBch it stages the training and query structures from the dataset records (symlinks in
`<work_dir>/foldseek_train_structs` and `<work_dir>/foldseek_query_structs`) and builds the Foldseek database on the
training split of the aspect.

- The paper's two transfer rules are `baseline.scoring_scheme=bitscore_identity` (bit score × identity) and
  `baseline.scoring_scheme=tm_score`, which weights each hit by Foldseek's `alntmscore` whatever `similarity_metric`
  is; the paper ran both with `similarity_metric=pident`. `best_hit` (the config default) transfers the terms of the
  best hit only.
- Foldseek must be on `PATH` (or set `baseline.foldseek_exe`); the paper ran Foldseek `10.941cd33`.

### The paper's runs

`experiments/scripts/foldseek/run_foldseek_pdbch.sh <scheme> [ASPECT ...] [-- Hydra overrides]` runs the paper
guide's [Foldseek](paper_reproduction.md#alignment-baselines) command for each aspect (all three by default; `PDBCH_DIR`, `PYTHON_BIN`, the Foldseek executable
from `FOLDSEEK`, default `foldseek`; `DRY_RUN=1` prints the commands, `-- --cfg job` the composed configs):

```bash
for scheme in bitscore_identity tm_score; do bash experiments/scripts/foldseek/run_foldseek_pdbch.sh $scheme; done
```

Train/eval writes the Foldseek database, the staged structures and the search results to
`models/pdbch/<A>/foldseek_<scheme>_pdbch_<a>/` (`baseline.work_dir`) and the test predictions to
`predictions/pdbch/foldseek_<scheme>/predictions_<A>_foldseek.csv`.

### Hugging Face Hub artifacts and inference on new structures

The commands below use the variables of the paper guide's [Foldseek](paper_reproduction.md#alignment-baselines) command:

```bash
A=MFO; a=mfo
PDBCH=data/benchmarks/pdbch
SCHEME=bitscore_identity                       # bitscore_identity | tm_score
EXP=foldseek_${SCHEME}_pdbch_$a; RUN=models/pdbch/$A/$EXP
FS="baseline.scoring_scheme=$SCHEME baseline.k=300 baseline.e_value=1e-3 baseline.foldseek_sensitivity=9.5 \
  baseline.structure_suffix=.pdb baseline.similarity_metric=pident"
```

**Push the database to the Hub.** To reuse a trained database elsewhere, add the Hub options to the train/eval run:

```bash
HF_ORG=your-org; HF_TOKEN=...
python -m profuse.baseline mode=train_eval baseline=foldseek dataset=pdb dataset.source=$PDBCH dataset.aspect=$A \
  exp_name=$EXP $FS baseline.work_dir=$RUN dataset.label_map_path=$RUN/label_map_$A.json hydra.run.dir=$RUN \
  baseline.push_to_hub=true baseline.hub_repo_id=$HF_ORG/pdbch_foldseek_${SCHEME}_$a baseline.hub_private=true \
  baseline.hub_token=$HF_TOKEN output_dir=predictions/pdbch/foldseek_$SCHEME
```

**Inference with a local database.** Inference is structure-based: provide a flat directory of query structures named
`<query_uid><structure_suffix>`, e.g. `Q12345.pdb` or `1abc_A.pdb`. With a trained Foldseek database and
`train_records.pkl` in `$RUN`:

```bash
QUERY_DIR=/absolute/path/to/query_structures
python -m profuse.baseline mode=inference baseline=foldseek dataset=pdb dataset.source=$PDBCH dataset.aspect=$A \
  dataset.dataset_name=pdbch exp_name=${EXP}_inference $FS baseline.work_dir=$RUN \
  baseline.query_input_dir=$QUERY_DIR output_dir=predictions/pdbch/${EXP}_inference
```

- Add `dataset.fasta_path=/path/to/query.fasta` to also load the query sequences into the in-memory `ProteinDataset`.
- Change `baseline.structure_suffix` if the query files are `.cif`, `.mmcif` or another consistent suffix.
- If `$RUN` has no database yet, the same command builds it from the PDBch training split first, as long as
  `dataset=pdb` points at the benchmark directory.

**Inference from the Hub** instead of a local `baseline.work_dir`:

```bash
python -m profuse.baseline mode=inference baseline=foldseek baseline.load_from_hub=true \
  baseline.hub_repo_id=$HF_ORG/pdbch_foldseek_${SCHEME}_$a baseline.hub_token=$HF_TOKEN \
  dataset=pdb dataset.source=$PDBCH dataset.aspect=$A dataset.dataset_name=pdbch $FS \
  baseline.query_input_dir=$QUERY_DIR output_dir=predictions/pdbch/${EXP}_inference
```

Inference writes `<output_dir>/predictions_<ASPECT>_foldseek.csv`, with an incremented file name if that file exists.

## Scoring

Scoring uses GO 2019-11-01, IA from the PDBch training annotations, no root terms, and counts every test chain. The
views are All, `seq_30` (1,717 test chains below 30% sequence identity to training) and `struct_tm50` (667 test
chains whose best Foldseek TM-score to any training chain, normalised by the test chain, is below 0.5; 421 of them
have no hit at all). [data/pdbch_test_manifest.csv](data/pdbch_test_manifest.csv) holds both subsets, one row per
test chain.

```bash
PDBCH=data/benchmarks/pdbch
GO19=data/raw/go/2019-11-01/go-basic.obo      # https://release.geneontology.org/2019-11-01/ontology/go-basic.obo
P=pdbch_scoring
python experiments/scripts/paper/build_pdbch_scoring.py inputs --pdbch $PDBCH --go-obo $GO19 --out $P   # ground truth and IA
profuse evaluate $P/test_annotations.tsv $PRED --go-obo $GO19 --ia-file $P/IA_pdbch_train.txt \
  --test-subset-manifest experiments/data/pdbch_test_manifest.csv --test-subset seq_30 --test-subset struct_tm50 \
  --th-step 0.001 --exclude-generic True --allow-orphans False --n-cpu 4 --save-dir results/pdbch/$EXP/$A
```

For a [StructGNN run](#structgnn-training), `$PRED` is
`predictions/pdbch/structgnn_<kind>/predictions_${A}_structgnn_<kind>_pdbch_s${S}_$a.csv`; for Foldseek,
`predictions/pdbch/foldseek_<scheme>/predictions_${A}_foldseek.csv`. The tables report the mean and standard deviation
over the five seeds of each StructGNN configuration. The paper guide's
[Evaluation (PDBch)](paper_reproduction.md#evaluation) has the scoring inputs in detail and the variant that scores
a subset as a separate run, which is worth it for BPO (1.5-2 h per view on one core).

**Rebuilding the structural-novelty subset.** `struct_tm50` comes from a Foldseek search of the test structures
against the training structures with the baseline's settings:

```bash
profuse create-split structural_similarity --dataset $PDBCH --dataset-partition test \
  --dataset-similarity-partition train --structures-dir $PDBCH/pdb --thresholds 0.5 --foldseek-k 300 \
  --output data/benchmarks/pdbch_structural_novelty
```

`python experiments/scripts/paper/build_pdbch_scoring.py novelty --pdbch $PDBCH --out $P` runs the same search and
also writes the subset ground truth for separate runs.
