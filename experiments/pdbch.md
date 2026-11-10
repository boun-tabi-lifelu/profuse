# PDBch: StructGNN and Foldseek

The PDBch results of the paper (supplementary structure table and the main-text PDBch paragraph): StructGNN, a
DeepFRI-style three-layer GAT on the 10 Å C-alpha contact map with one-hot (`model=structgnn`) or ESM-1b
(`model=structgnn_esm`) residue features, MFO, BPO and CCO with seeds 1-5, against the Foldseek structural baseline
with two transfer rules. The settings of the reported runs are in the paper guide,
[paper_reproduction.md](paper_reproduction.md), [Section 3.9](paper_reproduction.md#39-structgnn-one-hot-esm-on-pdbch)
(StructGNN) and [Section 6](paper_reproduction.md#6-alignment-baselines) (Foldseek); PDBch scoring is its
[Section 5](paper_reproduction.md#5-evaluation). This page has the PDBch workflow, its scripts, and the Foldseek
baseline beyond the paper's runs (Hugging Face Hub artifacts, inference on new structures). All commands run from the
repository root with the environment of the paper guide's Section 1 (`WANDB_MODE=disabled`).

Sources: `outputs/deepfri_pdbch_seeds/train_job.sh` (training), `run_foldseek.sh` (Foldseek), `code_state.txt` (code
of the runs: `main` at `fd86240` plus the uncommitted 10 Å-edge configs and the `StructureDataset` label fix, both in
this repository) and the `.hydra/` overrides of `models/pdbch/<A>/deepfri_{struct,esm1b}_eps10_pdbch_<a>_s<N>` and
`models/pdbch/<A>/foldseek_{bitscore_identity,tm_score}_pdbch_<a>`.

| | Setting |
|---|---|
| Data | `data/benchmarks_dep/PDBch` (DeepFRI nrPDB-GO release with chain structures in `pdb/`), no `go-basic.obo` beside it, so labels are not propagated at load time; label spaces MFO / BPO / CCO = 489 / 1,943 / 320 terms |
| StructGNN | GAT, 3 layers of 512 (4 heads, concatenated), edges: C-alpha pairs closer than 10 Å (`edge_types: [eps_10.0]`), mean pooling, MLP head with one hidden layer of 512 (dropout 0.3); BCE |
| Optimisation | AdamW, lr 1e-3 for all aspects, weight decay 0, batch 32, at most 100 epochs, early stopping on the validation loss with patience 10 (best-`val_loss` checkpoint), seeds 1-5 |
| Foldseek | training chains of the aspect as the database, `k=300`, E-value 1e-3, sensitivity 9.5; transfer weights bit score × identity (`bitscore_identity`) or TM-score (`tm_score`) |
| Scoring | GO 2019-11-01, IA from the propagated PDBch training annotations, roots excluded, every test chain ([paper guide, Section 5](paper_reproduction.md#5-evaluation)) |

Names at run time: `model=deepfri` / `deepfri_esm` with the uncommitted 10 Å edges are `structgnn` / `structgnn_esm`
here; run and prediction directories `deepfri_struct_eps10` / `deepfri_esm1b_eps10` are `structgnn_onehot` /
`structgnn_esm` below. `profuse download-dataset --benchmark pdbch` downloads the DeepFRI release into
`data/benchmarks/pdbch`; the paper's runs read the copy without `go-basic.obo` above.

## 1. ESM-1b residue embeddings (StructGNN (ESM) only)

Residue shards (`data/embeddings/pdb_esm1b`, `manifest.json` and `shard_*.pt`) from
`experiments/scripts/embed_pdbch_esm1b.sh`, then a memmap over all shards
(`outputs/deepfri_pdbch_seeds/build_memmap.py`, about 138 GB) whose index is re-keyed from PDBch file keys (`154L-A_1`)
to the dataset's record uids (`154l_A`):

```bash
E=data/embeddings/pdb_esm1b
python -c "from profuse.features.residue_store import ResidueMemmapStore as S; \
  S.build_from_shards(manifest_path='$E/manifest.json', out_dir='$E/memmap', base_name='embeddings')"
cp $E/memmap/embeddings_index.json $E/memmap/embeddings_index.filekey.json      # keep the file-keyed index
python -c "import json; from profuse.data.io.pdbch import normalize_pdbch_uid as u; p='$E/memmap/embeddings_index.json'; \
  m=json.load(open(p)); m['index']={u(k.rsplit('_',1)[0]): v for k, v in m['index'].items()}; json.dump(m, open(p, 'w'))"
```

The invocation that wrote the shards (2026-02-24) was not recorded; `embed_pdbch_esm1b.sh` is the repository's script
for them. Without the re-keyed index the loader finds no embedding for any chain and trains on zero features; the
training script does not check this, so look for `ids missing from index` in the training log.

## 2. StructGNN training

One wrapper per model, both over `experiments/scripts/run/train_and_benchmark_splits.sh`, each running the paper
guide's Section 3.9 command for every aspect in `ASPECTS` (default `MFO BPO CCO`) with seed `SEED` (default 1):

- `experiments/scripts/structgnn/run_structgnn_onehot_pdbch.sh`: StructGNN (One-hot).
- `experiments/scripts/structgnn/run_structgnn_esm_pdbch.sh`: StructGNN (ESM), reading the memmap of Section 1 from
  `ESM_STORE` (default `data/embeddings/pdb_esm1b/memmap`) in `NUM_WORKERS` dataloader workers (default 8).

Both read PDBch from `PDBCH_DIR` (default `data/benchmarks_dep/PDBch`) and Python from `PYTHON_BIN`; the GPU is chosen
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
  cache would write the same files, so the reported runs built all graphs of each aspect first
  (`outputs/deepfri_pdbch_seeds/prebuild_graphs.py`, not in the repository); running one job per aspect alone before
  starting the others does the same.
- The reported runs used three runs per GPU (48 GB); StructGNN (ESM) reads the residue memmap in 8 dataloader workers
  (about 6 it/s instead of 0.35-0.7 it/s) and read a local copy of the memmap (`ESM_STORE` can point to one).

## 3. Foldseek baseline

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

### 3.1 The paper's runs

`experiments/scripts/foldseek/run_foldseek_pdbch.sh <scheme> [ASPECT ...] [-- Hydra overrides]` runs the paper
guide's Section 6 command for each aspect (all three by default; `PDBCH_DIR`, `PYTHON_BIN`, the Foldseek executable
from `FOLDSEEK`, default `foldseek`; `DRY_RUN=1` prints the commands, `-- --cfg job` the composed configs):

```bash
for scheme in bitscore_identity tm_score; do bash experiments/scripts/foldseek/run_foldseek_pdbch.sh $scheme; done
```

Train/eval writes the Foldseek database, the staged structures and the search results to
`models/pdbch/<A>/foldseek_<scheme>_pdbch_<a>/` (`baseline.work_dir`) and the test predictions to
`predictions/pdbch/foldseek_<scheme>/predictions_<A>_foldseek.csv`.

### 3.2 Hugging Face Hub artifacts and inference on new structures

The commands below use the variables of the paper guide's Section 6 command:

```bash
A=MFO; a=mfo
PDBCH=data/benchmarks_dep/PDBch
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

## 4. Scoring

Every prediction file above is scored with the PDBch commands of the paper guide,
[Section 5 (PDBch)](paper_reproduction.md#5-evaluation): `experiments/scripts/paper/build_pdbch_scoring.py` builds the
ground truth, IA and subset manifests, then the full test set is scored with the `seq_30` view, and the 667-chain
TM-score < 0.5 view as a separate run on its subset ground truth. For a StructGNN run of Section 2, `$PRED` is
`predictions/pdbch/structgnn_<kind>/predictions_${A}_structgnn_<kind>_pdbch_s${S}_$a.csv`; for Foldseek,
`predictions/pdbch/foldseek_<scheme>/predictions_${A}_foldseek.csv`. The tables report the mean and standard deviation
over the five seeds of each StructGNN configuration.

## 5. What was checked

- **Composition.** The training commands that `run_structgnn_{onehot,esm}_pdbch.sh --dry-run` prints and the
  commands of `run_foldseek_pdbch.sh`, with `--cfg job` appended, compose for both kinds, both schemes and the three
  aspects; each composed `model`, `optimizer`, `objective`, `trainer`, `callbacks`, `dataset`, `seed`, `scheduler`,
  `test`, `mode` and `baseline` section equals that of the reported seed-1 run (`.hydra/config.yaml`) apart from
  paths, run names and the encoder's `source_tag` (a name). The Hub and inference commands of Section 3.2 compose.
- **ESM-1b index.** The re-keying command applied to the stored file-keyed index
  (`memmap/embeddings_index.filekey.json`) gives the stored uid-keyed index (36,633 chains; the stored file also has a
  `note` field).
- No model was trained and Foldseek was not run here.

Not reproducible or not found: the invocation that wrote the ESM-1b shards; the graph pre-build script
(`outputs/deepfri_pdbch_seeds/prebuild_graphs.py`). The scripts that built the PDBch scoring inputs are ported as
`build_pdbch_scoring.py` (paper guide, Section 5).
