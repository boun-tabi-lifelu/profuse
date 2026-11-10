# StructGNN and Foldseek on PDBch

The PDBch results of the paper (supplementary structure table and the main-text PDBch paragraph): StructGNN, a
DeepFRI-style three-layer GAT on the 10 Å C-alpha contact map with one-hot (`model=structgnn`) or ESM-1b
(`model=structgnn_esm`) residue features, MFO, BPO and CCO with seeds 1-5, against the Foldseek baseline with two
transfer rules. This page is the PDBch part of the paper's reproduction guide
([experiments/paper_reproduction.md](../paper_reproduction.md), Sections 3.9, 5 and 6); all commands run from the
repository root on branch `paper/reproduction` with the environment of its Section 1 (`WANDB_MODE=disabled`).

Sources: `outputs/deepfri_pdbch_seeds/train_job.sh` (training), `run_foldseek.sh` (Foldseek), `code_state.txt` (code of
the runs: `main` at `fd86240` plus the uncommitted 10 Å-edge configs and the `StructureDataset` label fix, both on this
branch) and the `.hydra/` overrides of `models/pdbch/<A>/deepfri_{struct,esm1b}_eps10_pdbch_<a>_s<N>` and
`models/pdbch/<A>/foldseek_{bitscore_identity,tm_score}_pdbch_<a>`.

| | Setting |
|---|---|
| Data | `data/benchmarks_dep/PDBch` (DeepFRI nrPDB-GO release with chain structures in `pdb/`), no `go-basic.obo` beside it, so labels are not propagated at load time; label spaces MFO / BPO / CCO = 489 / 1,943 / 320 terms |
| StructGNN | GAT, 3 layers of 512 (4 heads, concatenated), edges: C-alpha pairs closer than 10 Å (`edge_types: [eps_10.0]`), mean pooling, MLP head with one hidden layer of 512 (dropout 0.3); BCE |
| Optimisation | AdamW, lr 1e-3 for all aspects, weight decay 0, batch 32, at most 100 epochs, early stopping on the validation loss with patience 10 (best-`val_loss` checkpoint), seeds 1-5 |
| Foldseek | training chains of the aspect as the database, `k=300`, E-value 1e-3, sensitivity 9.5; transfer weights bit score × identity (`bitscore_identity`) or TM-score (`tm_score`) |
| Scoring | GO 2019-11-01, IA from the propagated PDBch training annotations, roots excluded, every test chain ([paper guide, Section 5](../paper_reproduction.md#5-evaluation)) |

Names at run time: `model=deepfri` / `deepfri_esm` with the uncommitted 10 Å edges are `structgnn` / `structgnn_esm`
here; run and prediction directories `deepfri_struct_eps10` / `deepfri_esm1b_eps10` are `structgnn_onehot` /
`structgnn_esm` below.

## 1. ESM-1b residue embeddings (StructGNN (ESM) only)

Residue shards (`data/embeddings/pdb_esm1b`, `manifest.json` and `shard_*.pt`) from
`experiments/scripts/embed_pdb_esm.sh`, then a memmap over all shards (`outputs/deepfri_pdbch_seeds/build_memmap.py`,
about 138 GB) whose index is re-keyed from PDBch file keys (`154L-A_1`) to the dataset's record uids (`154l_A`):

```bash
E=data/embeddings/pdb_esm1b
python -c "from profuse.features.residue_store import ResidueMemmapStore as S; \
  S.build_from_shards(manifest_path='$E/manifest.json', out_dir='$E/memmap', base_name='embeddings')"
cp $E/memmap/embeddings_index.json $E/memmap/embeddings_index.filekey.json      # keep the file-keyed index
python -c "import json; from profuse.data.io.pdbch import normalize_pdbch_uid as u; p='$E/memmap/embeddings_index.json'; \
  m=json.load(open(p)); m['index']={u(k.rsplit('_',1)[0]): v for k, v in m['index'].items()}; json.dump(m, open(p, 'w'))"
```

The invocation that wrote the shards (2026-02-24) was not recorded; `embed_pdb_esm.sh` is the repository's script for
them. Without the re-keyed index the loader finds no embedding for any chain and trains on zero features; `train.sh`
does not check this, so look for `ids missing from index` in the training log.

## 2. StructGNN training

`train.sh <onehot|esm> <ASPECT> <seed>` runs one model; it is the command of the paper guide's Section 3.9 (paths from
the environment variables `PDBCH`, default `data/benchmarks_dep/PDBch`, and `ESM_STORE`, default
`data/embeddings/pdb_esm1b/memmap`; GPU from `CUDA_VISIBLE_DEVICES`). The 30 reported runs:

```bash
mkdir -p logs/structgnn_pdbch
for kind in onehot esm; do for A in MFO BPO CCO; do for S in 1 2 3 4 5; do
  experiments/structgnn_pdbch/train.sh $kind $A $S > logs/structgnn_pdbch/structgnn_${kind}_pdbch_${A,,}_s$S.log 2>&1
done; done; done
```

- Runs write `models/pdbch/<A>/structgnn_<kind>_pdbch_<a>_s<seed>/` and, at the end of training (`test=true`), the test
  predictions `predictions/pdbch/structgnn_<kind>/predictions_<A>_structgnn_<kind>_pdbch_<a>_s<seed>.csv`.
- The loader builds each chain's graph on first use and caches it in `$PDBCH/graphs/`. Concurrent runs on an empty
  cache would write the same files, so the reported runs built all graphs of each aspect first
  (`outputs/deepfri_pdbch_seeds/prebuild_graphs.py`, not in the repository); running one job per aspect alone before
  starting the others does the same.
- The reported runs used three runs per GPU (48 GB); StructGNN (ESM) reads the residue memmap in 8 dataloader workers
  (about 6 it/s instead of 0.35-0.7 it/s) and read a local copy of the memmap (`ESM_STORE` can point to one).

## 3. Foldseek

`run_foldseek.sh <scheme> [ASPECT ...]` runs the baseline of the paper guide's Section 6 for each aspect (all three by
default; Foldseek executable from `FOLDSEEK`, default `foldseek` on `PATH`):

```bash
for scheme in bitscore_identity tm_score; do experiments/structgnn_pdbch/run_foldseek.sh $scheme; done
```

Predictions: `predictions/pdbch/foldseek_<scheme>/predictions_<A>_foldseek.csv`; database and search results in
`models/pdbch/<A>/foldseek_<scheme>_pdbch_<a>/`. The paper ran Foldseek `10.941cd33`.

## 4. Scoring

Every prediction file above is scored with the PDBch commands of the paper guide,
[Section 5 (PDBch)](../paper_reproduction.md#5-evaluation): the full test set with the `seq_30` view, and the 667-chain
TM-score < 0.5 view as a separate run on its subset ground truth. The tables report the mean and standard deviation
over the five seeds of each StructGNN configuration.

## 5. What was checked

- **Composition.** `train.sh <kind> <A> 1 --cfg job` and `run_foldseek.sh <scheme> <A> -- --cfg job`, for both kinds,
  both schemes and the three aspects, compose; each composed `model`, `optimizer`, `objective`, `trainer`,
  `callbacks`, `dataset`, `seed`, `scheduler`, `test`, `mode` and `baseline` section equals that of the reported
  seed-1 run (`.hydra/config.yaml`) apart from paths, run names and the encoder's `source_tag` (a name).
- **ESM-1b index.** The re-keying command applied to the stored file-keyed index
  (`memmap/embeddings_index.filekey.json`) gives the stored uid-keyed index (36,633 chains; the stored file also has a
  `note` field).
- No model was trained and Foldseek was not run here.

Not reproducible or not found: the invocation that wrote the ESM-1b shards; the graph pre-build script and the
scripts that built the PDBch scoring inputs (`outputs/deepfri_pdbch_seeds/`; see the paper guide).
