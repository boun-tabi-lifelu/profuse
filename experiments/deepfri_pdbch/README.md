# StructGNN (DeepFRI) on PDBch: structure-only vs ESM-1b, Foldseek, structural novelty

Five seeds of a DeepFRI-style GNN with one-hot (`deepfri`) or ESM-1b (`deepfri_esm`) residue features on PDBch
(MFO, BPO, CCO), the Foldseek baseline, and their scores with the evaluation protocol of the paper's main tables. These
are the results in the v6 supplement (Section "Structure-Based Models on PDBch", Table S27, Figure S3 panel b) and in the
PDBch paragraph of the main text.

## Setup

- **Models.** Three-layer GAT (512 × 4 heads, concatenated layers, mean pooling) on the DeepFRI contact map:
  C-alpha pairs closer than 10 Å (`edge_types: [eps_10.0]`, both configs). One-hot vs ESM-1b node features is the only
  difference between the two models. AdamW 1e-3, batch 32, at most 100 epochs, early stopping on the validation loss
  (patience 10), seeds 1-5.
- **Labels.** The original PDBch annotations (489 MFO, 1,943 BPO, 320 CCO terms), not propagated when the dataset is
  loaded: the PDBch directory has no `go-basic.obo` beside it, and every run log shows `go_obo_path exists: False`.
- **Foldseek.** Up to 300 hits, E-value 1e-3, sensitivity 9.5; terms weighted by TM-score (`tm_score`, the scheme in
  the paper's methods) or by bit score × identity (`bitscore_identity`, the rule of the sequence-alignment baselines).
- **Scoring.** `profuse.cli evaluate` (main @ fd86240 in the paper), `--th-step 0.001 --exclude-generic True
  --allow-orphans False`, GO 2019-11-01, IA from the propagated PDBch training annotations. Every test chain counts;
  chains without predictions score zero.
- **Views.** All 3,416 test chains; **low structural similarity**: the 667 chains whose best Foldseek hit among all
  training chains has a TM-score (normalised by the test chain) below 0.5, including 421 chains without any hit; and
  the 1,717 chains below 30% sequence identity (`nrPDB-GO_test.csv`).

## Problems found on the way (fixed on this branch)

1. **Cached graphs carried the labels of another aspect.** `StructureDataset` kept a cached graph's `graph_y`, so
   graphs built for MFO gave MFO labels to BPO/CCO runs. Labels now always come from the record.
2. **ESM-1b runs trained on all-zero features.** The memmap built from the shards is keyed by PDBch file keys
   (`154L-A_1`), the records by uids (`154l_A`). `ResidueMemmapStore.get_batch` returns empty tensors for missing ids
   with only a warning ("ids missing from index"), and the injector fills zeros. Fix: `remap_memmap_index.py`;
   `deepfri_esm.yaml` now has `build_if_missing: false` so a missing memmap fails instead of being rebuilt wrongly.
   `train_job.sh` also flags any run whose log contains the warning.
3. **Feature reads were the bottleneck.** The shards are padded to the longest sequence in each embedding batch
   (median 738 rows vs ~285 residues), and the main process read them at 0.35-0.7 it/s.
   `+dataset.featurize_in_dataloader=true dataset.num_workers=8` gives ~6 it/s.
4. **Old "TM-score < 0.4" low-homology subset.** `data/benchmarks/pdbch_struct_subsets` (`struct_40`, 1,379 chains)
   is max Foldseek *sequence identity* < 40%: the structural-similarity split uses the Foldseek baseline's
   `similarity_metric`, which defaults to `pident` (`profuse/create_split.py`, `profuse/data/runtime_split.py`).
   Recomputed values match the stored ones for 3,389 of 3,415 chains. Of those 1,379 chains, 60% have a training
   structure with TM-score >= 0.5. It is replaced by the TM-score < 0.5 subset above (`make_novelty_subset.py`).
5. **The old table's Foldseek low-homology scores counted only chains with Foldseek predictions** (rescoring that way
   reproduces its MFO values, .609/.392 vs .610/.392); its full-set scores counted all chains. Hence "Foldseek is
   almost unaffected at low homology". Here every chain counts in every view.
6. Foldseek `best_hit` gives every transferred term the score 1.0, so its AUPR is 0; it is not used.

Operational notes: the default torch thread pool uses all cores, so set `OMP_NUM_THREADS=8` per run (train_job.sh);
on a 48 GB RTX A6000, 3 ESM-1b runs per GPU fit, 5 did not.

## Running it

All scripts read `env.sh` / `paths.py`: repository root, `DEEPFRI_OUT` (default `outputs/deepfri_pdbch_seeds`), `PY`,
`PDBCH_DIR` (default `data/benchmarks_dep/PDBch`, which holds `graphs/` and no `go-basic.obo`), `ESM_MEMMAP`,
`PROFUSE_CODE` (evaluator checkout) and `FOLDSEEK`.

```bash
cd experiments/deepfri_pdbch
# 0. PDBch GO release used by the paper
mkdir -p ../../data/raw/go/2019-11-01 && curl -L -o ../../data/raw/go/2019-11-01/go-basic.obo \
  https://release.geneontology.org/2019-11-01/ontology/go-basic.obo
# 1. ESM-1b residue memmap (~138 GB, ~35 min) with a uid-keyed index; optionally copy it to local disk and set ESM_MEMMAP
python build_memmap.py && python remap_memmap_index.py
# 2. Build missing graphs once (BPO/CCO chains not in the MFO cache), so concurrent runs never write the same file
python prebuild_graphs.py
# 3. Train 30 runs: 3 workers on GPU 1 and 3 on GPU 2 (struct ~0.5-2 h, ESM-1b ~0.3-1.5 h per run on an A6000)
./run_jobs.sh jobs.txt 3 1 2
# 4. Foldseek baselines (CPU, a few minutes each)
SCHEME=tm_score ./run_foldseek.sh && SCHEME=bitscore_identity ./run_foldseek.sh
# 5. Scoring inputs and the structural-novelty subset
python prep_scoring.py && ./novelty_search.sh && python make_novelty_subset.py
# 6. Score (All + struct_tm50 + seq_30 in one pass per file; BPO subset views faster as separate jobs), then collect
python subset_views.py --views struct_tm50 seq_30 --aspects BPO
python score_all.py run -P 8 && python score_all.py collect
```

`data/test_manifest.csv` is the final subset manifest (`seq_30`, the old `struct_40`, `struct_tm50`);
`data/test_novelty_k300.csv` has each test chain's best TM-score and identity to training; `results/` holds the
per-seed scores (`results_long.csv`) and their means and standard deviations (`summary.csv`) as reported in the paper.

## Results (F_max,w; mean over five seeds for StructGNN)

| | BPO all | CCO all | MFO all | BPO TM<0.5 | CCO TM<0.5 | MFO TM<0.5 |
|---|---|---|---|---|---|---|
| Foldseek (TM-score) | .488 | .525 | .619 | .240 | .258 | .291 |
| Foldseek (bit score × identity) | .523 | .537 | .663 | .240 | .258 | .295 |
| StructGNN (One-hot) | .370 | .494 | .410 | .384 | .505 | .367 |
| StructGNN (ESM-1b) | .491 | .593 | .633 | .458 | .593 | .516 |

On the full test set Foldseek (bit score × identity) leads StructGNN (ESM-1b) in F_max,w, S_min,w and AUPR_t in BPO and
MFO; StructGNN (ESM-1b) leads in AUPR_w in every aspect (.475, .611, .575 vs .348, .339, .410) and on every metric in
CCO. Foldseek predicts for 83-85% of all chains but only a third of the structurally novel ones; there StructGNN
(ESM-1b) is best on every metric in every aspect.
