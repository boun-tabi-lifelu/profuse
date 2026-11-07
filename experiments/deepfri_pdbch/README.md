# StructGNN (DeepFRI) on PDBch

The PDBch results of the paper (v6 supplement Table S27 and Figure S3b, main-text PDBch paragraph): a DeepFRI-style GNN
with one-hot (`deepfri`) or ESM-1b (`deepfri_esm`) residue features, MFO/BPO/CCO × seeds 1-5, against Foldseek, scored
with the protocol of the paper's main tables.

**Setup.** Three-layer GAT on the DeepFRI contact map (C-alpha pairs closer than 10 Å). AdamW 1e-3, batch 32, early
stopping on the validation loss (patience 10). Trained on the original PDBch labels, not propagated at load time.
Foldseek: up to 300 hits, E-value 1e-3, sensitivity 9.5, terms weighted by TM-score or by bit score × identity.
Scoring: `profuse.cli evaluate` with GO 2019-11-01 and IA from the training annotations; every test chain counts.
Views: all 3,416 test chains; the 667 chains whose best Foldseek TM-score to the training chains is below 0.5
(`struct_tm50`, 421 of them without any hit); the 1,717 chains below 30% sequence identity (`seq_30`).

**Pitfalls (fixed on this branch).**
- Cached graphs kept the labels of the aspect that built them; labels now come from the record.
- The ESM-1b memmap built from the shards is keyed by file keys (`154L-A_1`), the records by uids (`154l_A`): every
  lookup missed and the model trained on all-zero features. `esm_memmap.py` re-keys it; `deepfri_esm.yaml` no longer
  rebuilds it silently.
- Feature reads in the main process ran at 0.35-0.7 it/s; in 8 DataLoader workers at ~6 it/s.
- The old "TM-score < 0.4" subset (`pdbch_struct_subsets`, 1,379 chains) was Foldseek sequence identity < 40%:
  the structural split defaulted to `pident`. It now defaults to `qtm_score`.
- The old table's Foldseek low-homology scores counted only chains with Foldseek predictions.

## Commands

```bash
cd experiments/deepfri_pdbch
mkdir -p ../../data/raw/go/2019-11-01 && curl -L -o ../../data/raw/go/2019-11-01/go-basic.obo \
  https://release.geneontology.org/2019-11-01/ontology/go-basic.obo
python esm_memmap.py                       # ~138 GB memmap; a copy on local disk (ESM_MEMMAP) reads faster

# 30 runs, 3 per GPU (5 ESM-1b runs do not fit on a 48 GB A6000). Run one job per aspect alone first, so that
# graphs missing from the cache are built once rather than by concurrent runs.
for k in struct esm1b; do for A in MFO BPO CCO; do for s in 1 2 3 4 5; do echo $k $A $s; done; done; done \
  | GPU=1 xargs -P 3 -L 1 ./train.sh

(cd ../.. && for scheme in tm_score bitscore_identity; do for A in MFO BPO CCO; do   # Foldseek baselines
  python -m profuse.baseline mode=train_eval baseline=foldseek dataset=pdb dataset.source=$PWD/data/benchmarks_dep/PDBch \
    dataset.aspect=$A exp_name=foldseek_${scheme}_pdbch_${A,,} baseline.scoring_scheme=$scheme baseline.k=300 \
    baseline.e_value=1e-3 baseline.foldseek_sensitivity=9.5 output_dir=predictions/pdbch/foldseek_$scheme
done; done)

python score.py prep && python novelty_subset.py   # ground truth, IA, subsets
python score.py views --aspects BPO -P 18          # BPO subset views in parallel (optional, faster)
python score.py run -P 8 && python score.py collect
```

`data/test_manifest.csv` holds the subsets; `results/summary.csv` the reported means and standard deviations.

## Results (F_max,w; StructGNN: mean of five seeds)

| | BPO | CCO | MFO | BPO, TM<0.5 | CCO, TM<0.5 | MFO, TM<0.5 |
|---|---|---|---|---|---|---|
| Foldseek (TM-score) | .488 | .525 | .619 | .240 | .258 | .291 |
| Foldseek (bit score × identity) | .523 | .537 | .663 | .240 | .258 | .295 |
| StructGNN (One-hot) | .370 | .494 | .410 | .384 | .505 | .367 |
| StructGNN (ESM-1b) | .491 | .593 | .633 | .458 | .593 | .516 |

On the full test set Foldseek leads StructGNN (ESM-1b) in F_max,w, S_min,w and AUPR_t in BPO and MFO; StructGNN (ESM-1b)
leads in AUPR_w everywhere and on every metric in CCO. Foldseek predicts for a third of the structurally novel chains;
there StructGNN (ESM-1b) is best on every metric.
