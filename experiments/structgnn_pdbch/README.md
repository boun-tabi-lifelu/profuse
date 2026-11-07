# StructGNN on PDBch

The PDBch results of the paper (v6 supplement Table S27 and Figure S3b, main-text PDBch paragraph): StructGNN, a
DeepFRI-style three-layer GAT on the 10 Å C-alpha contact map with one-hot (`structgnn`) or ESM-1b (`structgnn_esm`)
residue features, MFO/BPO/CCO × seeds 1-5, against Foldseek.

**Setup.** AdamW 1e-3, batch 32, early stopping on the validation loss (patience 10), trained on the original PDBch
labels without propagation at load time. Foldseek: up to 300 hits, E-value 1e-3, sensitivity 9.5, terms weighted by
TM-score or by bit score × identity. Scoring: GO 2019-11-01, IA from the PDBch training annotations, root terms excluded,
every test chain counted. Low-homology views: `struct_50`, the 667 test chains whose best Foldseek TM-score
(normalised by the test chain) to any training chain is below 0.5, 421 of them without any hit; and `seq_30`, the
1,717 chains below 30% sequence identity (`nrPDB-GO_test.csv`). `data/test_manifest.csv` holds both.

**Pitfalls fixed on this branch.** Cached graphs kept the labels of the aspect that built them. The ESM-1b memmap
built from the shards was keyed by file keys (`154L-A_1`) while records use uids (`154l_A`), so every lookup missed and
the model trained on all-zero features. Feature reads in the main process ran at 0.35-0.7 it/s (8 DataLoader workers:
~6 it/s). The structural split measured Foldseek sequence identity, so the earlier "TM-score < 0.4" subset (1,379
chains) was identity < 40%; and the earlier table scored Foldseek's low-homology view only on chains it predicted for.

## Commands (repository root)

```bash
PDBCH=data/benchmarks_dep/PDBch           # PDBch with graphs/ and no go-basic.obo: labels are not propagated
GO=data/raw/go/2019-11-01/go-basic.obo    # https://release.geneontology.org/2019-11-01/ontology/go-basic.obo
E=data/embeddings/pdb_esm1b

# ESM-1b residue memmap (once, ~138 GB) and its index re-keyed from file keys to uids
python -c "from profuse.features.residue_store import ResidueMemmapStore as S; \
  S.build_from_shards(manifest_path='$E/manifest.json', out_dir='$E/memmap', base_name='embeddings')"
python -c "import json; from profuse.data.io.pdbch import normalize_pdbch_uid as u; p='$E/memmap/embeddings_index.json'; \
  m=json.load(open(p)); m['index']={u(k.rsplit('_',1)[0]): v for k, v in m['index'].items()}; json.dump(m, open(p, 'w'))"

# Structural-novelty subset (struct_50) with the Foldseek baseline's search settings
profuse create-split structural_similarity --dataset $PDBCH --dataset-partition test \
  --dataset-similarity-partition train --structures-dir $PDBCH/pdb --thresholds 0.5 --foldseek-k 300 \
  --output data/benchmarks/pdbch_structural_novelty

# StructGNN: 30 runs, 3 per GPU (5 ESM-1b runs do not fit on a 48 GB A6000). Run one job per aspect alone first,
# so that graphs missing from the cache are built once rather than by concurrent runs.
for k in onehot esm1b; do for A in MFO BPO CCO; do for s in 1 2 3 4 5; do echo $k $A $s; done; done; done \
  | GPU=1 xargs -P 3 -L 1 experiments/structgnn_pdbch/train.sh

# Foldseek baselines
for scheme in tm_score bitscore_identity; do for A in MFO BPO CCO; do
  python -m profuse.baseline mode=train_eval baseline=foldseek dataset=pdb dataset.source=$PWD/$PDBCH dataset.aspect=$A \
    exp_name=foldseek_${scheme}_pdbch_${A,,} baseline.scoring_scheme=$scheme baseline.k=300 baseline.e_value=1e-3 \
    baseline.foldseek_sensitivity=9.5 output_dir=predictions/pdbch/foldseek_$scheme
done; done

# Scoring: All, struct_tm50 (= struct_50 above) and seq_30. IA is computed from the PDBch training split on first use.
for pred in predictions/pdbch/{structgnn_onehot,structgnn_esm1b,foldseek_*}/predictions_*.csv; do
  profuse benchmark run $PDBCH $pred --split test --go-obo $GO \
    --test-subset-manifest experiments/structgnn_pdbch/data/test_manifest.csv --test-subset struct_tm50 --test-subset seq_30 \
    --th-step 0.001 --exclude-generic True --allow-orphans False --n-cpu 4 \
    --save-dir results/pdbch/$(basename $(dirname $pred))/$(basename $pred .csv)
done
```

These commands reproduce the reported values at their precision (checked on CCO: F_max/AUPR within .0001, S_min,w
within .002). The reported scores counted 3,416 test chains, including 5jm5_A, which has no structure, and took IA from
29,902 training chains; `benchmark run` uses the 3,415 and 29,898 chains with structures.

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
