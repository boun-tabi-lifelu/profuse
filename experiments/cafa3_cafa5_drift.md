# MeanPoolMLP CAFA3/CAFA 5 Data-Ontology Drift

A drift experiment with MeanPoolMLP (`model=esm_precomputed_preset` on ESM-1b residue means) in the min10 label
spaces: four conditions that change the training data, the ontology, or both, between CAFA3 and CAFA 5. The
experiment as a whole is not in the paper.

**The paper's C3 → C5 transfer** (the MeanPoolMLP "C3 → C5" rows of the main-text cross-benchmark table: CAFA3 models
applied to the CAFA 5 test set without retraining) is in [experiments/paper_reproduction.md](paper_reproduction.md),
Section 3.8, subsection "C3 → C5 transfer": the CAFA3 min10 MeanPoolMLP models of that section applied to the
profuse-cafa5 test set, scored with Section 5. Those rows were produced by `outputs/esm_mlp_clean/run_clean.py` on the residue-mean
stores, not by the runner below, which reads the min10 test split and scores it with `profuse benchmark run`;
numbers from this page's runner are not the reported ones. The table's C3 → C3 and C5 → C5 MeanPoolMLP rows are the
paper guide's Sections 3.8 and 3.2.

## Conditions

| Condition | Train dataset | Train OBO | Test dataset | Test OBO | Change | Measures |
| --- | --- | --- | --- | --- | --- | --- |
| `ref_d3o3_min10` | `profuse-cafa3-l-min10` | CAFA3 `go.obo` | `profuse-cafa3-l-min10` | CAFA3 `go.obo` | none | old data + old ontology baseline |
| `d3o5_min10` | `profuse-cafa3-l-min10` | CAFA 5 `go-basic.obo` | `profuse-cafa3-l-min10` | CAFA 5 `go-basic.obo` | ontology only | ontology drift with CAFA3 data fixed |
| `d3o3_to_d5o5_min10` | `profuse-cafa3-l-min10` | CAFA3 `go.obo` | `profuse-cafa5-l-min10` | CAFA 5 `go-basic.obo` | dataset + ontology | combined old-to-new shift (C3 → C5) |
| `ref_d5o5_min10` | `profuse-cafa5-l-min10` | CAFA 5 `go-basic.obo` | `profuse-cafa5-l-min10` | CAFA 5 `go-basic.obo` | none | modern baseline with min10 label space |

Primary comparisons:

- ontology drift: `ref_d3o3_min10` vs `d3o5_min10`
- combined old-to-new shift: `ref_d3o3_min10` vs `d3o3_to_d5o5_min10`
- CAFA3-trained vs CAFA 5-trained in the CAFA 5 evaluation space: `d3o3_to_d5o5_min10` vs `ref_d5o5_min10`

`d3o3_to_d5o5_min10` trains the same model as `ref_d3o3_min10` (same data, ontology and overrides) under another run
name; for a fixed seed the checkpoints are equal (paper guide, Section 3.8).

## Inputs

- Datasets: the released `profuse-cafa3-l-min10` and `profuse-cafa5-l-min10` under `data/benchmarks/`, and
  `data/benchmarks/profuse-cafa5` (paper guide, Section 2). When a directory is missing, the runner builds one with
  `profuse create-dataset` or `python -m profuse.data_pipeline pipeline=cafa5`; those builds are new datasets (the
  pipeline now creates the 13-code split), not the releases the paper's models were trained on.
- Protein embeddings: the ESM-1b residue-mean stores `data/embeddings/cafa3-esm1b-all-residuemean` and
  `data/embeddings/profuse-cafa5-esm1b-all-residuemean` (paper guide, Section 2), the runner's defaults.
- OBO and IA: `data/benchmarks/cafa3/go.obo` and `IA_computed.txt`; `data/benchmarks/cafa5/go-basic.obo` and
  `IA.txt`.

Heads and training settings are those of the paper's MeanPoolMLP runs (paper guide, Sections 3.2 and 3.8): batch 128,
at most 50 epochs, [512, 512] with dropout 0.1, except [1024, 512] with dropout 0.2 for BPO trained on CAFA 5.

## Runner

[scripts/meanpoolmlp/run_meanpoolmlp_cafa3_cafa5_drift.sh](scripts/meanpoolmlp/run_meanpoolmlp_cafa3_cafa5_drift.sh)
runs one condition and one aspect: train, predict the test split of the test dataset, and `profuse benchmark run` with
the test OBO and IA. Select the GPU with `CUDA_VISIBLE_DEVICES`.

```bash
# print the commands of one condition and aspect
CONDITION=ref_d3o3_min10 ASPECT=MFO DRY_RUN=1 bash experiments/scripts/meanpoolmlp/run_meanpoolmlp_cafa3_cafa5_drift.sh
# run one condition, aspect and seed
CONDITION=d3o5_min10 ASPECT=BPO SEED=1 bash experiments/scripts/meanpoolmlp/run_meanpoolmlp_cafa3_cafa5_drift.sh
# the full matrix for seeds 1-5
for SEED in 1 2 3 4 5; do
  for CONDITION in ref_d3o3_min10 d3o5_min10 d3o3_to_d5o5_min10 ref_d5o5_min10; do
    for ASPECT in MFO BPO CCO; do
      SEED=$SEED CONDITION=$CONDITION ASPECT=$ASPECT \
        bash experiments/scripts/meanpoolmlp/run_meanpoolmlp_cafa3_cafa5_drift.sh
    done
  done
done
```

Other variables: `EPOCHS` (50), `TRAIN_BATCH_SIZE` and `INFERENCE_BATCH_SIZE` (128), `NUM_WORKERS` (4),
`RUN_TRAIN` / `RUN_INFER` / `RUN_EVAL` (1; set to 0 to skip a step, e.g. `RUN_TRAIN=0` to re-predict trained runs),
`PYTHON_BIN` (`python3`), and the paths `CAFA3_DIR`, `CAFA5_DIR`, `CAFA3_EMBED_DIR`, `CAFA5_EMBED_DIR`, `CAFA3_OBO`,
`CAFA5_OBO`, `CAFA3_IA`, `CAFA5_IA`. Without `SEED` the run has no seed and no `_seed<N>` suffix.

Cross-dataset inference (`d3o3_to_d5o5_min10`): the model predicts in its own CAFA3 min10 label space, so the runner
turns the inference label-space guard off (`inference.enforce_label_space_match=false`) and predicts from a patched
copy of the checkpoint config, `.runtime_model_configs/<condition>/<ASPECT>/<run>/`, whose precomputed-embedding
paths point to the CAFA 5 store; the checkpoint itself is a symlink and is not modified. The paper's transfer does the
same with `experiments/scripts/paper/retarget_store.py`.

Output layout:

- `models/<train_dataset_id>/<ASPECT>/<run>/checkpoints/`
- `predictions/<condition>/<run>/test/`
- `results/<condition>/<run>/test/<aspect>/`

Runs are named `esm1b_mlp_<head>_<condition>[_seed<N>]_<aspect>`. The predictions of the CAFA 5 conditions cover the
min10 test split, which lacks the 15 proteins that are also in the validation split; for scores comparable with the
paper, predict on `data/infer/profuse-cafa5-test` (Section 4) and score with Section 5.

## Exploratory diagnostic: label-space mismatch

Not in the paper. Term counts of the CAFA3 min10 model (`GO_model`) and of the profuse-cafa5 min10 label space
(`GO_benchmark`), compared by GO ID, from the label maps (`go_terms_to_ids.json`) of the seed-1 `d3o3_to_d5o5_min10`
and `ref_d5o5_min10` runs:

| Aspect | GO_model | GO_benchmark | Shared | Benchmark terms not in the model | % of benchmark | Model terms not in the benchmark | % of model |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MFO | 1,807 | 2,482 | 1,645 | 837 | 33.7% | 162 | 9.0% |
| BPO | 8,819 | 11,070 | 8,102 | 2,968 | 26.8% | 717 | 8.1% |
| CCO | 1,123 | 1,482 | 992 | 490 | 33.1% | 131 | 11.7% |

The CAFA3-trained model has no output for the benchmark terms it lacks. The comparison is by raw ID: at scoring, the
evaluator maps model terms that are alternative IDs in the CAFA 5 ontology to their primary IDs and skips obsolete
ones; the paper guide's C3 → C5 subsection gives those counts and the share of the final test annotations the model's
terms cover.
