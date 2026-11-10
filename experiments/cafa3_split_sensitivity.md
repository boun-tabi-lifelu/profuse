# Split Sensitivity: CAFA3 Train/Validation Repartitions

The paper's split-sensitivity comparison trains MeanPoolMLP (`model=esm_precomputed_preset` on ESM-1b residue means)
on the CAFA3 min10 and min50 label spaces with the training proteins split about 90/10 into training and validation,
either at random (`_random_tv`) or at 30% sequence identity (`_seqsim_s30_tv`). The test set (3,328 proteins) and its
low-homology view (`seq_30`) are the same in every variant.

The commands of the reported runs are in [experiments/paper_reproduction.md](paper_reproduction.md) (the "paper guide"):

| Step | Paper guide |
|---|---|
| Released datasets (the four repartitions and the unrestricted CAFA3 releases used for prediction and scoring) | Section 2.1 |
| ESM-1b residue means for CAFA3 (`data/embeddings/cafa3-esm1b-all-residuemean`) | Section 2 |
| Training on the original min10 split and on the repartitions | Section 3.8 |
| Prediction of the unrestricted CAFA3 test set | Section 4 |
| Scoring against the unrestricted CAFA3 test set, views All and `seq_30` | Section 5 |

## Configurations

| Benchmark directory (`data/benchmarks/`) | Validation | Head | Batch |
|---|---|---|---|
| `profuse-cafa3-l-min10` | none; the datamodule holds out a random 10% (`random_state` 42) | [512, 512], dropout 0.1 | 128 |
| `profuse-cafa3-l-min10_random_tv` | random 10% | [512, 512], dropout 0.1 | 16 |
| `profuse-cafa3-l-min10_seqsim_s30_tv` | 30% identity | [512, 512], dropout 0.1 | 16 |
| `profuse-cafa3-l-min50_random_tv` | random 10% | [512], dropout 0.1 | 16 |
| `profuse-cafa3-l-min50_seqsim_s30_tv` | 30% identity | [512], dropout 0.1 | 16 |

Each configuration has five runs: seeds 1-4 and one without `seed=` (reported as seed 0). The paper has no
MeanPoolMLP run on the original min50 split. Because min10 and min50 differ in head depth and batch size, the
comparison between label filters also changes those; the repartitions within one filter keep both.

## Runner for the four repartitions

[scripts/meanpoolmlp/run_meanpoolmlp_cafa3_split_sensitivity.sh](scripts/meanpoolmlp/run_meanpoolmlp_cafa3_split_sensitivity.sh)
trains the three aspects on each repartition with the Section 3.8 overrides, predicts the unrestricted release of the repartition
(`data/releases_unrestricted/staging/profuse-cafa3-L-min{10,50}_{random,seqsim_s30}_tv`) and scores it with
`profuse evaluate` as in Section 5. It needs `data/scoring/cafa3_manifest.csv` (Section 5). Select the GPU with
`CUDA_VISIBLE_DEVICES`.

```bash
for SEED in 1 2 3 4; do SEED=$SEED bash experiments/scripts/meanpoolmlp/run_meanpoolmlp_cafa3_split_sensitivity.sh; done
bash experiments/scripts/meanpoolmlp/run_meanpoolmlp_cafa3_split_sensitivity.sh   # the run without seed= (seed 0)
```

Runs are named `esm1b_mlp_preset_<head>_<benchmark>_<aspect>[_seed<N>]` under `models/<benchmark>/<ASPECT>/`, with
predictions in `predictions/<benchmark>/<run>/test/` and metrics in `results/<benchmark>/<run>/test/<aspect>/`. Paths
can be changed with `CAFA3_EMBED_DIR`, `RELEASE_ROOT`, `CAFA3_OBO`, `CAFA3_IA`, `SCORE_GT` and `SCORE_MANIFEST`;
`EPOCHS` (50) and `N_CPU` (4) as well.

## Making a repartition

The paper's repartitions are the released archives. A repartition of the same kind is made with `profuse
create-split` and `--preserve-test`, which keeps the test partition and splits only the training proteins (into 90%
training and 10% validation with the default `--val-ratio 0.1`); these commands were not checked against the released
files:

```bash
DATASET_DIR=data/benchmarks/profuse-cafa3-l-min50
# random train/validation split
profuse create-split random --dataset $DATASET_DIR --preserve-test --seed 42 \
  --output ${DATASET_DIR}_random_tv
# 30% sequence-identity train/validation split (MMseqs2)
profuse create-split sequence_similarity --dataset $DATASET_DIR --preserve-test --thresholds 0.3 \
  --sequence-backend mmseqs --seed 42 --output ${DATASET_DIR}_seqsim_s30_tv
```

Train on the result as in Section 3.8, with `dataset.go_obo_path=data/benchmarks/cafa3/go.obo` (the `go.obo` of every
CAFA3 release is this file).
