# Split sensitivity: CAFA3 train/validation repartitions

How much does the choice of validation split matter? The paper trains MeanPoolMLP
(`model=esm_precomputed_preset` on ESM-1b protein means) on the CAFA3 min10 and min50 label spaces, with the
training proteins split about 90/10 into training and validation either at random (`_random_tv`) or at 30%
sequence identity (`_seqsim_s30_tv`). The test set (3,328 proteins) and its low-homology view (`seq_30`) are the
same in every variant, so differences come from the split alone.

The commands are in the paper guide, [paper_reproduction.md](paper_reproduction.md):

| Step | Paper guide |
|---|---|
| Released datasets and their train/validation views | [Released datasets](paper_reproduction.md#released-datasets) |
| ESM-1b protein store for CAFA3 (`data/embeddings/cafa3-esm1b-all-residuemean`) | [Embeddings](paper_reproduction.md#embeddings) |
| Training on the original min10 split and on the repartitions | [MeanPoolMLP on CAFA3](paper_reproduction.md#meanpoolmlp-on-cafa3-min10-min50-and-the-repartitions) |
| Prediction of the CAFA3 test set | [Inference](paper_reproduction.md#inference) |
| Scoring, views All and `seq_30` | [Evaluation](paper_reproduction.md#evaluation) |

## Configurations

| Release | Validation | Head | Batch |
|---|---|---|---|
| `profuse-cafa3-L-min10` | none; the data module holds out a random 10% (`random_state` 42) | [512, 512], dropout 0.1 | 128 |
| `profuse-cafa3-L-min10_random_tv` | random 10% | [512, 512], dropout 0.1 | 16 |
| `profuse-cafa3-L-min10_seqsim_s30_tv` | 30% identity | [512, 512], dropout 0.1 | 16 |
| `profuse-cafa3-L-min50_random_tv` | random 10% | [512], dropout 0.1 | 16 |
| `profuse-cafa3-L-min50_seqsim_s30_tv` | 30% identity | [512], dropout 0.1 | 16 |

Each configuration has five runs: seeds 1-4 and one without `seed=`. Because min10 and min50 differ in head depth, the comparison between label
filters also changes the head; the repartitions within one filter keep it.

## Runner for the four repartitions

[scripts/meanpoolmlp/run_meanpoolmlp_cafa3_split_sensitivity.sh](scripts/meanpoolmlp/run_meanpoolmlp_cafa3_split_sensitivity.sh)
does, for each repartition and aspect, what the paper guide's training, inference and evaluation commands describe: it makes the train/validation view of
the release, trains, predicts the release's test split and scores it with `profuse evaluate` against the release's
test annotations, `IA.txt` and `test.csv` (view `seq_30`). Select the GPU with `CUDA_VISIBLE_DEVICES`.

```bash
for SEED in 1 2 3 4; do
  SEED=$SEED bash experiments/scripts/meanpoolmlp/run_meanpoolmlp_cafa3_split_sensitivity.sh
done
bash experiments/scripts/meanpoolmlp/run_meanpoolmlp_cafa3_split_sensitivity.sh   # the paper's fifth run has no seed
# one repartition and aspect, commands printed only
DRY_RUN=1 SEED=1 ASPECTS=MFO RELEASES=profuse-cafa3-L-min10_random_tv \
  bash experiments/scripts/meanpoolmlp/run_meanpoolmlp_cafa3_split_sensitivity.sh
```

Runs are named `meanpoolmlp_<release>_<aspect>[_seed<N>]` under `models/<release>/<ASPECT>/`, with predictions in
`predictions/<release>/<run>/` and metrics in `results/<release>/<run>/<ASPECT>/`. Variables: `RELEASE_ROOT`
(default `data/releases`), `TRAIN_VIEWS`, `CAFA3_EMBED_DIR`, `RELEASES`, `ASPECTS`, `EPOCHS` (50), `N_CPU` (4);
without `SEED` the run has no seed.

## Making a repartition of your own

`profuse create-split` with `--preserve-test` keeps the test partition of a dataset and splits only its training
proteins (90% training and 10% validation with the default `--val-ratio 0.1`):

```bash
DATASET_DIR=data/releases/profuse-cafa3-L-min50
# random train/validation split
profuse create-split random --dataset $DATASET_DIR --preserve-test --seed 42 \
  --output ${DATASET_DIR}_my_random_tv
# 30% sequence-identity train/validation split (MMseqs2)
profuse create-split sequence_similarity --dataset $DATASET_DIR --preserve-test --thresholds 0.3 \
  --sequence-backend mmseqs --seed 42 --output ${DATASET_DIR}_my_seqsim_s30_tv
```

Train on the result as in the paper guide's
[MeanPoolMLP on CAFA3](paper_reproduction.md#meanpoolmlp-on-cafa3-min10-min50-and-the-repartitions) commands, and add its name to `RELEASES` to use the runner.
