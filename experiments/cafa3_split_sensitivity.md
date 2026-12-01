# CAFA3 split sensitivity

MeanPoolMLP on the four CAFA3 train/validation repartitions (`profuse-cafa3-L-min{10,50}_random_tv` and
`_seqsim_s30_tv`). The script makes the train/validation view, trains, predicts the test set and scores it (views All
and `seq_30`) for each repartition and aspect.

```bash
for SEED in 1 2 3 4 5; do
  SEED=$SEED bash experiments/scripts/meanpoolmlp/run_meanpoolmlp_cafa3_split_sensitivity.sh
done
# one repartition and aspect
SEED=1 ASPECTS=MFO RELEASES=profuse-cafa3-L-min10_random_tv \
  bash experiments/scripts/meanpoolmlp/run_meanpoolmlp_cafa3_split_sensitivity.sh
```

Outputs: `models/<release>/<ASPECT>/meanpoolmlp_<release>_<aspect>_seed<N>/`, `predictions/<release>/<run>/`,
`results/<release>/<run>/<ASPECT>/`.

## Your own repartition

`--preserve-test` keeps the test set and splits only the training proteins (10% validation by default):

```bash
DATASET_DIR=data/releases/profuse-cafa3-L-min50
# random train/validation split
profuse create-split random --dataset $DATASET_DIR --preserve-test --seed 42 \
  --output ${DATASET_DIR}_my_random_tv
# 30% sequence-identity train/validation split (MMseqs2)
profuse create-split sequence_similarity --dataset $DATASET_DIR --preserve-test --thresholds 0.3 \
  --sequence-backend mmseqs --seed 42 --output ${DATASET_DIR}_my_seqsim_s30_tv
```

Add its name to `RELEASES` to run it with the script.
