# Experiment scripts

The scripts run from any directory. `ASPECTS` (e.g. `ASPECTS="MFO CCO"`) selects aspects; `--help` lists a script's
options.

## Paper runs

```bash
# StructGNN on PDBch; score as in pdbch.md
SEED=1 bash experiments/scripts/structgnn/run_structgnn_onehot_pdbch.sh --skip-benchmark
SEED=1 bash experiments/scripts/structgnn/run_structgnn_esm_pdbch.sh --skip-benchmark
# Foldseek on PDBch
bash experiments/scripts/foldseek/run_foldseek_pdbch.sh tm_score            # or bitscore_identity
# MeanPoolMLP on the CAFA3 repartitions: train, predict, score
SEED=1 bash experiments/scripts/meanpoolmlp/run_meanpoolmlp_cafa3_split_sensitivity.sh
```

## Embeddings

```bash
bash experiments/scripts/embed.sh profuse-cafa5 data/embeddings/profuse-cafa5-esm1b-all
bash experiments/scripts/embed_pdbch_esm1b.sh                  # PDBch ESM-1b residue shards
```

## Dataset generation

Each step writes to `DATA_DIR` (default `data/`). `FILTERED=1` builds the CAFA5 datasets with `--filter-cafa5`.

```bash
FILTERED=1 bash experiments/scripts/generate_dataset/cafa5_temporal.sh     # cafa5_t0/t1/t2 and their temporal split
FILTERED=1 bash experiments/scripts/generate_dataset/cafa5_nk_buckets.sh   # three-way split, AFDB structures, NK/LK buckets
bash experiments/scripts/generate_dataset/blastknn.sh
bash experiments/scripts/generate_dataset/pdbch_structural_split.sh
DATA_DIR=/path/to/profuse_data bash experiments/scripts/generate_dataset/hydra_pipeline.sh cafa5   # or blastknn
# on SLURM
DATA_DIR=/path/to/profuse_data sbatch experiments/scripts/generate_dataset/slurm_launcher.sh cafa5_temporal.sh
```
