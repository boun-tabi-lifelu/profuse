# Experiment scripts

Shell and Python helpers around the profuse entry points: runners that repeat train / predict / benchmark over the
three aspects, wrappers that fix the settings of one model or baseline, the helpers of the paper guide, and scripts
for embeddings and dataset generation. The commands behind the paper's results are in
[experiments/paper_reproduction.md](../paper_reproduction.md) (the "paper guide" below); new to the repository?
Start with [experiments/README.md](../README.md).

```
scripts/
├── run/                  generic runners: one profuse command per aspect, then benchmark
├── lib/                  shell helpers shared by the scripts
├── paper/                helpers called by the commands of the paper guide
├── proteincnn/           ProteinCNN (one-hot) through the train runner
├── meanpoolmlp/          MeanPoolMLP on the CAFA3 repartitions: train, predict, score
├── structgnn/            StructGNN (One-hot, ESM) on PDBch
├── foldseek/             Foldseek baseline on PDBch
├── diamond/, mmseqs2/    alignment baselines on CAFA3 through the baseline runner
├── deepgoplus/           DeepGOPlus on CAFA3: ProteinCNN + alignment baseline
├── generate_dataset/     dataset generation steps and their SLURM launcher
├── embed.sh, embed_pdbch_esm1b.sh, prepare_cafa6.py
└── compute_ia.py, extract_ground_truth.py, compare_term_slice_results.py, summarize_torch_checkpoint.py
```

Conventions:

- Every script finds the repository from its own location, so it can be started from any directory. Paths are
  relative to the repository root unless absolute; data paths default to `data/` and can be changed with
  `PROFUSE_DATA_DIR` or the variables each script lists in its header.
- `PYTHON_BIN` selects the Python interpreter (default: `python`). `profuse` is used when it is on `PATH`, else
  `python -m profuse.cli`.
- Select GPUs with `CUDA_VISIBLE_DEVICES`; no script sets a GPU id.
- Dry runs print the commands instead of running them: `--dry-run` for `run/*_splits.sh` and the wrappers built on
  them, `DRY_RUN=1` for `foldseek/run_foldseek_pdbch.sh`, `embed.sh` and `generate_dataset/`.
- Aspects run in the order `MFO`, `BPO`, `CCO`; `ASPECTS` (e.g. `ASPECTS=BPO` or `ASPECTS="MFO CCO"`) selects a
  subset for the `run/*_splits.sh` runners and the wrappers built on them.

## Generic runners

Each runner loops one profuse command over the aspects and then scores the predictions with
`profuse benchmark run`. They take `--help`; `--train-override`, `--inference-override` and `--ensemble-override`
add Hydra overrides, also per aspect with the `-mfo`, `-bpo` and `-cco` forms.

| Script | Runs per aspect |
|---|---|
| `run/train_and_benchmark_splits.sh` | `profuse.train`, then benchmark (`--skip-benchmark`: train only); optional runtime split |
| `run/inference_splits.sh` | `profuse.inference` on the `val` or `test` split of trained runs |
| `run/baseline_and_benchmark_splits.sh` | `profuse.baseline` (`mode=train_eval`), then benchmark |
| `run/ensemble_and_benchmark_splits.sh` | `profuse.ensemble` from `ensemble_members/<prefix>_<aspect>.yaml`, then benchmark |

```bash
# train per aspect with a runtime sequence-similarity split saved next to the predictions
bash experiments/scripts/run/train_and_benchmark_splits.sh \
  --model deepgoplus --dataset cafa3 --benchmark-task cafa3 \
  --run-tag deepgoplus_runtime_split --split-type sequence_similarity --split-thresholds 0.5,0.7,0.95

# re-predict the validation split of trained runs
bash experiments/scripts/run/inference_splits.sh \
  --dataset cafa3 --run-tag deepgoplus_vanilla --exp-prefix deepgoplus_onehot_cafa3_bce --split val

# alignment baseline (diamond | mmseqs2 | blast; k 300 and e-value 1e-3 unless --k / --e-value)
bash experiments/scripts/run/baseline_and_benchmark_splits.sh \
  --baseline-type diamond --dataset-name cafa3 --benchmark-task cafa3 --run-tag diamond --scoring-scheme bitscore

# ensemble from experiments/configs/ensemble_members/cafa3_deepgoplus_diamond_<aspect>.yaml
bash experiments/scripts/run/ensemble_and_benchmark_splits.sh \
  --dataset cafa3 --benchmark-task cafa3 --run-tag deepgoplus_diamond_ensemble \
  --exp-prefix deepgoplus_diamond_ensemble_cafa3 --ensemble-members-prefix cafa3_deepgoplus_diamond
```

Outputs (`<aspect>` is the aspect in lower case):

- Train runner: run directory `models/<dataset_name>/<ASPECT>/<exp_prefix>_<aspect>/`, predictions
  `predictions/<benchmark_id>/<run_tag>/predictions_<ASPECT>_<exp_prefix>_<aspect>.csv`, metrics
  `results/<benchmark_id>/<run_tag>/<aspect>/`.
- Baseline runner: work directory `models/<benchmark_id>/<ASPECT>/<baseline_type>/`, predictions
  `predictions/<benchmark_id>/<run_tag>/predictions_<ASPECT>_<baseline_type>.csv`, metrics as above.
- Ensemble runner: predictions `predictions/<benchmark_id>/<run_tag>/predictions_<ASPECT>_<exp_prefix>_<aspect>.csv`,
  metrics as above.
- Inference runner: `predictions/<output_id>/<run_tag>/<split>/predictions_<ASPECT>_<exp_prefix>_<aspect>.csv`.

`profuse benchmark run` scores against a registered benchmark. The paper's scores use `profuse evaluate` with the
released test annotations instead ([paper guide](../paper_reproduction.md#evaluation)), so for a number comparable with the paper, train with
`--skip-benchmark` and score as there.

## Model and baseline wrappers

Named `run_<model>[_<variant>]_<benchmark>[_<experiment>].sh`, in a folder named after the model or tool.

| Script | Purpose |
|---|---|
| `proteincnn/run_proteincnn_onehot.sh` | ProteinCNN (one-hot, `model=deepgoplus`) through the train runner; CAFA3 variants with a support threshold. |
| `diamond/run_diamond_cafa3.sh`, `mmseqs2/run_mmseqs2_cafa3.sh` | DIAMOND (bit score) and MMseqs2 (bit score × identity) baselines on CAFA3 through the baseline runner. |
| `deepgoplus/run_deepgoplus_cafa3.sh` | DeepGOPlus on CAFA3: the weighted sum of ProteinCNN and DIAMOND or MMseqs2, without threshold or with 50. |
| `deepgoplus/run_deepgoplus_cafa3_pipeline.sh` | The CAFA3 DeepGOPlus pipeline: ProteinCNN, both baselines, both combinations. |
| `meanpoolmlp/run_meanpoolmlp_cafa3_split_sensitivity.sh` | MeanPoolMLP on the four CAFA3 repartitions: train, predict and score as in the paper ([cafa3_split_sensitivity.md](../cafa3_split_sensitivity.md)). |
| `structgnn/run_structgnn_onehot_pdbch.sh`, `run_structgnn_esm_pdbch.sh` | StructGNN on PDBch with the reported settings ([paper guide](../paper_reproduction.md#structgnn-one-hot-esm-on-pdbch); [pdbch.md](../pdbch.md)). |
| `foldseek/run_foldseek_pdbch.sh` | Foldseek baseline on PDBch, `bitscore_identity` or `tm_score` transfer ([paper guide](../paper_reproduction.md#alignment-baselines); [pdbch.md](../pdbch.md)). |

DeepGOPlus on CAFA3, as an example of chaining a model, a baseline and their combination (the run tags
`deepgoplus_vanilla` and `deepgoplus_s50` are the names the ensemble member configs read):

```bash
bash experiments/scripts/proteincnn/run_proteincnn_onehot.sh cafa3 deepgoplus_vanilla
bash experiments/scripts/proteincnn/run_proteincnn_onehot.sh cafa3 deepgoplus_s50 50
bash experiments/scripts/mmseqs2/run_mmseqs2_cafa3.sh
bash experiments/scripts/diamond/run_diamond_cafa3.sh
bash experiments/scripts/deepgoplus/run_deepgoplus_cafa3.sh diamond          # or: mmseqs2, diamond 50, mmseqs2 50
bash experiments/scripts/deepgoplus/run_deepgoplus_cafa3_pipeline.sh --dry-run   # the above except the s50 combinations
```

StructGNN and Foldseek on PDBch ([pdbch.md](../pdbch.md); data in `PDBCH_DIR`, default `data/benchmarks/pdbch`):

```bash
SEED=1 bash experiments/scripts/structgnn/run_structgnn_onehot_pdbch.sh     # all aspects, then benchmark
SEED=2 ASPECTS=BPO bash experiments/scripts/structgnn/run_structgnn_esm_pdbch.sh --skip-benchmark
SEED=1 bash experiments/scripts/structgnn/run_structgnn_esm_pdbch.sh --dry-run
bash experiments/scripts/foldseek/run_foldseek_pdbch.sh tm_score            # FOLDSEEK, DRY_RUN=1
```

MeanPoolMLP on the CAFA3 repartitions (`RELEASE_ROOT`, default `data/releases`):

```bash
SEED=1 bash experiments/scripts/meanpoolmlp/run_meanpoolmlp_cafa3_split_sensitivity.sh
```

## Paper helpers

`paper/` holds the helpers that the commands of the paper guide call; each takes its paths as arguments (`--help`)
and is described in the guide section that uses it.

| Script | Purpose | Paper guide |
|---|---|---|
| `paper/retarget_store.py` | point a run's saved feature store at another store (C3 → C5 transfer) | [C3 → C5 transfer](../paper_reproduction.md#c3--c5-transfer) |
| `paper/build_pdbch_scoring.py` | PDBch scoring inputs (`inputs`) and the Foldseek novelty subset `struct_tm50` (`novelty`) | [Evaluation](../paper_reproduction.md#evaluation) |
| `paper/seed_ensemble.py` | seed ensemble: mean score per (protein, term) over prediction files, a missing pair counting as 0 | [Seed ensembles](../paper_reproduction.md#seed-ensembles-and-the-cafa-5-stacking) |
| `paper/build_cafa5_nklk_inputs.py` | CAFA 5 NK/LK targets: inference dataset, per-aspect query FASTAs, ESM-1b target stores | [Official CAFA 5 scoring](../paper_reproduction.md#official-cafa-5-scoring-cafaeval) |
| `paper/predict_cafa5_nklk.sh` | predictions of the NK/LK targets of one aspect with one trained run | [Official CAFA 5 scoring](../paper_reproduction.md#official-cafa-5-scoring-cafaeval) |
| `paper/make_cafaeval_inputs.py` | one cafaeval entry file from per-aspect prediction CSVs | [Official CAFA 5 scoring](../paper_reproduction.md#official-cafa-5-scoring-cafaeval) |

## Embeddings and utilities

| Script | Purpose |
|---|---|
| `embed.sh` | Protein or residue embeddings of a dataset (`python -m profuse.embed_protein`). |
| `embed_pdbch_esm1b.sh` | ESM-1b residue shards for PDBch (`data/embeddings/pdb_esm1b`), the input of StructGNN (ESM). |
| `prepare_cafa6.py` | Convert the official CAFA6 data (Kaggle training set, May 2026 ground truth) into the `cafa6` split benchmark ([cafa6_evaluation.md](../cafa6_evaluation.md)). |
| `compute_ia.py` | IA file from a benchmark's train + val annotations. |
| `extract_ground_truth.py` | Annotations of one split of a registered benchmark, one `protein GO-term` pair per line. |
| `compare_term_slice_results.py` | Compare two result directories across All and term-filtered slices. |
| `summarize_torch_checkpoint.py` | Keys and tensor sizes of a checkpoint. |

```bash
DRY_RUN=1 bash experiments/scripts/embed.sh profuse-cafa5 data/embeddings/profuse-cafa5-esm1b-all
bash experiments/scripts/embed_pdbch_esm1b.sh                  # PDBCH_DIR, OUTPUT_DIR
python experiments/scripts/compute_ia.py --benchmark data/benchmarks/cafa3
python experiments/scripts/extract_ground_truth.py --benchmark profuse-cafa5 --split test --output ground_truth_test.txt
python experiments/scripts/compare_term_slice_results.py --left-dir results/a/mfo --right-dir results/b/mfo
python experiments/scripts/summarize_torch_checkpoint.py models/<dataset>/<ASPECT>/<exp_name>/checkpoints/best_model.ckpt
```

## Dataset generation

`generate_dataset/` has one script per step. Each writes to `DATA_DIR` (exported as `PROFUSE_DATA_DIR`; default
`$PROFUSE_DATA_DIR`, else `data/`); the CAFA5 steps take `FILTERED=1` for the datasets built with `--filter-cafa5`
(names ending in `_filtered`). `DRY_RUN=1` prints the commands.

| Step | Creates |
|---|---|
| `cafa5_temporal.sh` | `cafa5_t0`, `cafa5_t1`, `cafa5_t2` (GOA 2022-11-17, 2023-07-12, 2023-12-04; GO 2023-01-01) and their temporal split |
| `cafa5_three_way_temporal.sh` | `benchmarks/cafa_t0_t1_t2_three_way_temporal` |
| `cafa5_download_structures.sh` | AFDB structures (CIF) of that split |
| `cafa5_temporal_similarity_stratified.sh` | NK/LK similarity buckets `benchmarks/cafa_t0_t1_t2_temporal_similarity_stratified` |
| `cafa5_nk_buckets.sh` | the three steps above, in order |
| `blastknn.sh` | `blastknn_t0`, `blastknn_t1` and their temporal split |
| `cafa6.sh` | `cafa6_t0`, `cafa6_t1` and their temporal split |
| `hydra_pipeline.sh <cafa5\|cafa6\|blastknn>` | the Hydra data pipeline `experiments/configs/pipeline/<name>.yaml` |
| `pdbch_structural_split.sh` | PDBch download and `benchmarks/pdbch_struct_subsets` |

```bash
FILTERED=1 DRY_RUN=1 bash experiments/scripts/generate_dataset/cafa5_temporal.sh
FILTERED=1 bash experiments/scripts/generate_dataset/cafa5_nk_buckets.sh
DATA_DIR=/path/to/profuse_data bash experiments/scripts/generate_dataset/hydra_pipeline.sh cafa5
```

On SLURM, submit a step through `slurm_launcher.sh`, the only script with `#SBATCH` directives (sbatch options
override them; the job inherits `DATA_DIR`, `FILTERED` and the rest of the environment). Submit from the repository
root; logs go to `logs/<job id>.log`. With container support, pass the image and mount the data directory:

```bash
mkdir -p logs
DATA_DIR=/path/to/profuse_data FILTERED=1 sbatch \
  --container-image <image from containers/README.md> --container-mounts /path/to/profuse_data:/path/to/profuse_data \
  experiments/scripts/generate_dataset/slurm_launcher.sh cafa5_temporal.sh
DATA_DIR=/path/to/profuse_data sbatch --time=05:00:00 \
  experiments/scripts/generate_dataset/slurm_launcher.sh pdbch_structural_split.sh
```

## Split consistency

For dataset-backed training and inference, use a dataset with persisted `train` / `val` / `test` assignments: then
training and inference read the same records. If `val` is missing, the data module splits the training records on
the fly with `random_state=42`; that is deterministic but not saved with the dataset. To persist a split once and
use it for both:

```bash
profuse create-split random --dataset profuse-cafa5 --seed 42 --test-ratio 0.1 --val-ratio 0.1
```
