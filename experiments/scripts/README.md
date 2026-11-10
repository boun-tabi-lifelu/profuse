# Experiment scripts

Shell and Python helpers for repeated train / predict / benchmark runs, alignment baselines, ensembles, embeddings
and dataset generation. The commands behind the paper's results, with the settings of the reported runs, are in
[experiments/paper_reproduction.md](../paper_reproduction.md) (the "paper guide" below); several scripts here follow
those settings and cite its sections.

Conventions:

- Paths are relative to the repository root unless absolute. Every script finds the repository from its own
  location, so it can be started from any directory; data paths default to `data/` and can be changed with
  `PROFUSE_DATA_DIR` or the variables each script lists in its header.
- `PYTHON_BIN` selects the Python interpreter (default: `python`). `profuse` is used when it is on `PATH`, else
  `python -m profuse.cli`.
- Select GPUs with `CUDA_VISIBLE_DEVICES`; no script sets a GPU id.
- Dry runs print the commands instead of running them: `--dry-run` for `run/*_splits.sh` and the wrappers built on
  them, `DRY_RUN=1` for `meanpoolmlp/run_meanpoolmlp_cafa3_cafa5_drift.sh`, `foldseek/run_foldseek_pdbch.sh`,
  `embed.sh`, `eval_cafa3.sh` and `generate_dataset/`.
- Aspects run in the order `MFO`, `BPO`, `CCO` (`lib/splits.sh`); `ASPECTS` (e.g. `ASPECTS=BPO` or
  `ASPECTS="MFO CCO"`) selects a subset for the `run/*_splits.sh` runners and the wrappers built on them.

## Scripts

Model and baseline runners are in a folder named after the model or tool (the paper's names, e.g. `meanpoolmlp/`,
`structgnn/`, `foldseek/`), as `run_<model>[_<variant>]_<benchmark>[_<experiment>].sh`; the generic runners are in
`run/`, the helpers of the paper guide in `paper/`.

| Path | Purpose |
|---|---|
| `lib/common.sh` | Shared shell helpers (`log`, `die`, `run_cmd` with dry run, repository root, `PROFUSE_DATA_DIR` default). |
| `lib/splits.sh` | Aspect order; `ASPECTS` selects a subset. |
| `lib/memmap_inference.sh` | Inference overrides that read ESM-1b residues from a memmap store (used by the `*_cafa5_memmap.sh` runners). |
| `run/train_and_benchmark_splits.sh` | Train a model per aspect (`profuse.train`), then `profuse benchmark run` (`--skip-benchmark`: train only); optional runtime split. |
| `run/inference_splits.sh` | Predict the `val` or `test` split per aspect from trained checkpoints (`profuse.inference`). |
| `run/baseline_and_benchmark_splits.sh` | Alignment baseline per aspect (`profuse.baseline`, `mode=train_eval`), then benchmark. |
| `run/ensemble_and_benchmark_splits.sh` | Ensemble per aspect from `ensemble_members/<prefix>_<aspect>.yaml` (`profuse.ensemble`), then benchmark. |
| `paper/` | Helpers of the paper guide's commands ([below](#paper-helpers)). |
| `proteincnn/run_proteincnn_onehot.sh` | ProteinCNN (one-hot, `model=deepgoplus`) through the train runner; CAFA3 variants with a support threshold. |
| `deepgoplus/run_deepgoplus_cafa3.sh` | DeepGOPlus on CAFA3: the weighted sum of ProteinCNN and DIAMOND or MMseqs2, without threshold or with 50. |
| `deepgoplus/run_deepgoplus_cafa3_pipeline.sh` | The CAFA3 DeepGOPlus pipeline: ProteinCNN (without threshold, s50), MMseqs2 and DIAMOND baselines, both combinations. |
| `diamond/run_diamond_cafa3.sh` | DIAMOND baseline on CAFA3 (bitscore scoring) through the baseline runner. |
| `mmseqs2/run_mmseqs2_cafa3.sh` | MMseqs2 baseline on CAFA3 (bitscore x identity) through the baseline runner. |
| `meanpoolmlp/run_meanpoolmlp_cafa3_split_sensitivity.sh` | MeanPoolMLP on the four CAFA3 repartitions: train, predict, score as in the paper (Sections 3.8, 4, 5; [cafa3_split_sensitivity.md](../cafa3_split_sensitivity.md)). |
| `meanpoolmlp/run_meanpoolmlp_cafa3_cafa5_drift.sh` | MeanPoolMLP for one CAFA3/CAFA 5 data-ontology drift condition and aspect: train, predict, benchmark ([cafa3_cafa5_drift.md](../cafa3_cafa5_drift.md)). |
| `crossattnfusion/run_crossattnfusion_cafa5_memmap.sh` | CrossAttnFusion (anc2vec) with the PFresGO-derived recipe of the paper (Section 3.6) on the residue memmap ([crossattnfusion.md](../crossattnfusion.md)). |
| `structgnn/run_structgnn_onehot_pdbch.sh` | StructGNN (One-hot) on PDBch with the reported settings (paper guide, Section 3.9; [pdbch.md](../pdbch.md)). |
| `structgnn/run_structgnn_esm_pdbch.sh` | StructGNN (ESM) on PDBch with the reported settings (paper guide, Section 3.9; [pdbch.md](../pdbch.md)). |
| `foldseek/run_foldseek_pdbch.sh` | Foldseek baseline on PDBch, `bitscore_identity` or `tm_score` transfer, per aspect (paper guide, Section 6; [pdbch.md](../pdbch.md)). |
| `go_term_decoder/run_go_term_decoder_cafa5_memmap.sh` | GO-term decoder model (`protein_go_term_decoder_anc2vec`) on the residue memmap; not a paper model. |
| `residue_attention_mlp/run_residue_attention_mlp_cafa5_memmap.sh` | Residue-attention model (`protein_go_residue_attention_anc2vec`) on the residue memmap; not a paper model. |
| `embed.sh` | Protein or residue embeddings of a dataset (`profuse/embed_protein.py`). |
| `embed_pdbch_esm1b.sh` | ESM-1b residue shards for PDBch (`data/embeddings/pdb_esm1b`), the input of StructGNN (ESM). |
| `eval_cafa3.sh` | `profuse benchmark run cafa3` with term filters for every `predictions/cafa3/**/predictions_*.csv`. |
| `generate_dataset/*.sh` | Dataset generation steps and their SLURM launcher ([below](#dataset-generation)). |
| `compute_ia.py` | IA file from a benchmark's train + val annotations. |
| `extract_ground_truth.py` | Annotations of one split of a registered benchmark, one `protein GO-term` pair per line. |
| `compare_term_slice_results.py` | Compare two benchmark result directories across All and term-filtered slices. |
| `summarize_torch_checkpoint.py` | Keys and tensor sizes of a checkpoint. |
| `rewrite_hf_checkpoints_without_optimizer_states.py` | Remove `optimizer_states` from checkpoints on the Hugging Face Hub (dry run unless `--apply`). |

### Paper helpers

`paper/` holds the helpers that the commands of [paper_reproduction.md](../paper_reproduction.md) call; each takes its
paths as arguments (`--help`) and is described in the guide section that uses it.

| Path | Purpose | Paper guide |
|---|---|---|
| `paper/build_cafa5_residuemean_store.py` | profuse-cafa5 protein-level ESM-1b: per-protein means over the trimmed residue memmap | Section 2.2 |
| `paper/build_cafa3_residuemean_store.py` | CAFA3 protein-level ESM-1b residue means (live ESM-1b) | Section 2.2 |
| `paper/make_infer_dataset.py` | test-only copy of profuse-cafa5 with the original protein IDs (the inference dataset) | Section 2.2 |
| `paper/retarget_store.py` | point a run's saved feature store at another store (C3 → C5 transfer) | Section 3.8 |
| `paper/predict_fasta.py` | predictions for a FASTA file (ProteinCNN on CAFA3 min50) | Section 4 |
| `paper/build_pdbch_scoring.py` | PDBch scoring inputs (`inputs`) and the Foldseek novelty subset `struct_tm50` (`novelty`) | Section 5 |
| `paper/seed_ensemble.py` | seed ensemble: mean score per (protein, term) over prediction files, a missing pair counting as 0 | Section 8 |
| `paper/build_cafa5_nklk_inputs.py` | CAFA 5 NK/LK targets: inference dataset, per-aspect query FASTAs, ESM-1b target stores | Section 9 |
| `paper/predict_cafa5_nklk.sh` | predictions of the NK/LK targets of one aspect with one trained run | Section 9 |
| `paper/make_cafaeval_inputs.py` | one cafaeval entry file from per-aspect prediction CSVs | Section 9 |

## Outputs of the split runners

- Train runner: run directory `models/<dataset_name>/<ASPECT>/<exp_prefix>_<aspect>/`, predictions
  `predictions/<benchmark_id>/<run_tag>/predictions_<ASPECT>_<exp_prefix>_<aspect>.csv`, metrics
  `results/<benchmark_id>/<run_tag>/<aspect>/`.
- Baseline runner: work directory `models/<benchmark_id>/<ASPECT>/<baseline_type>/`, predictions
  `predictions/<benchmark_id>/<run_tag>/predictions_<ASPECT>_<baseline_type>.csv`, metrics as above.
- Ensemble runner: predictions `predictions/<benchmark_id>/<run_tag>/predictions_<ASPECT>_<exp_prefix>_<aspect>.csv`,
  metrics as above.
- Inference runner: `predictions/<output_id>/<run_tag>/<split>/predictions_<ASPECT>_<exp_prefix>_<aspect>.csv`.

`<aspect>` is the aspect in lower case. PDBch runs are benchmarked with GO 2019-11-01
(`$PROFUSE_DATA_DIR/raw/go/2019-11-01/go-basic.obo`) unless `--go-obo` is given.

## Usage

Split runners (each takes `--help`; `--train-override`, `--inference-override` and `--ensemble-override` add Hydra
overrides, also per aspect with the `-mfo`, `-bpo` and `-cco` forms):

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

# baseline with a runtime temporal split
bash experiments/scripts/run/baseline_and_benchmark_splits.sh \
  --baseline-type diamond --dataset-name cafa5_t0 --benchmark-task cafa5 --run-tag diamond_temporal_runtime \
  --split-type temporal --split-dataset cafa5_t0 --split-dataset-t1 cafa5_t1

# ensemble from experiments/configs/ensemble_members/cafa3_deepgoplus_diamond_<aspect>.yaml
bash experiments/scripts/run/ensemble_and_benchmark_splits.sh \
  --dataset cafa3 --benchmark-task cafa3 --run-tag deepgoplus_diamond_ensemble \
  --exp-prefix deepgoplus_diamond_ensemble_cafa3 --ensemble-members-prefix cafa3_deepgoplus_diamond
```

DeepGOPlus on CAFA3: ProteinCNN (one-hot), the alignment baselines and their combinations (a support threshold of 10
or 50 trains on the released `profuse-cafa3-l-min10` / `profuse-cafa3-l-min50`; the s50 combinations read the s50
runs from `models/profuse-cafa3-l-min50/`; the run tags `deepgoplus_vanilla` and `deepgoplus_s50` are the names the
ensemble member configs read):

```bash
bash experiments/scripts/proteincnn/run_proteincnn_onehot.sh cafa3 deepgoplus_vanilla
bash experiments/scripts/proteincnn/run_proteincnn_onehot.sh cafa3 deepgoplus_s50 50
bash experiments/scripts/mmseqs2/run_mmseqs2_cafa3.sh
bash experiments/scripts/diamond/run_diamond_cafa3.sh
bash experiments/scripts/deepgoplus/run_deepgoplus_cafa3.sh diamond          # or: mmseqs2, diamond 50, mmseqs2 50
bash experiments/scripts/deepgoplus/run_deepgoplus_cafa3_pipeline.sh --dry-run   # the above except the s50 combinations
```

StructGNN and Foldseek on PDBch ([pdbch.md](../pdbch.md); data `data/benchmarks_dep/PDBch`, `PDBCH_DIR`; for ESM
first build the uid-keyed residue memmap, `ESM_STORE`, with `embed_pdbch_esm1b.sh` and pdbch.md, Section 1):

```bash
SEED=1 bash experiments/scripts/structgnn/run_structgnn_onehot_pdbch.sh     # all aspects, then benchmark
SEED=2 ASPECTS=BPO bash experiments/scripts/structgnn/run_structgnn_esm_pdbch.sh --skip-benchmark
SEED=1 bash experiments/scripts/structgnn/run_structgnn_esm_pdbch.sh --dry-run
bash experiments/scripts/foldseek/run_foldseek_pdbch.sh tm_score            # FOLDSEEK, DRY_RUN=1
```

MeanPoolMLP runs:

```bash
# drift conditions: ref_d3o3_min10 | d3o5_min10 | d3o3_to_d5o5_min10 | ref_d5o5_min10
CONDITION=ref_d5o5_min10 ASPECT=BPO SEED=1 DRY_RUN=1 \
  bash experiments/scripts/meanpoolmlp/run_meanpoolmlp_cafa3_cafa5_drift.sh
# CAFA3 repartitions; needs data/scoring/cafa3_manifest.csv (paper guide, Section 5)
SEED=1 bash experiments/scripts/meanpoolmlp/run_meanpoolmlp_cafa3_split_sensitivity.sh
```

Residue-memmap runners (store `data/embedding_store/profuse-cafa5-esm1b-residue-all-trimmed-memmap`, `MEMMAP_STORE`;
`ACTION=train|infer|evaluate|all`, `SPLIT=test|val`; aspects from `ASPECTS="MFO BPO CCO"` or `ASPECT=<A>`, by default
MFO for the first two and all three for the third; no dry-run mode):

```bash
ASPECTS="MFO BPO CCO" SEED=1 bash experiments/scripts/crossattnfusion/run_crossattnfusion_cafa5_memmap.sh
ACTION=infer SPLIT=val ASPECT=BPO bash experiments/scripts/go_term_decoder/run_go_term_decoder_cafa5_memmap.sh
ASPECT=CCO bash experiments/scripts/residue_attention_mlp/run_residue_attention_mlp_cafa5_memmap.sh
```

Embeddings and evaluation:

```bash
DRY_RUN=1 bash experiments/scripts/embed.sh profuse-cafa5 data/embeddings/profuse-cafa5-esm1b-all
bash experiments/scripts/embed_pdbch_esm1b.sh                  # PDBCH_DIR, OUTPUT_DIR
DRY_RUN=1 bash experiments/scripts/eval_cafa3.sh               # TERM_FILTERS, RESULT_SUBDIR, OVERWRITE=1
```

Python helpers:

```bash
python experiments/scripts/compute_ia.py --benchmark data/benchmarks/cafa3
python experiments/scripts/extract_ground_truth.py --benchmark profuse-cafa5 --split test --output ground_truth_test.txt
python experiments/scripts/compare_term_slice_results.py --left-dir results/a/mfo --right-dir results/b/mfo
python experiments/scripts/summarize_torch_checkpoint.py models/<dataset>/<ASPECT>/<exp_name>/checkpoints/best_model.ckpt
python experiments/scripts/rewrite_hf_checkpoints_without_optimizer_states.py --author <hf-org> --prefix deepgoplus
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
training and inference read the same records. If `val` is missing, the datamodule splits the training records on the
fly with `random_state=42`; that is deterministic but not saved with the dataset. To persist a split once and use it
for both:

```bash
profuse create-split random --dataset profuse-cafa5 --seed 42 --test-ratio 0.1 --val-ratio 0.1
```
