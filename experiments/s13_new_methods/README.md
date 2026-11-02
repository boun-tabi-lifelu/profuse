# Runs behind the new methods of Table S13

This directory holds the scripts that produced the Table S13 rows for SPROF-GO, PFresGO and LatentFusion. They
also produced the ProteinCNN seed runs, the term-bin (frequency, depth and IA) tables, and the 5-seed checks
against the authors' code. The runs date from October and November 2026.

The scripts are committed **as they ran**:
- Paths are absolute (`/cta/users/guludogan/...`).
- Scripts read the ESM-1b residue store from an NVMe copy at `/tmp/guludogan/...`.
- They write to `outputs/`, `models/` and `predictions/`, none of which is in git.

Adapt the paths before rerunning.

## Code each run needs

| Runs | Code |
|---|---|
| SPROF-GO, all variants: MCLoss min10/min50, BCE with MCM on and off, label diffusion | branch `feat/sprof-go-esm1b` |
| ProteinCNN seeds (`proteincnn_seeds/job.sh` trains from the SPROF-GO worktree) | branch `feat/sprof-go-esm1b` |
| PFresGO (anc2vec, SBERT, learnt index) | branch `feat/pfresgo` |
| LatentFusion (clean protein store, min10 and min50) | `main` at 89d0b5d |
| Scoring (`profuse benchmark run`) | `main` |

`main`'s evaluation code reproduces the stored scores exactly: re-scoring a stored SPROF-GO prediction with it gave
byte-identical metrics on the same ground truth (446 proteins).

## Data

- **Benchmarks:**
  - `data/benchmarks/profuse-cafa5` is the S13 ground truth: the unrestricted test annotations. Its
    `test_trainvalref.csv` defines the Low-hom. subset, `seq_30`.
  - min10 runs use `data/benchmarks/profuse-cafa5-l-min10`.
  - `cafa5/go-basic.obo` and `cafa5/IA.txt`.
- **min50:** the `profuse-cafa5-L-min50` cut release, i.e. `data/releases_cut/profuse-cafa5-L-min50.zip`, also on
  the private HF repo `lifelu/profuse-datasets-cut`. Its 15 `X_1` test IDs are fixed.
  - The scripts read it unzipped from `outputs/sprof_go_esm1b/bpo_probes/data/profuse-cafa5-L-min50`. That copy
    has the same content; its test annotations only have CRLF line endings.
- **ESM-1b residues:** `data/embedding_store/profuse-cafa5-esm1b-residue-all-trimmed-memmap`.
- **Clean protein-level ESM-1b store (LatentFusion):** `data/embeddings/profuse-cafa5-esm1b-all-residuemean`, built
  by `latentfusion/build_residuemean_store.py`. Each vector is the mean of a protein's rows in the residue memmap.
  The older `profuse-cafa5-esm1b-all` store was mean-pooled over padded batches, so it is not used; branch
  `fix/reduce-pooling-padding` fixes the pooling bug behind it.
- **GO embeddings:**
  - anc2vec: `data/embeddings/profuse-cafa5-anc2vec-go`.
  - SBERT: the precomputed store named in the model configs.
- **Label-diffusion references:** each `post_pipeline.sh` builds a train+val DIAMOND reference once, under
  `<run dir>/diffusion/<ASPECT>/`. Later diffusion runs reuse it, serialized per directory.

## Layout

| Directory | Produces |
|---|---|
| `sprof_go/v2_random/` | SPROF-GO min10, MCLoss, seeds 1–5: training, full-test prediction, 5-seed mean, diffusion, S13 scoring |
| `sprof_go/min50/` | the same on profuse-cafa5-L-min50 |
| `sprof_go/bce/` | the BCE variant on min10 and min50: each checkpoint predicted with MCM on and off (`inference.apply_hierarchy_constraint`), each ± diffusion, plus 5-seed means |
| `sprof_go/bpo_probes/`, `wide_bpo/`, `lr_sweep/` | the BPO and lr probes reported in `experiments/sprof_go_esm1b.md` (the BCE probe is BCE BPO min10 seed 1) |
| `pfresgo/` (`train_one.sh`, `post_pipeline.sh`, `post_single.sh`, `run_all.sh`) | PFresGO anc2vec min10, seeds 1–5; the recipe is in `experiments/pfresgo_esm1b.md`, "Settings used for the reported runs" |
| `pfresgo/go_reps/`, `pfresgo/go_reps_5seed/` | SBERT and learnt-index queries: seed 1, then seeds 2–5; term-bin slices and bin tables (`render_slice_tables_5seed.py`) |
| `pfresgo/min50/` | PFresGO anc2vec on profuse-cafa5-L-min50, seeds 1–5 |
| `pfresgo/ln_check/`, `pfresgo/general/` | the residue-LayerNorm check and the general comparison table |
| `latentfusion/` | the clean-store store builder; `run_clean.py` (min10: 3 representations × BCE/BCE-class × seeds 1–5, with slices and S13); 5-seed means; ranking tables |
| `latentfusion/min50/` | LatentFusion BCE on profuse-cafa5-L-min50, 3 representations × seeds 1–5 |
| `proteincnn_seeds/` | ProteinCNN (ESM, One-Hot) on min10 and min50, seeds 1–5, 60 runs (`run_all_v2.sh` drives `job.sh`) |
| `tables/` | S13 tables (`make_table.py` scores 5-seed means; `make_table_seeds.py` gives mean ± SD over per-seed scores), per-seed diffusion and scoring (`per_seed/`), the authors'-code table, and the term-bin slices for ProteinCNN, SPROF-GO and the alignment baselines |

## LatentFusion base configs

The LatentFusion runs start from the published GO-ablation runs' own configs (`models_go/<run>/checkpoints/config.yaml`),
not from `model=protein_go_fusion_*`. The current model configs differ from what those runs trained with:
- fusion hidden 512 and latent 256, instead of hidden 1024 and latent 512;
- no cosine scoring, logit scale or per-term bias;
- a plateau scheduler added.

`latentfusion/configs/` holds the 18 published configs (3 representations × BCE/BCE-class × 3 aspects). Only their
label-space content is removed, by `strip_published_configs.py`:
- the embedded min10 label maps, or the learnt index's `term2id`;
- the BCE-class `pos_weight` array, which is recomputed from the training labels;
- the label-space sizes, now `${dataset.num_classes}`.

The drivers, as run, read `models_go/`. To rerun them, point them at `configs/` with `--config-path`/`--config-name`.
`min50/run_min50.py` shows the dataset overrides for another benchmark.

## Not included

- **The authors'-code replication directories** (`outputs/{sprof_go_esm1b,pfresgo_esm1b}/their_code`). PFresGO's
  code has no license. Only the comparison table script is here.
- **Superseded drivers:** SPROF-GO v1, which used offset-sampler batch order, and ProteinCNN's `run_all.sh`, which
  was replaced by `run_all_v2.sh`.
- **One-off operations scripts:** store copies and restarts.
