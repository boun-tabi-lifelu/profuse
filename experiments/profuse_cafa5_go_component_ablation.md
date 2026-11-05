# `profuse-cafa5` GO Representation Ablation

> **Final test set (2026-11-05).** Results here use the earlier profuse-cafa5 val/test files. The final releases keep only each protein's target aspects under the CAFA 5 13-code evidence rule (test: 582 proteins, 10,916 annotations; training unchanged); see [profuse_cafa5_final.md](profuse_cafa5_final.md). The models and predictions behind the paper tables are collected in `outputs/paper_final/`.

This guide runs the GO term representation experiment on
`profuse-cafa5-l-min10` with the latent protein-GO fusion model. It isolates
the GO-side representation while keeping the protein encoder fixed to pooled
ESM1b embeddings.

Use the shared conventions in [experiments_overview.md](experiments_overview.md)
first.

## Experiment Grid

| GO representation | Script name | Hydra model config | Objective configs |
| --- | --- | --- | --- |
| frozen anc2vec | `anc2vec` | `protein_go_fusion_anc2vec` | `bce`, `bceclass` |
| learned term index embeddings | `index` or `precomputed` | `protein_go_fusion_precomputed` | `bce`, `bceclass` |
| frozen SBERT GO text embeddings | `sbert` | `protein_go_fusion_sbert` | `bce`, `bceclass` |

The resulting run matrix is:

| GO emb. | Obj. |
| --- | --- |
| anc2vec | BCE |
| anc2vec | BCEClass |
| Index | BCE |
| Index | BCEClass |
| SBERT | BCE |
| SBERT | BCEClass |

The model family is `ProteinGOFusion`: pooled ESM1b protein embeddings and a
GO encoder are fused through the latent fusion block, followed by the classwise
refinement head.

## Shared Setup

```bash
cd /cta/users/guludogan/profuse
export ROOT=$PWD
export GPU=2
export EPOCHS=50

export BENCHMARK_ID=profuse-cafa5-l-min10
export BENCHMARK_DIR=$ROOT/data/benchmarks/$BENCHMARK_ID
export CAFA5_EMBED_DIR=$ROOT/data/embeddings/profuse-cafa5-esm1b-all
export ANC2VEC_GO_EMBED_DIR=$ROOT/data/embeddings/profuse-cafa5-anc2vec-go
export CAFA5_OBO=$ROOT/data/benchmarks/cafa5/go-basic.obo
export CAFA5_IA=$ROOT/data/benchmarks/cafa5/IA.txt
```

Create pooled ESM1b embeddings once if they are missing:

```bash
python -m profuse.embed_protein \
  dataset=profuse-cafa5 \
  encoder=esm1b \
  pooling=mean \
  +embed_protein=profuse_cafa5_esm1b
```

Create the anc2vec GO embedding cache once if it is missing:

```bash
python scripts/build_anc2vec_embeddings.py \
  --obo "$CAFA5_OBO" \
  --output-dir "$ANC2VEC_GO_EMBED_DIR"
```

## Runner

The runner is:

```bash
bash experiments/scripts/run_profuse_cafa5_go_component_ablation.sh
```

It defaults to:

```bash
GO_EMBEDDINGS="anc2vec index sbert"
OBJECTIVES="bce bceclass"
SPLITS="val test"
```

Output roots default to:

- `models_go2/<benchmark_id>/<aspect>/<run_name>/`
- `predictions_go2/<run_name>/{val,test}/`
- `results_go2/<run_name>/{val,test}/`

## One-Seed Run

Run one seed for all aspects:

```bash
cd /cta/users/guludogan/profuse

GPU=2 \
SEED=1 \
EPOCHS=50 \
ASPECTS="BPO CCO MFO" \
GO_EMBEDDINGS="anc2vec index sbert" \
OBJECTIVES="bce bceclass" \
SPLITS="val test" \
bash experiments/scripts/run_profuse_cafa5_go_component_ablation.sh
```

The seeded command appends `_seed1` to run names, for example:

```text
go_protein_go_fusion_anc2vec_bce_mfo_seed1
go_protein_go_fusion_precomputed_bceclass_bpo_seed1
go_protein_go_fusion_sbert_bceclass_cco_seed1
```

For a quick branch smoke test:

```bash
GPU=2 \
SEED=101 \
EPOCHS=2 \
ASPECTS=MFO \
GO_EMBEDDINGS="anc2vec index sbert" \
OBJECTIVES="bce bceclass" \
SPLITS=test \
bash experiments/scripts/run_profuse_cafa5_go_component_ablation.sh
```

## Paper-Style Single Run Names

The table-rendering scripts currently expect unseeded run names:

```text
go_protein_go_fusion_{anc2vec|precomputed|sbert}_{bce|bceclass}_{aspect}
```

To create outputs directly consumable by those scripts, omit `SEED`:

```bash
GPU=2 \
EPOCHS=50 \
ASPECTS="BPO CCO MFO" \
GO_EMBEDDINGS="anc2vec index sbert" \
OBJECTIVES="bce bceclass" \
SPLITS="val test" \
bash experiments/scripts/run_profuse_cafa5_go_component_ablation.sh
```

## Result Tables

The paper reports AUPR<sub>t</sub> (`aupr_term_macro`) per term bin:

- Table 5 (main text): training-frequency bins 10–20 / 20–50 / 50–100 / 100+.
- IA bins (main text): 0–1 / 1–2 / 2–4 / 4+, using the IA file passed to the evaluator
  (`data/benchmarks/cafa5/IA.txt`). `ia:0-0` is also evaluated and written to the CSV.
- Depth bins (supplement): 0–4 / 4–7 / 7–10, shortest path from the root.

`frequency` in `--term-filters` is the number of training proteins annotated with
the term (after propagation), read from the benchmark's train split. Use
`support:` to bin by positives in the evaluated ground truth instead. Results in
`results_go2/` predate this change: their `frequency` bins are test-set support.

Re-evaluate the reported cells (3 representations × 2 objectives × 3 aspects = 18
jobs) from the existing predictions, without retraining:

```bash
TF='frequency:0-10;frequency:10-20;frequency:20-50;frequency:50-100;frequency:100-max;ia:0-0;ia:0-1;ia:1-2;ia:2-4;ia:4-max;depth:0-4;depth:4-7;depth:7-10;depth:10-max'
export TF
for REP in anc2vec precomputed sbert; do for OBJ in bce bceclass; do for ASP in MFO BPO CCO; do
  echo "go_protein_go_fusion_${REP}_${OBJ}_${ASP,,} $ASP ${ASP,,}"
done; done; done | xargs -P 9 -L 1 bash -c '
  OUT=results_go_trainfreq/$0/test/$2; mkdir -p "$OUT"
  profuse benchmark run data/benchmarks/profuse-cafa5-l-min10 \
    predictions_go/$0/test/predictions_$1_$0.csv \
    --split test --go-obo data/benchmarks/cafa5/go-basic.obo --ia-file data/benchmarks/cafa5/IA.txt \
    --n-cpu 8 --term-filters "$TF" --save-dir "$OUT" > "$OUT/eval.log" 2>&1'
```

Render the three tables, plus a before/after comparison of Table 5. Each table is
written as a complete booktabs table (`go_<prop>_auprt_table.tex`), as body rows
only (`go_<prop>_auprt_rows.tex`), as a CSV, and with the evaluable terms per bin.
The depth table leaves out depth 10+ (1 BPO term, none in CCO/MFO); the CSV keeps it.

```bash
python experiments/scripts/render_go_term_slice_tables.py \
  --results-root results_go_trainfreq \
  --old-results-root results_go2 \
  --out-dir results_go_trainfreq/tables
```

## Paired Comparison of Representations and Objectives

The tables average AUPR over terms, so small gaps between rows can come from a few
terms. `compare_go_term_aupr_paired.py` compares models on the same terms instead:
BCEClass − BCE for each representation, and SBERT − Index, anc2vec − Index and
SBERT − anc2vec for each objective, overall and within each training-frequency,
IA and depth bin, with 95% bootstrap intervals over terms.

```bash
python experiments/scripts/compare_go_term_aupr_paired.py \
  --results-root results_go_trainfreq \
  --out-dir results_go_trainfreq/tables
```

- It recomputes each term's AUPR as the evaluator does, with the root terms
  excluded like `profuse benchmark run` (`--exclude-generic` defaults to true), and
  stops if the per-term means differ from the reported `aupr_term_macro`.
- Outputs: `per_term_aupr_<aspect>.csv` (per-term AUPR of all six models with
  training frequency, IA, depth and test support) and
  `paired_term_aupr_comparisons.csv`.
- The intervals cover term sampling only. With one training seed per cell they
  do not include seed-to-seed variance.

## Published Runs and Extra Seeds

The published Table 5 models (`models_go/go_protein_go_fusion_*`, trained
2026-05-01) use a latent fusion with cosine scoring, a learned logit scale and a
learned per-term bias, trained with AdamW and global gradient-norm clipping at 0.1.
`LatentFusion` supports these options again (`scoring`, `use_logit_scale`,
`learn_term_bias`; off by default). The anc2vec and SBERT checkpoint configs were
revised from `go_encoder.embedding_dim` to `output_dim` (in `checkpoints/config.yaml`
and in the `.ckpt` hyper-parameters; originals in `models_go/_backup_pre_output_dim/`).
With that, inference from the 18 published checkpoints reproduces
`predictions_go/` exactly.

`run_go_ablation_seeds.py` trains more seeds of the 18 reported cells from each
published run's own training config (same model, fixed `pos_weight`, optimizer and
early stopping), adds `seed=<N>` and `trainer.gradient_clip_val=0.1`, then predicts
the test split and evaluates it with the term filters above. It writes
`models_go_seeds/`, `predictions_go_seeds/` and `results_go_seeds/` (run names end
in `_seed<N>`), skips finished steps, and runs `--slots-per-gpu` jobs per GPU. Three
seeds (54 jobs) took about 3 hours on three GPUs; BPO runs take about an hour each.

```bash
WT=<worktree or checkout with the code to use; data/ must resolve>
cd "$WT" && WANDB_MODE=offline python /path/to/profuse/experiments/scripts/run_go_ablation_seeds.py \
  --root /path/to/profuse --code-dir "$WT" --seeds 1 2 3 --gpus 0 1 2 --slots-per-gpu 3
```

Pool the published run and the seeds (tables show mean±SD over the runs;
`go_first_run_vs_others.csv` compares the published run with the seeds):

```bash
python experiments/scripts/render_go_term_slice_tables.py \
  --run results_go_trainfreq --run results_go_seeds:_seed1 \
  --run results_go_seeds:_seed2 --run results_go_seeds:_seed3 \
  --out-dir results_go_seeds/tables

python experiments/scripts/compare_go_term_aupr_paired.py --workers 6 \
  --run results_go_trainfreq,predictions_go, \
  --run results_go_seeds,predictions_go_seeds,_seed1 \
  --run results_go_seeds,predictions_go_seeds,_seed2 \
  --run results_go_seeds,predictions_go_seeds,_seed3 \
  --out-dir results_go_seeds/tables
```

In the pooled paired comparison, per-term differences are averaged over the runs
before bootstrapping, and `runs_same_sign` counts the runs whose own difference has
the same sign as the pooled one.

## Useful Overrides

```bash
# Train only, skip inference/evaluation.
RUN_INFER=0 RUN_EVAL=0 bash experiments/scripts/run_profuse_cafa5_go_component_ablation.sh

# Reuse trained checkpoints and regenerate predictions/results.
RUN_TRAIN=0 RUN_INFER=1 RUN_EVAL=1 bash experiments/scripts/run_profuse_cafa5_go_component_ablation.sh

# Restrict to one representation/objective/aspect.
ASPECTS=MFO GO_EMBEDDINGS=anc2vec OBJECTIVES=bceclass \
  bash experiments/scripts/run_profuse_cafa5_go_component_ablation.sh

# Write to an isolated test location.
MODELS_ROOT=$ROOT/branch_test_outputs/go_models \
PREDICTIONS_ROOT=$ROOT/branch_test_outputs/go_predictions \
RESULTS_ROOT=$ROOT/branch_test_outputs/go_results \
SEED=101 EPOCHS=2 ASPECTS=MFO SPLITS=test \
  bash experiments/scripts/run_profuse_cafa5_go_component_ablation.sh
```
