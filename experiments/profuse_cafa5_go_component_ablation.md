# `profuse-cafa5` GO Representation Ablation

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

Frequency bins:

```bash
python scripts/render_go_frequency_table.py \
  --results-root results_go2 \
  --output results_go2/go_frequency_table.tex
```

Depth bins:

```bash
python scripts/render_go_depth_table.py \
  --results-root results_go2 \
  --output results_go2/go_depth_table.tex
```

AUPR-term-only compact tables:

```bash
python scripts/render_go_frequency_auprt_table.py \
  --results-root results_go2 \
  --output results_go2/go_frequency_auprt_table.tex

python scripts/render_go_depth_auprt_table.py \
  --results-root results_go2 \
  --output results_go2/go_depth_auprt_table.tex
```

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
