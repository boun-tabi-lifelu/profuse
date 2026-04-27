# Ranking Loss Inductive Bias Ablation

Tests the hypothesis that a ranking loss (ZLPR) provides a useful inductive
bias only when the architecture leaves the ranking problem unsolved.

## Motivation

Multi-label GO prediction can be framed as either (a) *C independent binary
decisions* or (b) *a ranking problem* — which GO terms are more relevant than
others for this protein. These framings are not equivalent when the model's
scoring function couples labels.

A per-term MLP (`ESM → MLP → logits[C]`) assigns each GO term its own
neuron, bias, and decision boundary. Labels are independent by construction;
the model already has the capacity to solve ranking implicitly. A shared
scoring function (`score(p, GO_i) = f(p_emb, go_emb)`) evaluates all labels
in a common representation space with no per-term inductive bias. Here,
correct relative ordering must come from the loss.

**Hypothesis:** ZLPR improves performance for the fusion architecture (where
ranking is a structural challenge) but not for the MLP (where per-term
classifiers already resolve it). The interaction effect — ZLPR × Architecture
— is the quantity of interest.

## Experiment Grid

Both objectives run on the same split (`profuse-cafa5-l-min10_random_tv`) so
that loss function is the only variable changing within each architecture
group.

| Architecture | Loss | Run suffix |
|---|---|---|
| ESM1b → MLP | BCE | `protein_esm1b_mlp_bce` |
| ESM1b → MLP | ZLPR | `protein_esm1b_mlp_zlpr` |
| ESM1b + GO encoder → Fusion | BCE | `protein_esm1b_go_fusion_bce` |
| ESM1b + GO encoder → Fusion | ZLPR | `protein_esm1b_go_fusion_zlpr` |

Expected outcome:

|  | BCE | ZLPR | Δ |
|---|---|---|---|
| MLP | strong | ≈ same or worse | ≈ 0 |
| Fusion | weaker | better | positive |

A significant interaction (ZLPR helps Fusion but not MLP) confirms the
hypothesis. A null result (ZLPR uniformly helps or uniformly doesn't) would
suggest the architecture is not the governing factor.

## Model Configs

| Architecture key | Hydra model config | Components |
|---|---|---|
| `mlp` | `component_protein_esm1b` | Precomputed ESM1b → MLP head |
| `fusion` | `component_protein_esm1b_go_latent` | Precomputed ESM1b + SimpleGO encoder → latent cross-modal fusion → classwise-refine head |

## Setup

```bash
export ROOT=$PWD
export ASPECT=MFO
export EPOCHS=50
export CAFA5_EMBED_DIR=$ROOT/data/embeddings/profuse-cafa5-esm1b-all
export CAFA5_OBO=$ROOT/data/benchmarks/cafa5/Train/go-basic.obo
export CAFA5_IA=$ROOT/data/benchmarks/cafa5/IA.txt
```

Build the base dataset and split once if not already present:

```bash
RUN_PREPARE_DATA=1 DRY_RUN=1 bash experiments/scripts/run_ranking_loss_arch_ablation.sh
RUN_PREPARE_DATA=1 bash experiments/scripts/run_ranking_loss_arch_ablation.sh
```

## Running the Grid

Dry-run to check commands:

```bash
DRY_RUN=1 bash experiments/scripts/run_ranking_loss_arch_ablation.sh
```

Full 2×2 for one aspect:

```bash
ASPECT=MFO GPU=0 bash experiments/scripts/run_ranking_loss_arch_ablation.sh
```

All aspects:

```bash
ASPECTS="MFO BPO CCO" GPU=0 bash experiments/scripts/run_ranking_loss_arch_ablation.sh
```

Useful partial runs:

```bash
# single cell: MLP + BCE only
COMPONENTS=mlp OBJECTIVES=bce bash experiments/scripts/run_ranking_loss_arch_ablation.sh

# single cell: Fusion + ZLPR only
COMPONENTS=fusion OBJECTIVES=zlpr bash experiments/scripts/run_ranking_loss_arch_ablation.sh

# train only, skip infer/eval
RUN_INFER=0 RUN_EVAL=0 bash experiments/scripts/run_ranking_loss_arch_ablation.sh

# eval only (models already trained)
RUN_TRAIN=0 RUN_INFER=0 bash experiments/scripts/run_ranking_loss_arch_ablation.sh
```

## Output Layout

```
models/<benchmark_id>/<aspect>/<run>/
predictions/<benchmark_id>/<run>/{val,test}/
results/<benchmark_id>/<run>/{val,test}/{mfo,bpo,cco}/
```

Where `<run>` follows the pattern `{component}_{objective}_{benchmark_id}_{aspect}`,
e.g. `protein_esm1b_go_fusion_zlpr_profuse-cafa5-l-min10_random_tv_mfo`.

## Interpreting Results

Read the Fmax and AUPR columns from `results/`. The key comparison is the
**loss effect within each architecture**:

- MLP: `bce` vs `zlpr` — expected near-zero or negative delta
- Fusion: `bce` vs `zlpr` — expected positive delta

A significant interaction is the main claim. If ZLPR hurts MLP calibration
(lower AUPR, extreme logits), that additionally supports the argument that the
ranking objective distorts well-separated scores.
