# AttnPoolMLP (SPROF-GO's model) with ESM-1b Residue Embeddings

SPROF-GO (Yuan et al., *Briefings in Bioinformatics* 2023,
[biomed-AI/SPROF-GO](https://github.com/biomed-AI/SPROF-GO)) predicts GO terms from per-residue language-model
embeddings in three steps:

1. a residue MLP and 8-head attention pooling, followed by an output MLP;
2. training under a GO-hierarchy max constraint (C-HMCNN MCM + MCLoss);
3. homology label diffusion of the predictions over a DIAMOND graph (S2F).

SPROF-GO uses ProtT5-XL (1024-d) embeddings. AttnPoolMLP is SPROF-GO's model implemented in profuse
(`model=attn_pool_mlp_esm1b`); the paper reports it under this name, trained on ESM-1b residue embeddings (1280-d).

## Where the paper's commands are

The commands and settings of the reported runs are in [experiments/paper_reproduction.md](paper_reproduction.md)
(the "paper guide"); this page keeps what is specific to AttnPoolMLP.

| Step | Paper guide |
|---|---|
| ESM-1b residue store (`data/embedding_store/profuse-cafa5-esm1b-residue-all-trimmed-memmap`) | [Embeddings](paper_reproduction.md#embeddings) |
| AttnPoolMLP, shared recipe (the ESM1b-MLP head and optimiser): the primary AttnPoolMLP results | [AttnPoolMLP, shared recipe](paper_reproduction.md#attnpoolmlp-shared-recipe) |
| AttnPoolMLP, SPROF-GO recipe, BCE and MCLoss: the comparison with the authors' code, the training-configuration comparison and the hierarchy-constraint variants (+ MCM, + MCLoss) | [AttnPoolMLP, SPROF-GO recipe](paper_reproduction.md#attnpoolmlp-sprof-go-recipe-bce-and-mcloss) |
| Prediction on the profuse-cafa5 test set, with or without MCM | [Inference](paper_reproduction.md#inference) |
| Scoring | [Evaluation](paper_reproduction.md#evaluation) |
| +LD (label diffusion with the model scores as prior) | [Homology combinations](paper_reproduction.md#homology-combinations-ws-ld) |
| Seed ensembles (`experiments/scripts/paper/seed_ensemble.py`) and seed ensemble + LD | [Seed ensembles](paper_reproduction.md#seed-ensembles-and-the-cafa-5-stacking) |

## Components

| SPROF-GO | profuse | Config |
|---|---|---|
| Residue MLP + 8-head attention pooling (`input_block`, `hidden_block`, `ATFC`) | `MultiHeadAttentionPooling` (`profuse/models/pooling/attention.py`) | `pooling=attention` |
| Output MLP 2048 → 2048 → C | `FunctionPredictionHead` with `hidden_dims: [2048]` | `prediction_head/common_mlp` with the model's overrides |
| Hierarchy max at inference (`max(h * CM)`) | `HierarchyMaxConstraint` (`profuse/models/hierarchy.py`), applied by `BaseModel` in eval mode only | `hierarchy_constraint: max` in the model config |
| Hierarchy max in training (MCLoss) | `MaxConstraintLoss` (`profuse/models/losses/hierarchy.py`): BCE on the label-aware max | `objective=mcloss` |
| 5 models per ontology, averaged | 5 seeds, prediction files averaged | `seed=1..5`, then `experiments/scripts/paper/seed_ensemble.py` |
| Label diffusion (`label_diffusion.py`) | `LabelDiffusionBaseline` (`profuse/models/baselines/label_diffusion.py`); `LabelDiffusionCombiner` runs it on stored predictions | `baseline=label_diffusion`; `ensemble_combiner=sprofgo` |

The model config is [configs/model/attn_pool_mlp_esm1b.yaml](configs/model/attn_pool_mlp_esm1b.yaml).

How the pieces fit:

- The hierarchy is the GO DAG over `is_a` + `part_of` (the relations used for label propagation), restricted to the
  label map. It is built from `dataset.go_obo_path` when the model is bound to the dataset and is saved in the
  checkpoint.
- The max is taken on logits, which is equivalent because sigmoid is monotone, over a sparse pair list rather than
  SPROF-GO's dense (C, C) matrix. `tests/models/test_hierarchy.py` checks the result against SPROF-GO's formulas.
- In training the model passes raw logits to the objective, because MCLoss needs them. `objective=mcloss`
  reproduces C-HMCNN; `objective=bce` trains without the constraint, but the validation loss is still computed on
  the constrained predictions (eval mode).
- At prediction, `inference.apply_hierarchy_constraint` (default `true`) keeps the max; `false` removes it. The
  paper's AttnPoolMLP (shared recipe) predictions are made without it, the "+ MCM" rows with it (paper guide,
  [Inference](paper_reproduction.md#inference)).
- Label diffusion is transductive over the queries diffused together, and its prior is the model's scores in the
  model's label space (read from the predictions' `*.go_terms_to_ids.json` sidecar). The defaults of
  `baseline=label_diffusion` and `ensemble_combiner=sprofgo` are SPROF-GO's own: DIAMOND `--very-sensitive` with 25
  targets, e-value 1e-3, identity cutoff 0.1, λ = 1, training + validation proteins as reference. The paper uses
  these only for the comparison with the authors' code; its +LD searches like the DIAMOND baseline (sensitive, k=300) against the
  training proteins and diffuses all test proteins of an aspect at once ([paper guide](paper_reproduction.md#homology-combinations-ws-ld)).

## Differences from SPROF-GO

- **Embeddings:** ESM-1b truncates at 1,022 residues. SPROF-GO trains ProtT5 on sequences of up to 2,000 residues,
  dropping longer ones, and predicts on up to 5,000. There is no min-max scaling of inputs; the first LayerNorm
  handles scale.
- **Output MLP:** ReLU without a LayerNorm. SPROF-GO uses Linear → LeakyReLU → LayerNorm → Dropout → Linear.
  Weights use PyTorch's default init instead of Xavier.
- **Label set:** the benchmark vocabulary (`profuse-cafa5-L-min10`: terms with an annotation support of at least 10
  proteins; MFO 2,482 terms). SPROF-GO keeps terms with ≥ 50 samples (MF 790, BP 4,766, CC 667 in its paper).
- **Training budget (SPROF-GO recipe):** batch 16 and at most 20 epochs instead of SPROF-GO's batch 20 and 30 epochs;
  patience 4, lr 2e-4, betas (0.9, 0.99) and weight decay 1e-5 as in SPROF-GO.
- **Model selection:** early stopping and checkpointing monitor `val_loss`, which is the loss on the constrained
  validation predictions. The SPROF-GO paper says only "validation performance".
- **Label diffusion:** the graph diagonal is set to 1 explicitly (SPROF-GO relies on DIAMOND self-hits), and the
  kernel rows come from a sparse LU solve instead of a full sparse inverse. `tests/models/test_label_diffusion.py`
  compares the result with SPROF-GO's code.

## Training notes

Both recipes are commands of the paper guide ([shared](paper_reproduction.md#attnpoolmlp-shared-recipe), [SPROF-GO](paper_reproduction.md#attnpoolmlp-sprof-go-recipe-bce-and-mcloss)). Specific to this model:

- **Batch order.** Both recipes use plain shuffling (`dataset.shuffle_train=true`), not the offset sampler of the
  residue memmap. Batches of file-adjacent proteins are correlated: in an exploratory check they shared 1.6× (MFO) to
  2.8× (BPO) more GO terms than random pairs.
- **Storage.** Read the residue store from a local disk (copy it and pass the copy as
  `model.featuriser.cfg.precomputed_cfg.cache_dir`). From an HDD-backed pool, 15 concurrent runs were I/O-bound
  at 0.1–2.5 it/s each; from NVMe they ran at 5–9 it/s.
- **Loader-side featuriser.** With `+dataset.featurize_in_dataloader=true`, training moves the featuriser into the
  DataLoader and saves its config as `dataset.input_featuriser` in the run's `config.yaml`; inference uses it to
  rebuild the loader, also when `+inference.dataset.*` points at another dataset.

## Label diffusion with SPROF-GO's own settings

For a run of SPROF-GO's full pipeline (the configuration compared with the authors' code), diffuse the 5-seed mean with the
defaults of `baseline=label_diffusion`. This is the label-diffusion baseline route of the paper guide's
[homology combinations](paper_reproduction.md#homology-combinations-ws-ld) without its `k`, `sensitivity` and `include_val_in_reference`
overrides (variables as in the paper guide's [Training](paper_reproduction.md#training) section; `$MEAN5` is a seed ensemble written by
`seed_ensemble.py`, [Seed ensembles](paper_reproduction.md#seed-ensembles-and-the-cafa-5-stacking)):

```bash
MEAN5=predictions/attnpoolmlp_sprofgo_bce_${a}_mean/predictions_$A.csv
LMAP=predictions/attnpoolmlp_sprofgo_bce_${a}_seed1/predictions_$A.go_terms_to_ids.json   # any seed's sidecar
python -m profuse.baseline mode=train_eval baseline=label_diffusion baseline.prior_predictions=$MEAN5 \
  baseline.prior_label_map=$LMAP \
  dataset=profuse-cafa5 dataset.source=$REL/profuse-cafa5 dataset.format=null dataset.dataset_name=profuse-cafa5 \
  dataset.download_if_missing=false dataset.go_obo_path=$OBO dataset.aspect=$A \
  exp_name=ld_sprofgo_$a baseline.work_dir=combined/ld_sprofgo_reference/$A \
  output_dir=combined/ld_sprofgo/attnpoolmlp_sprofgo_bce_${a}_mean
```

`seed_ensemble.py` writes no label-map sidecar, so `baseline.prior_label_map` names a seed's (without it the baseline
looks for `${MEAN5%.csv}.go_terms_to_ids.json`). Without `baseline.prior_predictions` only the reference labels are
diffused (homology only; the paper's zero-prior LD passes an empty prior file in a model's label space
instead).

## Cost

- **SPROF-GO paper (ProtT5, RTX 3090):** about 40 min per model for MF and CC, and about 2 h for BP.
- **Here:** data loading dominates, not the model. On random inputs at batch 20, the forward + backward pass took
  about 0.2 / 0.3 / 1.0 min per epoch for MF / CC / BP on an H200 with SPROF-GO's dense hierarchy matrix; the sparse
  version used here is cheaper.
- **Cold reads are I/O-bound:** while the page cache is cold, data-loader workers sit at about 10% CPU and the GPUs
  are mostly idle, and the first epochs are slow. Run the seeds concurrently so that they share one cold pass, or
  warm the cache with a sequential read of the store (`dd if=<store>/embeddings.npy of=/dev/null bs=16M`).
- **ESM-1b on the fly is not faster:** computing ESM-1b inside the training loop ran at 136 proteins/s on an H200 and
  40 proteins/s on an A6000 (bf16, length-sorted batches), several times slower than a warm memmap, and it repeats the
  frozen forward pass every epoch for every model.
- **Label diffusion** takes seconds per aspect once the dataset is loaded.
