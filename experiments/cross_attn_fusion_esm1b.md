# CrossAttnFusion (PFresGO's GO Decoder) with ESM-1b Residue Embeddings

PFresGO (Pan et al., *Bioinformatics* 39(3):btad094, 2023,
[BioColLab/PFresGO](https://github.com/BioColLab/PFresGO)) predicts GO terms
with a Transformer decoder whose queries are the GO terms. It uses
residue-level ProtT5 embeddings, compressed by a pretrained autoencoder, and
fixed Anc2vec GO embeddings.

CrossAttnFusion is PFresGO's GO decoder implemented in profuse; the paper
reports it under this name. This guide trains it on our protein encoders
(ESM-1b residue embeddings, 1280-d) and our 256-d anc2vec GO embeddings. The
autoencoder is not ported.

Status (2026-10-19): implemented and unit-tested against a line-by-line port
of PFresGO's TensorFlow forward pass. A 5-seed × 3-aspect run on
`profuse-cafa5-l-min10`, scored with the Table S13 protocol, is done; outputs
are in the gitignored `outputs/pfresgo_esm1b/`.

Use the shared conventions in [experiments_overview.md](experiments_overview.md)
first.

## How the decoder fuses the protein and the GO terms

Fusion happens inside the decoder. Every GO term is a query that reads the
residues; there is no pooled protein vector.

```
residues E (B, L, D) --ReLU MLP--> E' (B, L, d)            memory: keys and values
GO terms G (C, d)    frozen anc2vec, the same for every protein   queries

repeat num_layers times (post-LN):
  G = LN(G + Drop(SelfAttn(G, G, G)))    GO-GO: each term attends to the other terms
  G = LN(G + Drop(CrossAttn(G, E', E'))) GO-protein: each term attends to residues
  G = LN(G + Drop(FFN(G)))

z_c   = <W_c, G_c> + b_c                 GroupWiseLinear: one weight vector per term
logit = Dense_{C -> C}(z)                sigmoid in PFresGO, BCE-with-logits here
```

1. **GO self-attention** mixes the GO embeddings so that each term's query
   reflects related terms. This is how PFresGO models GO inter-relationships,
   on top of anc2vec embeddings that already encode each term's ancestors and
   sub-ontology. In the
   first layer the input is the same for every protein, so this step is
   protein-independent.
2. **Cross-attention** is the actual protein-GO fusion. Queries come from the
   GO states; keys and values come from the projected residues, with padded
   residues masked. Each term therefore gets its own attention distribution
   over residues. PFresGO uses these weights to locate functional residues.
3. **The FFN** and the residual and LayerNorm steps refine each term's fused
   state. With two layers, the second self-attention lets terms exchange
   their protein-specific evidence.
4. **Scoring** is per term. The term-specific vector `W_c` scores its own
   decoder state. PFresGO then applies a dense `C x C` layer that can
   re-weight scores using the other terms' scores, followed by a sigmoid.

The paper's Eq. (8) writes `Ḡ` in all three projections of the
cross-attention. The code (`mha2(enc_output, enc_output, out1)`) and the
paper's prose both take keys and values from the residues, and that is what is
implemented here.

## Components

| PFresGO | profuse | Config |
|---|---|---|
| ProtT5 residue embeddings (1024-d) | `PrecomputedProteinEncoder` on the ESM-1b residue memmap (1280-d) | `protein_encoder`, `featuriser` |
| Autoencoder encoder (1024 → 1024 → 256 → 128, ReLU), pretrained then fine-tuned; dropout 0.3 | ReLU MLP 1280 → 1024 → 256 → d, trained from scratch; dropout 0.3 | `fusion.residue_hidden_dims`, `fusion.residue_dropout` |
| One-hot amino-acid branch (26 → 128) added to the residues | not used | — |
| Anc2vec GO embeddings (128-d, frozen) used directly as decoder input | precomputed anc2vec (256-d, frozen), unprojected | `go_featuriser`, `go_encoder`, `fusion.d_model: null` |
| `Decoder` / `DecoderLayer`: self-attention, cross-attention, FFN, post-LN (ε 1e-6), dropout 0.1 | `CrossAttnFusionDecoderLayer` (`profuse/models/fusion/cross_attn_fusion.py`) | `fusion.num_layers`, `num_heads`, `ff_dim`, `dropout` |
| `MultiHeadAttention`: separate q/k/v/out projections, no attention dropout | `CrossAttnFusionAttention` (`F.scaled_dot_product_attention`) | — |
| `GroupWiseLinear`, W and b from N(0, 0.2), then `Dense(C, sigmoid)` | `GroupWiseLinear` + `term_mixing` (`nn.Linear(C, C)`); returns logits | `fusion.label_mixing`, `fusion.output_init_std` |
| Keras init: Glorot-uniform weights, zero biases | same (`xavier_uniform_`, `zeros_`) | — |
| Adam lr 1e-4, betas (0.95, 0.95); BCE; batch 32; ≤ 100 epochs; early stopping on val_loss, patience 5 | same, set by the runner script | see [Train](#train) |
| 2 decoder layers for MF/CC, 1 for BP | same; the runner picks by aspect | `model.fusion.num_layers` |

The model config is
[configs/model/cross_attn_fusion_esm1b_anc2vec.yaml](configs/model/cross_attn_fusion_esm1b_anc2vec.yaml)
and the fusion preset is [configs/fusion/cross_attn_fusion.yaml](configs/fusion/cross_attn_fusion.yaml).
The model is a `ProteinGOFusion` with `pooling: none` (the fusion consumes
residue embeddings) and an identity head (the fusion already emits `(B, C)`
logits).

Implementation notes:

- `tests/models/fusion/test_cross_attn_fusion.py` checks the fusion against a torch
  transcription of PFresGO's TF forward pass in float64: tiled label
  embeddings, explicit `softmax(QKᵀ/√d + mask·(-1e9))`, `(W * x).sum(-1) + b`
  and the dense layer.
- The first layer's GO self-attention is computed once per batch and
  broadcast, because its input is the same for every protein. Dropout is
  applied after the broadcast, so each protein still gets its own mask. This
  is what makes BPO cheap with one layer.
- A protein with no residue embeddings attends over its padded positions,
  which is what PFresGO's additive `-1e9` mask does, instead of producing
  NaNs. On `profuse-cafa5-l-min10`, 50–69 training proteins and no test
  proteins are missing from the ESM-1b residue memmap.
- `GroupWiseLinear` and the `C x C` layer are tied to the label-map order.
  The GO featuriser emits terms in that order, and the fusion checks that it
  receives exactly `num_terms` GO embeddings.

## Differences from PFresGO

- **Protein representation:** ESM-1b residues replace ProtT5. ESM-1b
  truncates at 1,022 residues; PFresGO pads to 1,000 and limits its test set
  to ≤ 1,000 residues. The residue MLP is trained from scratch, with no
  autoencoder reconstruction pretraining, and there is no one-hot branch.
  `fusion.residue_hidden_dims: []` reduces the MLP to one linear + ReLU layer.
- **Decoder width:** our anc2vec embeddings are 256-d, so d_model is 256
  (PFresGO: 128). PFresGO's design of feeding the GO embeddings in unprojected
  is kept. Setting `fusion.d_model=128` adds a learned linear projection of
  the GO embeddings instead.
- **Label set:** the benchmark vocabulary (`l-min10`: MFO 2,482, BPO 11,070,
  CCO 1,482 terms). PFresGO was trained on DeepFRI's PDB set (MF 489, BP 1,943,
  CC 320). Because of the `C x C` layer, BPO has 122M output parameters
  (PFresGO BP: 3.8M). `fusion.label_mixing=false` removes that layer.
- **Batches:** batch size 32 with the last partial batch kept. PFresGO drops
  remainders because it tiles the label embeddings to a fixed batch size.

## Compute

These measurements use synthetic inputs of shape (32, 1000, 1280) in fp32 on
the H200: one forward/backward pass plus an Adam step.

| Aspect | Terms | Layers | Peak memory | Time per step |
|---|---|---|---|---|
| MFO | 2,482 | 2 | 3.5 GiB | 0.11 s |
| BPO | 11,070 | 1 | 9.1 GiB | 0.19 s |
| CCO | 1,482 | 2 | 2.3 GiB | 0.08 s |

Real runs are limited by reads from the residue memmap; the AttnPoolMLP guide
([attn_pool_mlp_esm1b.md](attn_pool_mlp_esm1b.md)) has I/O notes for this
store.

## Shared setup

Run from the repo root. The model config uses repo-relative embedding paths.

```bash
export ROOT=$PWD
export ASPECT=MFO
export BENCHMARK_ID=profuse-cafa5-l-min10
export BENCHMARK_DIR=$ROOT/data/benchmarks/$BENCHMARK_ID
export GO_OBO=$ROOT/data/benchmarks/cafa5/go-basic.obo
export RES_STORE=$ROOT/data/embedding_store/profuse-cafa5-esm1b-residue-all-trimmed-memmap
```

Inputs:

- ESM-1b residue embeddings: the shard manifest in
  `data/embeddings/profuse-cafa5-esm1b-residue-all` and the trimmed memmap in
  `$RES_STORE` (`embeddings.npy` + `embeddings_index.json`). See
  [deepgoplus_family.md](deepgoplus_family.md) for building residue
  embeddings.
- anc2vec GO embeddings: `data/embeddings/profuse-cafa5-anc2vec-go`, with
  43,248 terms from the CAFA5 `go-basic.obo` (256-d).

## Train

[scripts/run_cross_attn_fusion_cafa5_memmap.sh](scripts/run_cross_attn_fusion_cafa5_memmap.sh)
trains, predicts and evaluates one seed per aspect with PFresGO's settings:

```bash
ASPECTS="MFO BPO CCO" SEED=1 GPU=0 bash experiments/scripts/run_cross_attn_fusion_cafa5_memmap.sh
```

The script reads these environment variables:

- `ACTION` (`train`, `infer`, `evaluate` or `all`) and `SPLIT` (`val` or
  `test`).
- `NUM_LAYERS`: empty means 1 for BPO and 2 otherwise.
- `EPOCHS`, `PATIENCE`, `BATCH_SIZE`, `LR`.
- `RUN_PREFIX`, and `EXTRA_TRAIN_ARGS` for extra Hydra overrides.

Runs are named `cross_attn_fusion_esm1b_anc2vec_<aspect>_seed<N>`. Checkpoints go to
`models/$BENCHMARK_ID/$ASPECT/<run>/checkpoints/best_model.ckpt`.

The training command it runs is:

```bash
RUN=cross_attn_fusion_esm1b_anc2vec_${ASPECT,,}_seed1
CUDA_VISIBLE_DEVICES=0 python -m profuse.train \
  model=cross_attn_fusion_esm1b_anc2vec \
  model.fusion.num_layers=2 \
  dataset=profuse-cafa5 \
  dataset.source=$BENCHMARK_DIR \
  dataset.format=null \
  dataset.dataset_name=$BENCHMARK_ID \
  dataset.download_if_missing=false \
  dataset.go_obo_path=$GO_OBO \
  dataset.aspect=$ASPECT \
  dataset.batch_size=32 \
  +dataset.featurize_in_dataloader=true \
  +dataset.offset_sampler_index_path=$RES_STORE/embeddings_index.json \
  +dataset.offset_sampler_drop_missing=true \
  +dataset.offset_sampler_seed=1 \
  optimizer.optimizer._target_=torch.optim.Adam \
  optimizer.optimizer.lr=1e-4 \
  optimizer.optimizer.weight_decay=0.0 \
  '+optimizer.optimizer.betas=[0.95,0.95]' \
  trainer.max_epochs=100 \
  callbacks.early_stopping.patience=5 \
  objective=bce \
  seed=1 \
  exp_name=$RUN \
  test=false
```

Use `model.fusion.num_layers=1` for BPO.

## Settings used for the reported runs

The Table S13 rows (profuse-cafa5-min10 with anc2vec, SBERT and learnt-index
queries, and profuse-cafa5-min50 with anc2vec, seeds 1–5) do not use the
runner's PFresGO defaults. They use the protocol of the AttnPoolMLP (SPROF-GO) comparison
(`experiments/attn_pool_mlp_esm1b.md`) with PFresGO's own optimiser:

- batch 16, fully random batch order (`dataset.shuffle_train=true`, no offset
  sampler), at most 20 epochs;
- Adam lr 1e-4, betas (0.95, 0.95), plain BCE, early-stopping patience 5;
- `bf16-mixed`: fp32 saturates an A6000 with one run (4.7 it/s vs 9.8 it/s);
- 1 decoder layer for BPO, 2 otherwise; `fusion.residue_input_norm` off.

These runs predate the rename to CrossAttnFusion. They were trained with
`model=pfresgo_esm1b_{anc2vec,sbert,index}` and named
`pfresgo_esm1b[_sbert|_index]_<aspect>[_min50]_seed<N>`; their saved configs
point to `profuse.models.fusion.pfresgo.PFresGOFusion`. The command below
uses the current names.

```bash
RUN=cross_attn_fusion_esm1b_${ASPECT,,}_seed$SEED
CUDA_VISIBLE_DEVICES=0 python -m profuse.train \
  model=cross_attn_fusion_esm1b_anc2vec model.fusion.num_layers=$LAYERS objective=bce \
  dataset=profuse-cafa5 dataset.source=$BENCHMARK_DIR dataset.format=null \
  dataset.dataset_name=$BENCHMARK_ID dataset.download_if_missing=false \
  dataset.go_obo_path=$GO_OBO dataset.aspect=$ASPECT \
  dataset.batch_size=16 dataset.num_workers=4 +dataset.featurize_in_dataloader=true \
  dataset.shuffle_train=true \
  optimizer.optimizer._target_=torch.optim.Adam optimizer.optimizer.lr=1e-4 \
  optimizer.optimizer.weight_decay=0.0 '+optimizer.optimizer.betas=[0.95,0.95]' \
  trainer.max_epochs=20 callbacks.early_stopping.patience=5 \
  +trainer.precision=bf16-mixed \
  model.featuriser.cfg.precomputed_cfg.cache_dir=$RES_STORE \
  seed=$SEED exp_name=$RUN test=false
```

- `model=cross_attn_fusion_esm1b_sbert` or `model=cross_attn_fusion_esm1b_index` select the other
  GO representations.
- min10 uses `BENCHMARK_DIR=data/benchmarks/profuse-cafa5-l-min10`.
- min50 uses the profuse-cafa5-l-min50 release with the 15 `X_1` test IDs
  restored, so its test split covers the full test set (489/475/460 proteins
  for BPO/CCO/MFO).
- Each seed predicts the training benchmark's own test split (see below).
- Scores follow Table S13: the unrestricted profuse-cafa5 test annotations,
  IA-weighted, with Low-hom. as the `seq_30` subset of
  `profuse-cafa5/test_trainvalref.csv`, and `--th-step 0.001`. Each seed is
  scored separately, and so is the 5-seed mean prediction.

## Predict and evaluate

`ACTION=infer` and `ACTION=evaluate` run `profuse.inference` on the split and
`profuse.cli benchmark run` on the predictions, writing to
`predictions/$BENCHMARK_ID/<run>/$SPLIT/` and
`results/$BENCHMARK_ID/<run>/$SPLIT/<aspect>/`. Inference passes the residue
featuriser as `inference.dataset.input_featuriser`, because `main` does not
yet save it in the run's `config.yaml` for `featurize_in_dataloader=true`
runs.
