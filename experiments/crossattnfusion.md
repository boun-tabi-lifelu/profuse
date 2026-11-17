# CrossAttnFusion (PFresGO's GO Decoder) with ESM-1b Residue Embeddings

PFresGO (Pan et al., *Bioinformatics* 39(3):btad094, 2023, [BioColLab/PFresGO](https://github.com/BioColLab/PFresGO))
predicts GO terms with a Transformer decoder whose queries are the GO terms. It uses residue-level ProtT5 embeddings,
compressed by a pretrained autoencoder, and fixed Anc2vec GO embeddings.

CrossAttnFusion is PFresGO's GO decoder implemented in profuse; the paper reports it under this name, on ESM-1b
residue embeddings (1280-d) with anc2vec (256-d), SBERT or learnt-index GO embeddings
(`model=cross_attn_fusion_esm1b_{anc2vec,sbert,index}`). The autoencoder is not ported. The implementation is
unit-tested against a line-by-line port of PFresGO's TensorFlow forward pass.

## Where the paper's commands are

The commands and settings of the reported runs are in [experiments/paper_reproduction.md](paper_reproduction.md)
(the "paper guide"); this page keeps what is specific to CrossAttnFusion.

| Step | Paper guide |
|---|---|
| ESM-1b residue store and the anc2vec / SBERT GO-term stores | [Embeddings](paper_reproduction.md#embeddings) |
| CrossAttnFusion (anc2vec), shared recipe (AdamW lr 1e-3, batch 128, at most 50 epochs, patience 10, bf16): the primary CrossAttnFusion results | [CrossAttnFusion, shared recipe](paper_reproduction.md#crossattnfusion-shared-recipe-anc2vec) |
| CrossAttnFusion (anc2vec, SBERT, Index), PFresGO-derived recipe (Adam lr 1e-4, betas (0.95, 0.95), batch 16, at most 20 epochs, patience 5, bf16): the comparison with the authors' code, the training-configuration comparison, the GO-representation comparison and the min50 models | [CrossAttnFusion, PFresGO-derived recipe](paper_reproduction.md#crossattnfusion-pfresgo-derived-recipe-anc2vec-sbert-index) |
| Prediction on the profuse-cafa5 test set | [Inference](paper_reproduction.md#inference) |
| Scoring | [Evaluation](paper_reproduction.md#evaluation) |
| Predictions of the CAFA 5 NK/LK targets | [Official CAFA 5 scoring](paper_reproduction.md#official-cafa-5-scoring-cafaeval) |

Both recipes use 1 decoder layer for BPO and 2 for CCO and MFO (`model.fusion.num_layers`), fully random batch order
(`dataset.shuffle_train=true`) and `fusion.residue_input_norm` off (the config default).

## How the decoder fuses the protein and the GO terms

Fusion happens inside the decoder. Every GO term is a query that reads the residues; there is no pooled protein
vector.

```
residues E (B, L, D) --ReLU MLP--> E' (B, L, d)            memory: keys and values
GO terms G (C, d)    frozen GO embeddings, the same for every protein   queries

repeat num_layers times (post-LN):
  G = LN(G + Drop(SelfAttn(G, G, G)))    GO-GO: each term attends to the other terms
  G = LN(G + Drop(CrossAttn(G, E', E'))) GO-protein: each term attends to residues
  G = LN(G + Drop(FFN(G)))

z_c   = <W_c, G_c> + b_c                 GroupWiseLinear: one weight vector per term
logit = Dense_{C -> C}(z)                sigmoid in PFresGO, BCE-with-logits here
```

1. **GO self-attention** mixes the GO embeddings so that each term's query reflects related terms. This is how
   PFresGO models GO inter-relationships, on top of anc2vec embeddings that already encode each term's ancestors and
   sub-ontology. In the first layer the input is the same for every protein, so this step is protein-independent.
2. **Cross-attention** is the actual protein-GO fusion. Queries come from the GO states; keys and values come from
   the projected residues, with padded residues masked. Each term therefore gets its own attention distribution over
   residues. PFresGO uses these weights to locate functional residues.
3. **The FFN** and the residual and LayerNorm steps refine each term's fused state. With two layers, the second
   self-attention lets terms exchange their protein-specific evidence.
4. **Scoring** is per term. The term-specific vector `W_c` scores its own decoder state. PFresGO then applies a dense
   `C x C` layer that can re-weight scores using the other terms' scores, followed by a sigmoid.

The PFresGO paper's Eq. (8) writes `Ḡ` in all three projections of the cross-attention. The code
(`mha2(enc_output, enc_output, out1)`) and the paper's prose both take keys and values from the residues, and that is
what is implemented here.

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
| Adam lr 1e-4, betas (0.95, 0.95); BCE; batch 32; ≤ 100 epochs; early stopping on val_loss, patience 5 | PFresGO-derived recipe: the same optimiser and patience with batch 16, ≤ 20 epochs and bf16 mixed precision | [paper guide](paper_reproduction.md#crossattnfusion-pfresgo-derived-recipe-anc2vec-sbert-index) |
| 2 decoder layers for MF/CC, 1 for BP | same | `model.fusion.num_layers` |

The model config is
[configs/model/cross_attn_fusion_esm1b_anc2vec.yaml](configs/model/cross_attn_fusion_esm1b_anc2vec.yaml) (the
`_sbert` and `_index` configs change only the GO representation), and the fusion preset is
[configs/fusion/cross_attn_fusion.yaml](configs/fusion/cross_attn_fusion.yaml). The model is a `ProteinGOFusion` with
`pooling: none` (the fusion consumes residue embeddings) and an identity head (the fusion already emits `(B, C)`
logits).

Implementation notes:

- `tests/models/fusion/test_cross_attn_fusion.py` checks the fusion against a torch transcription of PFresGO's TF
  forward pass in float64: tiled label embeddings, explicit `softmax(QKᵀ/√d + mask·(-1e9))`, `(W * x).sum(-1) + b`
  and the dense layer.
- The first layer's GO self-attention is computed once per batch and broadcast, because its input is the same for
  every protein. Dropout is applied after the broadcast, so each protein still gets its own mask. This is what makes
  BPO cheap with one layer.
- A protein with no residue embeddings attends over its padded positions, which is what PFresGO's additive `-1e9`
  mask does, instead of producing NaNs.
- `GroupWiseLinear` and the `C x C` layer are tied to the label-map order. The GO featuriser emits terms in that
  order, and the fusion checks that it receives exactly `num_terms` GO embeddings.

## Differences from PFresGO

- **Protein representation:** ESM-1b residues replace ProtT5. ESM-1b truncates at 1,022 residues; PFresGO pads to
  1,000 and limits its test set to ≤ 1,000 residues. The residue MLP is trained from scratch, with no autoencoder
  reconstruction pretraining, and there is no one-hot branch. `fusion.residue_hidden_dims: []` reduces the MLP to one
  linear + ReLU layer.
- **Decoder width:** our anc2vec embeddings are 256-d, so d_model is 256 (PFresGO: 128). PFresGO's design of feeding
  the GO embeddings in unprojected is kept. Setting `fusion.d_model=128` adds a learned linear projection of the GO
  embeddings instead.
- **Label set:** the benchmark vocabulary (`profuse-cafa5-L-min10`: MFO 2,482, BPO 11,070, CCO 1,482 terms). PFresGO
  was trained on DeepFRI's PDB set (MF 489, BP 1,943, CC 320). Because of the `C x C` layer, BPO has 122M output
  parameters (PFresGO BP: 3.8M). `fusion.label_mixing=false` removes that layer.
- **Batches:** the last partial batch is kept. PFresGO drops remainders because it tiles the label embeddings to a
  fixed batch size.

## Compute

Measured with synthetic inputs of shape (32, 1000, 1280) in fp32 on an H200: one forward/backward pass plus an Adam
step.

| Aspect | Terms | Layers | Peak memory | Time per step |
|---|---|---|---|---|
| MFO | 2,482 | 2 | 3.5 GiB | 0.11 s |
| BPO | 11,070 | 1 | 9.1 GiB | 0.19 s |
| CCO | 1,482 | 2 | 2.3 GiB | 0.08 s |

Real runs are limited by reads from the residue memmap; the AttnPoolMLP guide
([attnpoolmlp.md](attnpoolmlp.md)) has I/O notes for this store. Both recipes train in bf16 mixed
precision; in fp32 one run saturated an A6000 (4.7 it/s, against 9.8 it/s in `bf16-mixed`).
