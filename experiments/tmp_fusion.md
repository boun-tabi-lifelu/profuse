Because Fmax and AUPR reward different behavior.

`Fmax` asks:

```text
Is there one threshold where precision/recall looks good?
```

`AUPR` asks:

```text
Are positives ranked above negatives consistently over all thresholds?
```

So fusion can win Fmax even if its full ranking is worse. It may produce a score distribution where one threshold works well, but the ordering away from that threshold is noisier.

Why protein-only MLP may rank better:

1. **It has a direct per-term classifier**

`embedding_mlp` learns one output dimension per GO term:

```text
protein embedding -> logits[GO_1 ... GO_N]
```

Each term can learn its own decision boundary and bias. That is very useful because GO terms have very different frequencies.

2. **Fusion constrains all terms through shared geometry**

The GO fusion model scores roughly like:

```text
score(protein, GO_i) = projected_protein · projected_GO_i
```

That forces all GO terms into one shared protein-GO latent space. If that geometry is imperfect, many labels get slightly misordered. AUPR is sensitive to that.

3. **GO text similarity is not the same as sequence predictability**

Two GO terms can be textually close but have different sequence evidence. Or two terms can be textually different but predicted from similar domains/motifs. The fusion model inherits some of that mismatch from GO embeddings.

4. **Macro term AUPR penalizes weak per-term ranking**

Macro AUPR averages each GO term equally. If fusion helps broad/frequent terms but hurts many individual sparse terms, macro AUPR drops. That matches your numbers:

```text
embedding_mlp macro AUPR:        0.2646
go_fusion_precomputed_tuned:     0.2381
```

5. **Fusion may improve ontology consistency without improving evidence ranking**

The better GO coherence and lower hierarchy violation mean fusion produces more GO-structured predictions. But that does not guarantee it ranks the true labels higher for each protein. It may make biologically plausible predictions that are not the exact benchmark annotations.

So the interpretation is:

```text
GO fusion adds useful ontology prior, but also imposes a shared semantic scoring constraint.
That prior helps coherence and one operating threshold, but hurts fine-grained ranking across terms.
```

The likely fix is not more tuning of the pure dot product. It is a residual version:

```text
final_logit = protein_mlp_logit + alpha * go_fusion_logit
```

Then the MLP keeps strong per-term ranking, and GO fusion only adds structured correction.



So yes: the pre-head fusion scores, including the previous dot-product form and the new cosine+bias form, do not distinguish positives from negatives in this diagnostic. They are basically random, with dot/cos slightly worse than random because negatives score a bit higher on average.

The final prediction head is doing almost all discrimination. That means the GO embedding similarity score is not a good classifier by itself. It may still be providing features to the head, but it is not directly ranking true protein-GO pairs above false ones.

This also explains “worse than without embeddings”: a protein-only MLP directly learns per-term decision functions from protein features. The fusion model first compresses everything through a weak shared protein-GO similarity surface, then asks the classwise head to recover the useful signal. That extra bottleneck can hurt unless the head/residual path preserves protein-only discrimination.


Computed for:

```text
models/protein_go_residual_fusion_anc2vec_fmax_bce_mfo/checkpoints/best_model.ckpt
```

Diagnostic setup: 2,048 sampled annotated proteins, all 2,482 MFO terms, 16,351 positives.

```text
λ = 1.5830637

||base_logits||_F          = 33224.191
||fusion_logits||_F        = 889.14374
||λ * fusion_logits||_F    = 1407.5929

corr(base_logits, final_logits)   = 0.99355257
corr(fusion_logits, final_logits) = 0.17920287
corr(base_logits, fusion_logits)  = 0.06651064
```

AUPR:

```text
micro AUPR base only   = 0.68851197
micro AUPR fusion only = 0.01833923
micro AUPR final       = 0.71536523

macro AUPR base only   = 0.66123011
macro AUPR fusion only = 0.04163156
macro AUPR final       = 0.67079190
```

Interpretation: the residual is behaving as intended. The base protein MLP dominates, fusion alone is weak, but the learned scaled fusion correction improves both micro and macro AUPR over base.