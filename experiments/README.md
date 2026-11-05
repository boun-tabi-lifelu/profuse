# Experiment Guides

This directory contains runnable command guides for the main experiment
families in the repo.

Start with:

- [experiments_overview.md](experiments_overview.md): shared setup, dataset
  preparation, split creation, common evaluation patterns, ownership, and QA
  checklist

Then use the family-specific guide you need:

- [esm1b_mlp.md](esm1b_mlp.md): pooled ESM1b embeddings plus an MLP head via
  `esm_precomputed_preset`
- [interlabelgo.md](interlabelgo.md): `interlabelgo_preset`, paper-style
  fusion defaults, and InterLabelGO loss variants
- [function_prediction_heads.md](function_prediction_heads.md): summary of the
  default function-prediction heads in the models and experiment configs, plus
  the shared `common_mlp` head
- [deepgoplus_family.md](deepgoplus_family.md): `deepgoplus` and
  `deepgoplus_w_esm1b`
- [attn_pool_mlp_esm1b.md](attn_pool_mlp_esm1b.md): AttnPoolMLP, SPROF-GO's
  model on ESM-1b residue embeddings: attention pooling, GO-hierarchy max
  constraint (`mcloss`), 5-seed averaging and homology label diffusion
  (`baseline=label_diffusion`), `model=attn_pool_mlp_esm1b`
- [po2go_precomputed.md](po2go_precomputed.md): `po2go_precomputed`
- [structure_based.md](structure_based.md): structure-based models and Foldseek
- [baselines_temporal_semantic_drift.md](baselines_temporal_semantic_drift.md):
  `mmseqs2`, `diamond`, `blast`, `naive`, temporal robustness, and GO semantic
  drift
- [foldseek_pdbch.md](foldseek_pdbch.md): Foldseek structural-homology
  baseline on `pdbch`, including train/eval and inference
- [cross_attn_fusion_esm1b.md](cross_attn_fusion_esm1b.md): CrossAttnFusion,
  PFresGO's GO-term decoder (GO self-attention + GO-to-residue
  cross-attention) on ESM-1b residues and anc2vec,
  `model=cross_attn_fusion_esm1b_anc2vec`
- [profuse_cafa5_final.md](profuse_cafa5_final.md): final profuse-cafa5
  releases (target-aspect val/test under the CAFA 5 13-code evidence rule),
  their comparison with the official CAFA 5 scores, and the organized
  collection of all paper models and predictions (`outputs/paper_final/`)
- [profuse_cafa5_go_component_ablation.md](profuse_cafa5_go_component_ablation.md):
  GO representation × objective ablation on `profuse-cafa5-l-min10`, term-slice
  tables by training frequency, IA and depth
  (`scripts/render_go_term_slice_tables.py`), and paired per-term comparisons
  (`scripts/compare_go_term_aupr_paired.py`)

The family guides assume:

- you run commands from the repo root
- you set `export ASPECT=MFO` or `BPO` or `CCO`
- you use the split-enabled branch that writes threshold-based test subsets
