# Experiment configs

`experiments/configs/` is on Hydra's search path after `profuse/conf/`, so a config is selected by its name:

```bash
profuse train model=esm_precomputed_preset ...
profuse ensemble ensemble_members=homology_ws ensemble_combiner=deepgoplus ...
profuse train model=<my_model> --cfg job       # print the composed config without running
```

For another config directory, set `PROFUSE_EXPERIMENTS_CONFIG_PATH=<dir>` or pass `--config-dir <dir>`. To add a
model, copy the closest file to `model/<my_model>.yaml` and select it with `model=<my_model>`.

```
experiments/configs/
├── dataset/              # example.yaml (template for your own dataset)
├── dataset_creation/     # blastknn, cafa5
├── embed_protein/        # profuse_cafa5_esm1b
├── embed_residue/        # profuse_cafa5_esm1b
├── ensemble_members/     # homology_ws, homology_ld, seed_ensemble; cafa3_deepgoplus_*
├── features/             # precomputed_esm1b
├── fusion/               # cross_attn_fusion, latent_fusion_esm1b, other protein-GO fusion presets
├── model/                # model presets
├── pipeline/             # blastknn, cafa5 (python -m profuse.data_pipeline)
├── prediction_head/      # head presets
├── split_creation/       # blastknn_split, cafa5_split (python -m profuse.create_split)
└── split_runtime/        # cafa3_random, cafa3_sequence_similarity_s50, cafa5_three_way_temporal
```

## The paper's models

| Paper name | Config | Commands |
|---|---|---|
| ProteinCNN (One-hot), (ESM) | `model=deepgoplus`, `model=deepgoplus_w_esm1b` | [profuse-cafa5](../paper_reproduction.md#proteincnn-one-hot-and-esm), [CAFA3 min50](../paper_reproduction.md#proteincnn-on-cafa3-min50) |
| MeanPoolMLP (ESM) | `model=esm_precomputed_preset` | [profuse-cafa5](../paper_reproduction.md#meanpoolmlp-esm), [CAFA3](../paper_reproduction.md#meanpoolmlp-on-cafa3) |
| AttnPoolMLP (ESM) | `model=attn_pool_mlp_esm1b` | [shared](../paper_reproduction.md#attnpoolmlp-shared-recipe), [SPROF-GO](../paper_reproduction.md#attnpoolmlp-sprof-go-recipe) |
| CrossAttnFusion (anc2vec / SBERT / Index) | `model=cross_attn_fusion_esm1b_{anc2vec,sbert,index}` | [shared](../paper_reproduction.md#crossattnfusion-shared-recipe), [PFresGO-derived](../paper_reproduction.md#crossattnfusion-pfresgo-derived-recipe) |
| LatentFusion (anc2vec / SBERT / Index) | `model=latent_fusion_esm1b_{anc2vec,sbert,index}` | [LatentFusion](../paper_reproduction.md#latentfusion) |
| StructGNN (One-hot), (ESM) | `model=structgnn`, `model=structgnn_esm` | [StructGNN](../paper_reproduction.md#structgnn-on-pdbch), [pdbch.md](../pdbch.md) |
| +WS; +LD; seed ensemble + LD | `ensemble_members=homology_ws`; `ensemble_members=homology_ld`; `ensemble_members=seed_ensemble` | [homology combinations](../paper_reproduction.md#homology-combinations-ws-ld), [seed ensembles](../paper_reproduction.md#seed-ensembles) |
