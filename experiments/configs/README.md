# Experiment Configurations

Experiment-specific Hydra configs that extend the library defaults in `profuse/conf/`. The configs behind the paper's
results, and the commands that use them, are in [experiments/paper_reproduction.md](../paper_reproduction.md) (the
"paper guide" below).

## How Hydra finds them

The Hydra entry points (`profuse train`, `profuse inference`, `profuse baseline`, `profuse ensemble`, `profuse embed`,
and `python -m profuse.data_pipeline` and `python -m profuse.create_dataset`) register a search-path plugin
(`profuse/utils/hydra_plugins.py`) that appends `experiments/configs/` to Hydra's search path, after `profuse/conf/`.
Set `PROFUSE_EXPERIMENTS_CONFIG_PATH` to use another directory. A config in a group is then selected by its name:

```bash
profuse ensemble ensemble_members=cafa3_deepgoplus_diamond_mfo
```

`--config-dir experiments/configs` does the same for one command.

## Directory structure

```
experiments/configs/
├── dataset/              # example.yaml, the template for a custom dataset (the benchmark datasets ship with the
│                         #   library in profuse/conf/dataset/)
├── dataset_creation/     # blastknn, cafa5, cafa6
├── embed_protein/        # profuse_cafa5_esm1b (protein-level ESM-1b store)
├── embed_residue/        # profuse_cafa5_esm1b (ESM-1b residue shards)
├── ensemble_members/     # homology_ws, homology_ld, seed_ensemble (paper; prediction files as members);
│                         #   cafa3_deepgoplus_{diamond,mmseqs2}[_s50]_<aspect> (CAFA3 DeepGOPlus ensembles)
├── features/             # precomputed_esm1b
├── fusion/               # cross_attn_fusion, latent_fusion_esm1b (paper); other protein-GO fusion presets
├── model/                # model presets (paper models below)
├── pipeline/             # blastknn, cafa5, cafa6 (python -m profuse.data_pipeline)
├── prediction_head/      # head presets (see "Prediction heads")
├── split_creation/       # blastknn_split, cafa5_split, cafa6_split (python -m profuse.create_split)
├── split_runtime/        # cafa3_random, cafa3_sequence_similarity_s50, cafa5_three_way_temporal
└── README.md
```

Ensemble combiners (`ensemble_combiner=deepgoplus | sprofgo | weighted_sum | ...`), objectives, optimisers and the
hierarchy constraint are library groups in `profuse/conf/`.

## Configs of the paper's models

| Paper name | Config | Paper guide |
|---|---|---|
| ProteinCNN (One-hot), (ESM) | `model=deepgoplus`, `model=deepgoplus_w_esm1b` | [profuse-cafa5](../paper_reproduction.md#proteincnn-one-hot-and-esm), [CAFA3 min50](../paper_reproduction.md#proteincnn-on-cafa3-min50-deepgocnn-comparison) |
| MeanPoolMLP (ESM) | `model=esm_precomputed_preset` (ESM-1b protein means) | [profuse-cafa5](../paper_reproduction.md#meanpoolmlp-esm), [CAFA3](../paper_reproduction.md#meanpoolmlp-on-cafa3-min10-min50-and-the-repartitions) |
| AttnPoolMLP (ESM) | `model=attn_pool_mlp_esm1b` | [shared](../paper_reproduction.md#attnpoolmlp-shared-recipe), [SPROF-GO](../paper_reproduction.md#attnpoolmlp-sprof-go-recipe-bce-and-mcloss) |
| CrossAttnFusion (ESM, anc2vec / SBERT / Index) | `model=cross_attn_fusion_esm1b_{anc2vec,sbert,index}` with `fusion/cross_attn_fusion.yaml` | [shared](../paper_reproduction.md#crossattnfusion-shared-recipe-anc2vec), [PFresGO-derived](../paper_reproduction.md#crossattnfusion-pfresgo-derived-recipe-anc2vec-sbert-index) |
| LatentFusion (anc2vec / SBERT / Index) | `model=latent_fusion_esm1b_{anc2vec,sbert,index}` with `fusion/latent_fusion_esm1b.yaml` and `prediction_head/classwise_refine.yaml` | [LatentFusion](../paper_reproduction.md#latentfusion-anc2vec-sbert-index) |
| StructGNN (One-hot), (ESM) | `model=structgnn`, `model=structgnn_esm` (10 Å contact map) | [StructGNN](../paper_reproduction.md#structgnn-one-hot-esm-on-pdbch); [pdbch.md](../pdbch.md) |
| +WS; +LD and seed ensemble + LD | `ensemble_members=homology_ws` with `ensemble_combiner=deepgoplus`; `ensemble_members=homology_ld` or `seed_ensemble` with `ensemble_combiner=sprofgo` | [homology combinations](../paper_reproduction.md#homology-combinations-ws-ld), [seed ensembles](../paper_reproduction.md#seed-ensembles-and-the-cafa-5-stacking) |

Datasets (library configs in `profuse/conf/dataset/`): `dataset=profuse-cafa5` (every profuse-cafa5 release, with
`dataset.source` pointing at it or at its train/validation view), `dataset=cafa3` (the profuse-cafa3 releases) and
`dataset=pdb` (PDBch).

The other model configs are not the paper's models. In particular: `model=esm_mlp_preset` runs ESM-2-8M live, not
ESM-1b (MeanPoolMLP is `esm_precomputed_preset`), and the `protein_go_fusion_*` configs are not the LatentFusion
architecture ([paper guide](../paper_reproduction.md#latentfusion-anc2vec-sbert-index)).

To add your own model, copy the closest config to `model/<my_model>.yaml` and select it with `model=<my_model>`;
`profuse train model=<my_model> --cfg job` prints what Hydra composes.

## Prediction heads

Every MLP head is a `FunctionPredictionHead` (`profuse/models/prediction_heads/classifier.py`):
`input_dim -> hidden_dims... -> output_dim`, with dropout after each hidden layer; `hidden_dims: []` is a single
linear layer. `IdentityPredictionHead` passes the fusion's `(B, C)` logits through.

**Input width.** With `input_dim: null` (or `auto`), `BaseModel` fills it in when it builds the head
(`_resolve_head_config` in `profuse/models/base_model.py`): from the fusion's `output_dim` when the model has a fusion
(for crossmodal protein-GO fusion, whose head refines classwise scores, the class count), otherwise from the protein
encoder's `output_dim`. An explicit `input_dim` is kept. The preset builders (`esm_mlp_preset`, `deepgoplus_preset`,
`protein_cnn_preset`, `protein_layer_fusion`) take only the hidden dims and dropout from their head config, and
`EmbeddingMLP` (`esm_precomputed_preset`) infers its head's input width itself.

**Shared presets** (`profuse/conf/prediction_head/`, `input_dim: null`, ReLU):

| Preset | Hidden dims | Dropout |
|---|---|---|
| `common_mlp` | [512] | 0.1 |
| `common_mlp_deep` | [512, 512] | 0.1 |
| `common_mlp_large` | [1024, 512] | 0.2 |

`common_mlp` is the head of `esm_precomputed_preset`, `esm_precomputed`, `esm_mlp_preset`, `protein_embedding_mlp`,
`component_protein_esm1b`, the residual and attention protein-GO fusion models, and `attn_pool_mlp_esm1b` (which sets
`hidden_dims: [2048]` and `input_dim: 2048` on top of it). `identity` is the head of `cross_attn_fusion_esm1b_*` and
`protein_go_term_decoder_anc2vec`.

**Experiment presets** (`prediction_head/` in this directory):

| Preset | Layers | Used by |
|---|---|---|
| `deepgoplus` | linear (`hidden_dims: []`), `input_dim: null` | `deepgoplus`, `deepgoplus_w_esm1b`, `deepgoplus_preset` |
| `protein_cnn_paper` | one hidden layer as wide as the label space, dropout 0 | `protein_cnn`, `protein_cnn_preset` |
| `structgnn` | 1536 -> [512] -> C, dropout 0.3 | `structgnn`, `structgnn_esm` |
| `protein_structure_gnn_paper` | 1536 -> [512] -> C, dropout 0.3 | `protein_structure_gnn` |
| `classwise_refine` | C -> [512] -> C, dropout 0.1 | `latent_fusion_esm1b_*`, `protein_go_fusion*`, `component_protein_esm1b_go_latent` |
| `protein_layer_fusion_linear` | 2048 -> C | `protein_layer_fusion` |
| `interplm_mlp`, `interprot_mlp` | [100, 100], dropout 0.1 | `interplm`, `interprot` |

**Heads of the reported runs.** MeanPoolMLP and AttnPoolMLP (shared recipe) on profuse-cafa5 set the hidden layers
per aspect: BPO [1024, 512] with dropout 0.2 (as `common_mlp_large`), CCO and MFO [512, 512] with dropout 0.1 (as
`common_mlp_deep`), through `model.head.*` for MeanPoolMLP and `model.heads.*` for AttnPoolMLP. MeanPoolMLP on CAFA3
uses [512, 512] on min10 and [512] on min50, dropout 0.1. AttnPoolMLP with the SPROF-GO recipe keeps the config's
[2048]. Commands: paper guide, [MeanPoolMLP](../paper_reproduction.md#meanpoolmlp-esm),
[AttnPoolMLP](../paper_reproduction.md#attnpoolmlp-shared-recipe) and
[MeanPoolMLP on CAFA3](../paper_reproduction.md#meanpoolmlp-on-cafa3-min10-min50-and-the-repartitions).

## Naming conventions

- Ensemble members for one aspect: `{dataset}_{model}_{baseline}[_s<threshold>]_{aspect}.yaml`, e.g.
  `cafa3_deepgoplus_diamond_mfo.yaml`. Members configs whose prediction files are set on the command line
  (`homology_ws`, `homology_ld`, `seed_ensemble`) are named after what they combine and serve every aspect.
- Datasets: `{dataset_name}.yaml`; copy `dataset/example.yaml` for a custom dataset.
- Split creation: `{dataset}_split.yaml`, e.g. `cafa5_split.yaml`.
- Runtime split presets: `{dataset}_{split_type}.yaml`, e.g. `cafa3_sequence_similarity_s50.yaml`.

## Library vs experiment configs

| Location | Purpose | Examples |
|---|---|---|
| `profuse/conf/` | Reusable library defaults and the benchmark datasets | `dataset/cafa3.yaml`, `prediction_head/common_mlp.yaml` |
| `experiments/configs/` | Experiment-specific configs | `model/esm_precomputed_preset.yaml`, `split_creation/cafa5_split.yaml` |

## Library default templates

| Directory | Template |
|---|---|
| `profuse/conf/dataset/` | `default.yaml` |
| `profuse/conf/model/` | `default_model.yaml` |
| `profuse/conf/features/` | `default.yaml` |
| `profuse/conf/featuriser/` | `default.yaml` |
| `profuse/conf/prediction_head/` | `default.yaml` |
| `profuse/conf/fusion/` | `default.yaml` |
| `profuse/conf/pooling/` | `default.yaml` |
| `profuse/conf/dataset_creation/` | `custom.yaml` |
| `profuse/conf/split_creation/` | `default.yaml` |
| `profuse/conf/split_runtime/` | `default.yaml`, `none.yaml` |
| `profuse/conf/pipeline/` | `default.yaml` |
| `profuse/conf/ensemble_members/` | `file_neural.yaml` |
