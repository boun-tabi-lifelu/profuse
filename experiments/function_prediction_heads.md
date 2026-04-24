# Function Prediction Heads

This note summarizes the default function-prediction heads currently used in
the model implementations and experiment configs, and the shared `common_mlp`
head prepared to reduce head-capacity differences across runs.

## Shared head class

All of the main neural experiment families ultimately use
`FunctionPredictionHead` from
[classifier.py](/cta/users/guludogan/profuse/profuse/models/prediction_heads/classifier.py).
That head is a plain MLP:

- `input_dim -> hidden_dims... -> output_dim`
- optional dropout after each hidden layer
- configurable activation

So the main differences across families are:

- the input representation feeding the head
- the hidden layer widths and depth
- dropout
- whether the head maps protein embeddings directly to logits or refines
  classwise fusion scores

## Model-side defaults

These are the defaults baked into the model implementations, before experiment
YAML overrides.

### `EmbeddingMLP` / pooled ESM precomputed path

In [emb_mlp.py](/cta/users/guludogan/profuse/profuse/models/sequential/emb_mlp.py),
the default head is:

- hidden dims: `[512]`
- dropout: `0.1`
- output dim: runtime `num_classes`
- input dim: protein embedding width, usually `1280` for ESM1b

This now matches the shared `common_mlp` control head.

### `ESMMLP`

In [esm_mlp.py](/cta/users/guludogan/profuse/profuse/models/sequential/esm_mlp.py),
the default head is:

- hidden dims: `[512]`
- dropout: `0.1`
- output dim: runtime `num_classes`
- input dim: inferred from the ESM encoder output and layer-merge strategy

This now also matches the shared `common_mlp` control head.

### `DeepGOPlus`

In [deepgoplus.py](/cta/users/guludogan/profuse/profuse/models/sequential/deepgoplus.py),
the default head is:

- hidden dims: `[num_classes]`
- dropout: `0.0`
- output dim: runtime `num_classes`
- input dim: CNN encoder output width

This matches the original DeepGOPlus training code more closely: one hidden
fully connected layer, with width equal to the number of labels, before the
final sigmoid output layer.

### `DeepFRI`

In [deepfri.py](/cta/users/guludogan/profuse/profuse/models/structural/deepfri.py),
the default head is:

- hidden dims: `[512]`
- dropout: `0.3`
- output dim: runtime `num_classes`
- input dim: inferred from the concatenated GNN layer outputs

### `PO2GO`

In [po2go.py](/cta/users/guludogan/profuse/profuse/models/sequential/po2go.py),
the default head behavior is different from the direct classifiers:

- hidden dims: `[512]`
- dropout: `0.1`
- activation: `relu`
- output dim: `num_classes`
- input dim: also `num_classes`

This is a refinement head over the classwise scores coming out of crossmodal
fusion, not a direct protein-embedding-to-logits classifier.

The main PO2GO paper motivates this refinement stage structurally, but does not
spell out the exact hidden width of the final MLP in the main text. In this
repo, that default is now made explicit as `[512]` with dropout `0.1`.

### `InterLabelGO`

In [interlabelgo.py](/cta/users/guludogan/profuse/profuse/models/sequential/protein_layer_fusion.py),
the function-prediction head itself is intentionally small:

- hidden dims: `[]`
- dropout: `0.0`
- output dim: runtime `num_classes`
- input dim: `2048` after the multi-branch fusion block

Most of the InterLabelGO capacity lives in the three branch MLPs and the
post-concat fusion block, not in a deep output head.

## Experiment-config defaults

These are the head presets currently wired into the main experiment YAMLs.

### `deepgoplus` and `deepgoplus_w_esm1b`

They use
[deepgoplus_paper.yaml](/cta/users/guludogan/profuse/experiments/configs/prediction_head/deepgoplus_paper.yaml):

- input dim: inferred from the CNN encoder output
- output dim: `${dataset.num_classes}`
- hidden dims: `[${dataset.num_classes}]`
- dropout: `0.0`

So the current default experiment config and the model-side DeepGOPlus default
are now aligned to the paper-style one-hidden-layer classifier.

### `deepfri` and `deepfri_esm`

They use
[deepfri_paper.yaml](/cta/users/guludogan/profuse/experiments/configs/prediction_head/deepfri_paper.yaml):

- input dim: `1536`
- output dim: `${dataset.num_classes}`
- hidden dims: `[512]`
- dropout: `0.3`

So the current experiment config and the model-side `DeepFRI` default are now
aligned to the paper-style one-hidden-layer head.

### `po2go_precomputed`

It uses
[po2go_refine.yaml](/cta/users/guludogan/profuse/experiments/configs/prediction_head/po2go_refine.yaml):

- input dim: `${dataset.num_classes}`
- output dim: `${dataset.num_classes}`
- hidden dims: `[512]`
- dropout: `0.1`

This matches the intended refinement-head behavior of PO2GO.

### `interlabelgo_preset`

It uses
[interlabelgo_linear.yaml](/cta/users/guludogan/profuse/experiments/configs/prediction_head/interlabelgo_linear.yaml)
plus
[interlabelgo_paper.yaml](/cta/users/guludogan/profuse/experiments/configs/fusion/interlabelgo_paper.yaml):

- head hidden dims: `[]`
- head dropout: `0.0`
- branch hidden dims: `[2048]`
- branch activation: `gelu`
- branch dropout: `0.3`
- post-concat dim: `2048`

The preset also follows the authors' aspect-specific residual rule:
`BPO=true`, `MFO=false`, `CCO=false`.

### `esm_precomputed` and `esm_precomputed_preset`

They use
[common_mlp.yaml](/cta/users/guludogan/profuse/profuse/conf/prediction_head/common_mlp.yaml):

- input dim: inferred by the model code
- output dim: `${dataset.num_classes}`
- hidden dims: `[512]`
- dropout: `0.1`

### `esm_mlp_preset`

It uses
[common_mlp.yaml](/cta/users/guludogan/profuse/profuse/conf/prediction_head/common_mlp.yaml):

- input dim: ignored by the preset builder
- output dim: `${dataset.num_classes}`
- hidden dims: `[512]`
- dropout: `0.1`

### Legacy ESM-specific head presets

Two older ESM head YAMLs are still present as named variants:

- [esm_precomputed_mlp.yaml](/cta/users/guludogan/profuse/experiments/configs/prediction_head/esm_precomputed_mlp.yaml):
  historical two-layer `EmbeddingMLP` head (`[512, 512]`)
- [esm_mlp_head.yaml](/cta/users/guludogan/profuse/experiments/configs/prediction_head/esm_mlp_head.yaml):
  historical ESM-family head (`[512, 256]`), still consumed by
  `interlabelgo_preset`

They are no longer the default head choice for `EmbeddingMLP`,
`esm_precomputed`, or `ESMMLP`.

## Shared `common_mlp` head

The shared head prepared for controlled comparisons is
[common_mlp.yaml](/cta/users/guludogan/profuse/profuse/conf/prediction_head/common_mlp.yaml):

- input dim: `null`
- output dim: `${dataset.num_classes}`
- hidden dims: `[512]`
- dropout: `0.1`
- activation: `relu`

The important part is `input_dim: null`. In
[base_model.py](/cta/users/guludogan/profuse/profuse/models/base_model.py),
the BaseModel config path now resolves that automatically:

- direct classifier models infer `input_dim` from `protein_encoder.output_dim`
- crossmodal refinement models with `fusion.crossmodal` infer it from
  `output_dim`, which keeps PO2GO-style refinement heads at
  `num_classes -> hidden -> num_classes`

This means the same head preset can now be reused across:

- `deepgoplus`
- `deepgoplus_w_esm1b`
- `deepfri`
- `deepfri_esm`
- `po2go_precomputed`

without manually hardcoding `8192`, `1536`, or `${dataset.num_classes}` in
each YAML.

### Variant presets

The shared family now has three reusable presets:

- [common_mlp.yaml](/cta/users/guludogan/profuse/profuse/conf/prediction_head/common_mlp.yaml):
  `[512]`, dropout `0.1`
- [common_mlp_deep.yaml](/cta/users/guludogan/profuse/profuse/conf/prediction_head/common_mlp_deep.yaml):
  `[512, 512]`, dropout `0.1`
- [common_mlp_large.yaml](/cta/users/guludogan/profuse/profuse/conf/prediction_head/common_mlp_large.yaml):
  `[1024, 512]`, dropout `0.2`

## What this standardizes

Using `common_mlp` standardizes:

- one hidden layer
- hidden width `512`
- dropout `0.1`
- activation `relu`

This is useful when you want to isolate the effect of:

- protein encoder choice
- sequence vs structure features
- precomputed embeddings vs one-hot inputs
- crossmodal fusion vs direct classification

while keeping head capacity closer across families.

## What it does not standardize

It does not make all models perfectly identical at the prediction layer
semantics level.

- `deepgoplus`, `deepfri`, and pooled-ESM classifiers feed one protein
  embedding into the head and predict all classes directly.
- `po2go_precomputed` feeds classwise fusion scores into the head and refines
  them.

So `common_mlp` equalizes head capacity better, but PO2GO still differs in the
meaning of the head input.

## Recommended use

Recommended default by label-space size:

- `common_mlp`: use for `s50` and smaller label spaces
- `common_mlp_deep`: use for full `MFO`, full `CCO`, or `s10`
- `common_mlp_large`: use for very large spaces like full `BPO`

For BaseModel-style experiment configs:

- replace the experiment-specific head preset with `common_mlp`
- keep `output_dim=${dataset.num_classes}`
- let BaseModel infer `input_dim`

For preset-builder models:

- you can still reuse the same hidden width and dropout values
- but those builders already infer input width internally and often consume
  only `hidden_dims` and `dropout` from the head config

## Related files

- [base_model.py](/cta/users/guludogan/profuse/profuse/models/base_model.py)
- [classifier.py](/cta/users/guludogan/profuse/profuse/models/prediction_heads/classifier.py)
- [common_mlp.yaml](/cta/users/guludogan/profuse/profuse/conf/prediction_head/common_mlp.yaml)
- [common_mlp_deep.yaml](/cta/users/guludogan/profuse/profuse/conf/prediction_head/common_mlp_deep.yaml)
- [common_mlp_large.yaml](/cta/users/guludogan/profuse/profuse/conf/prediction_head/common_mlp_large.yaml)
- [deepgoplus_paper.yaml](/cta/users/guludogan/profuse/experiments/configs/prediction_head/deepgoplus_paper.yaml)
- [deepgoplus_linear.yaml](/cta/users/guludogan/profuse/experiments/configs/prediction_head/deepgoplus_linear.yaml)
- [deepfri_paper.yaml](/cta/users/guludogan/profuse/experiments/configs/prediction_head/deepfri_paper.yaml)
- [po2go_refine.yaml](/cta/users/guludogan/profuse/experiments/configs/prediction_head/po2go_refine.yaml)
- [interlabelgo_linear.yaml](/cta/users/guludogan/profuse/experiments/configs/prediction_head/interlabelgo_linear.yaml)
- [interlabelgo_paper.yaml](/cta/users/guludogan/profuse/experiments/configs/fusion/interlabelgo_paper.yaml)
- [esm_precomputed_mlp.yaml](/cta/users/guludogan/profuse/experiments/configs/prediction_head/esm_precomputed_mlp.yaml)
- [esm_mlp_head.yaml](/cta/users/guludogan/profuse/experiments/configs/prediction_head/esm_mlp_head.yaml)
