# Training Neural Models

Neural models are trained with `profuse train`. A model can be specified in four ways:
- Hydra component/model configs
- Preset model configs (`*_preset.yaml`)
- Builder functions (`build_*`)
- Direct Python orchestration

## Training entrypoint

`profuse train model=<model> dataset=<dataset> [overrides]` takes Hydra overrides and is equivalent to `python -m profuse.train`.

Training config root: `profuse/conf/train.yaml`

## Model components

Most models are built from these components:
- Protein encoder
- Optional GO encoder
- Optional fusion module
- Pooling module
- Prediction head
- Optional featuriser / task transform

Config sources:
- Library defaults: `profuse/conf/`
- Experiment presets: `experiments/configs/`

## Model construction

The canonical constructor is `BaseModel.create(...)` (which calls `instantiate_model(...)`). It resolves the model, normalizes the config and looks up the model registry.

Supported entrypoints:
- `BaseModel.create(...)` with class or config references
- Direct model class construction
- Preset builders such as `build_protein_cnn(...)` and `build_embedding_mlp(...)`

Notes:
- For precomputed embeddings, the encoder and featuriser feature keys must match.
- When applying config overrides to a checkpoint, load it from its config.
- Preset builders wrap the full configs; use the full configs for complex overrides and for experiment tracking.

## 1) Hydra model configs

### DeepGOPlus (sequence CNN)

```bash
profuse train \
  model=deepgoplus \
  dataset=cafa3 \
  dataset.aspect=MFO \
  exp_name=deepgoplus_cafa3_mfo
```

### ProteinGOFusion (cross-modal protein + GO)

```bash
profuse train \
  model=protein_go_fusion_transformer \
  dataset=cafa3 \
  dataset.aspect=BPO \
  exp_name=protein_go_fusion_transformer_cafa3_bpo
```

### StructGNN (DeepFRI-style structure GNN)

```bash
profuse train \
  model=structgnn \
  dataset=pdb \
  dataset.aspect=MFO \
  exp_name=structgnn_pdb_mfo
```

### Common overrides

```bash
profuse train \
  model=deepgoplus \
  dataset=cafa3 \
  dataset.aspect=CCO \
  trainer.max_epochs=20 \
  dataset.batch_size=128 \
  +dataset.support_threshold=50 \
  exp_name=deepgoplus_s50_cco
```

### Residue-precomputed models

For models that consume saved residue embeddings, `dataset.loader_profile=auto` resolves to a low-RAM loader configuration:
- `num_workers=0`
- `persistent_workers=false`
- `prefetch_factor=null`
- `pin_memory=false`

For high-throughput shuffled training, use the `pt_files` residue backend on fast storage, in a separate `cache_dir`, with multiple DataLoader workers:

```bash
profuse train \
  model=deepgoplus_w_esm1b \
  dataset=profuse-cafa5 \
  dataset.aspect=MFO \
  model.featuriser.cfg.precomputed_cfg.backend=pt_files \
  model.featuriser.cfg.precomputed_cfg.cache_dir=$RES_PT_STORE \
  model.featuriser.cfg.precomputed_cfg.base_name=embeddings \
  dataset.loader_profile=standard \
  dataset.num_workers=16 \
  dataset.persistent_workers=true \
  dataset.prefetch_factor=4 \
  exp_name=deepgoplus_w_esm1b_mfo
```

`dataset.loader_profile=standard` applies to any residue backend when host RAM allows more loader concurrency. The other residue backends (`hdf5`, `lmdb`, `memmap`, prebatched caches) are described in [Embedding Creation](embedding_creation.md).

## 2) Preset configs (`*_preset.yaml`)

Preset configs expose a reduced set of model parameters.

`experiments/configs/model/esm_precomputed_preset.yaml` is an MLP on precomputed protein embeddings (MeanPoolMLP in
the paper). [experiments/README.md](https://github.com/boun-tabi-lifelu/profuse/blob/main/experiments/README.md) builds its embedding store and trains it:

```bash
profuse train model=esm_precomputed_preset \
  dataset=profuse-cafa5 dataset.aspect=MFO model.aspect=MFO \
  model.featuriser.precomputed_cfg.manifest_path=$MEAN/manifest.json \
  model.featuriser.precomputed_cfg.cache_dir=$MEAN model.featuriser.precomputed_cfg.local_dir=$MEAN \
  exp_name=meanpoolmlp_mfo
```

`$MEAN` is the directory of the protein embedding store.

## 3) Builder functions (`build_*`)

Python builders for preset-style model construction:
- `build_protein_cnn`
- `build_esm_mlp`
- `build_protein_layer_fusion`
- `build_embedding_mlp`
- `build_protein_structure_gnn`

### Example: ProteinCNN builder

```python
from profuse.models.sequential.protein_cnn import ProteinCNNPresetConfig, build_protein_cnn

preset = ProteinCNNPresetConfig(
    nb_filters=512,
    min_kernel=8,
    max_kernel=128,
    step=8,
    num_classes=7224,
    aspect="MFO",
)
model = build_protein_cnn(preset)
```

### Example: ESM-MLP builder

```python
from profuse.models.sequential.esm_mlp import ESMMLPPresetConfig, build_esm_mlp

preset = ESMMLPPresetConfig(
    esm_model="ESM-2-8M",
    pooling="mean",
    num_classes=7224,
    aspect="MFO",
)
model = build_esm_mlp(preset)
```

## 4) Direct Python orchestration

Configs can also be composed in Python with Hydra's compose API, which applies the defaults list of `train.yaml`:

```python
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from pytorch_lightning import Trainer

import profuse
from profuse.data.modules.datamodule import ProteinDataModule
from profuse.models.lightning_module import BaseLightningModule
from profuse.utils.hydra_plugins import register_experiments_searchpath

register_experiments_searchpath()  # adds experiments/configs (e.g. model=deepgoplus) to the search path
config_dir = str(Path(profuse.__file__).parent / "conf")
with initialize_config_dir(config_dir=config_dir, version_base="1.1"):
    cfg = compose(
        config_name="train",
        overrides=["model=deepgoplus", "dataset=cafa3", "dataset.aspect=MFO",
                   "exp_name=deepgoplus_python_api",
                   # logger and callback configs use ${hydra:run.dir}, which only `profuse train` sets
                   "~logger", "~callbacks"],
    )

loader = ProteinDataModule(**OmegaConf.to_container(cfg.dataset, resolve=True))
loader.setup()

if cfg.dataset.num_classes is None:
    cfg.dataset.num_classes = len(loader.mgr.go_terms_to_ids)

module = BaseLightningModule(cfg)
module.model.bind_dataset(loader.mgr)

trainer = Trainer(**cfg.trainer)
trainer.fit(module, loader)
```

## Component-level model config

Create `experiments/configs/model/my_model.yaml`:

```yaml
defaults:
  - /pooling@pooling: mean
  - /prediction_head@heads: mlp_small
  - _self_

_target_: profuse.models.base_model.BaseModel

protein_encoder:
  _target_: profuse.models.encoders.sequence.esm.ESMProteinEncoder
  model: ESM-2-8M
  path: ~/.cache/profuse/esm
  finetune: false
  layers: null

go_encoder: null
fusion: null
featuriser: null
go_featuriser: null
task_transform: null
```

Train it:

```bash
profuse train model=my_model dataset=cafa3 dataset.aspect=MFO exp_name=my_model_run
```

## Saving models locally or to the HF Hub, and inference

### Save locally only

```bash
profuse train \
  model=deepgoplus \
  dataset=cafa3 \
  dataset.aspect=MFO \
  exp_name=deepgoplus_cafa3_mfo \
  save_model.enabled=true \
  save_model.save_local=true \
  save_model.push_to_hub=false
```

### Push to HF Hub

```bash
profuse train \
  model=deepgoplus \
  dataset=cafa3 \
  dataset.aspect=MFO \
  exp_name=deepgoplus_cafa3_mfo \
  save_model.enabled=true \
  save_model.save_local=true \
  save_model.push_to_hub=true \
  save_model.repo_id=your-org/profuse-deepgoplus-cafa3-mfo \
  save_model.private=true \
  save_model.token=${HF_TOKEN}
```

### Run inference from an HF Hub model

```bash
profuse inference \
  inference.model_source=hf \
  inference.hf_repo_id=your-org/profuse-deepgoplus-cafa3-mfo \
  inference.source=fasta \
  inference.fasta_path=data/queries.fasta \
  inference.output_csv=predictions_hf.csv
```

`inference.hf_repo_id` takes a Hugging Face repo id, for example `organization-name/model-name`.

The HF loader accepts two artifact layouts:

- Hub layout: `config.json` + `pytorch_model.safetensors`
- BaseModel layout: `config.yaml` + `model.pt`

`save_pretrained()` / `push_to_hub()` write the Hub layout, which stores the Hub config payload, including `model_key` for registry-based reconstruction; use it for shared models.

For dataset-based inference with `model_source=hf`, set `inference.dataset=...` explicitly, since there is no local training `config.yaml` to fall back on.

## Evaluating trained models

With `cfg.test=true` (the default in `train.yaml`), predictions are saved under the run outputs after training.

Evaluate on a registered benchmark:

```bash
profuse benchmark run cafa3 predictions/cafa3/deepgoplus_s50/predictions_MFO_deepgoplus_s50.csv --save-dir results/cafa3/deepgoplus_s50/mfo
```

Evaluate with a custom ground-truth path:

```bash
profuse evaluate data/benchmarks/cafa3/dataset.json predictions/my_predictions.csv --save-dir results/custom_eval
```

See [Evaluation](evaluation.md) for the evaluation options.
