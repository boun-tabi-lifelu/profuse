# Training Neural Models

This tutorial documents neural training workflows in profuse with four complementary approaches:
- Hydra component/model configs
- Preset model configs (`*_preset.yaml`)
- Builder-based preset APIs (`build_*`, sometimes called build-preset style)
- Direct Python orchestration

## Training entrypoint

Primary entrypoint:

```bash
python -m profuse.train ...
```

Training config root: `profuse/conf/train.yaml`

## Model component architecture

Most models are built from reusable components:
- Protein encoder
- Optional GO encoder
- Optional fusion module
- Pooling module
- Prediction head
- Optional featuriser / task transform

Config sources:
- Base library defaults: `profuse/conf/`
- Experiment presets: `experiments/configs/`

## Construction Path Guidance

The recommended canonical constructor path is `BaseModel.create(...)` (or
`instantiate_model(...)` internally), because it centralizes model resolution,
config normalization, and registry integration.

Supported entrypoints:
- `BaseModel.create(...)` with class/config references (recommended)
- Direct model class construction (valid for explicit Python orchestration)
- Preset builders like `build_protein_cnn(...)` and `build_embedding_mlp(...)`

Edge cases to keep in mind:
- Keep encoder and featuriser feature keys aligned for precomputed embeddings.
- Prefer config-based loading for checkpoints when applying config overrides.
- Preset builders are convenience wrappers; convert to full configs for complex
  override scenarios and reproducible experiment tracking.

## 1) Hydra model config approach

This is the standard workflow for reproducible experiments.

### DeepGOPlus (sequence CNN)

```bash
python -m profuse.train \
  model=deepgoplus \
  dataset=cafa3 \
  dataset.aspect=MFO \
  exp_name=deepgoplus_cafa3_mfo
```

### ProteinGOFusion (cross-modal protein + GO)

```bash
python -m profuse.train \
  model=protein_go_fusion_transformer \
  dataset=cafa3 \
  dataset.aspect=BPO \
  exp_name=protein_go_fusion_transformer_cafa3_bpo
```

### StructGNN (DeepFRI-style structure GNN)

```bash
python -m profuse.train \
  model=structgnn \
  dataset=pdb \
  dataset.aspect=MFO \
  exp_name=structgnn_pdb_mfo
```

### Common overrides

```bash
python -m profuse.train \
  model=deepgoplus \
  dataset=cafa3 \
  dataset.aspect=CCO \
  trainer.max_epochs=20 \
  dataset.batch_size=128 \
  +dataset.support_threshold=50 \
  exp_name=deepgoplus_s50_cco
```

### Residue-precomputed models

For models that consume saved residue embeddings, profuse now defaults
`dataset.loader_profile=auto` to a low-RAM loader configuration:
- `num_workers=0`
- `persistent_workers=false`
- `prefetch_factor=null`
- `pin_memory=false`

For high-throughput shuffled training, prefer the `pt_files` residue backend on
in a separate `cache_dir`. Example:
fast storage and use multiple DataLoader workers. Example:

```bash
python -m profuse.train \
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

Use `hdf5` for compact single-file conversion/inspection, `lmdb` for a single
key-value deployment artifact, `memmap` for a simple local contiguous cache, and
prebatched caches when fixed batch composition is acceptable and input loading
still dominates training.
If you want higher dataloader throughput and can afford the RAM with any residue
backend, switch back to:

```bash
dataset.loader_profile=standard
```

## 2) Preset config approach (`*_preset.yaml`)

Preset configs simplify model selection with fewer moving parts.

Available examples in `experiments/configs/model/`:
- `deepgoplus_preset.yaml`
- `esm_mlp_preset.yaml`
- `esm_precomputed_preset.yaml`
- `interlabelgo_preset.yaml`

### Example

```bash
python -m profuse.train \
  model=deepgoplus_preset \
  dataset=cafa3 \
  dataset.aspect=MFO \
  exp_name=deepgoplus_preset_mfo
```

These preset configs map to builder-style APIs internally.

## 3) Builder-based preset approach (`build_*`)

profuse exposes Python builders for preset-like model construction:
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

## 4) Direct Python orchestration approach

Use this when you want full control over config composition in code.

```python
from omegaconf import OmegaConf
from pytorch_lightning import Trainer
from profuse.data.modules.datamodule import ProteinDataModule
from profuse.models.lightning_module import BaseLightningModule

cfg = OmegaConf.load("profuse/conf/train.yaml")
cfg.model = OmegaConf.load("experiments/configs/model/deepgoplus.yaml")
cfg.dataset = OmegaConf.load("experiments/configs/dataset/cafa3.yaml")
cfg.dataset.aspect = "MFO"
cfg.exp_name = "deepgoplus_python_api"

loader = ProteinDataModule(**cfg.dataset)
loader.setup()

if cfg.dataset.num_classes is None:
    cfg.dataset.num_classes = len(loader.mgr.go_terms_to_ids)

module = BaseLightningModule(cfg)
module.model.bind_dataset(loader.mgr)

trainer = Trainer(**cfg.trainer)
trainer.fit(module, loader)
```

## Component-level customization example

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
python -m profuse.train model=my_model dataset=cafa3 dataset.aspect=MFO exp_name=my_model_run
```

## Save model locally / HF Hub and load for inference

### Save locally only

```bash
python -m profuse.train \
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
python -m profuse.train \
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

### Run inference from HF Hub model

```bash
python -m profuse.inference \
  inference.model_source=hf \
  inference.hf_repo_id=your-org/profuse-deepgoplus-cafa3-mfo \
  inference.source=fasta \
  inference.fasta_path=data/queries.fasta \
  inference.output_csv=predictions_hf.csv
```

`inference.hf_repo_id` accepts the usual Hugging Face repo id form, for example `organization-name/model-name`.

The HF loader now supports two artifact layouts:

- Preferred Hub layout: `config.json` + `pytorch_model.safetensors`
- Compatible BaseModel layout: `config.yaml` + `model.pt`

The preferred layout is what `save_pretrained()` / `push_to_hub()` produce. It should be used for new shared models because it preserves the Hub-oriented config payload, including `model_key` for registry-based reconstruction.

For dataset-based inference with `model_source=hf`, set `inference.dataset=...` explicitly because there is no local training `config.yaml` fallback.

## Evaluate/benchmark trained models

After training (`cfg.test=true` by default in `train.yaml`), predictions are saved under run outputs.

Evaluate on a registered benchmark:

```bash
profuse benchmark run cafa3 predictions/cafa3/deepgoplus_s50/predictions_MFO_deepgoplus_s50.csv --save-dir results/cafa3/deepgoplus_s50/mfo
```

Evaluate with custom ground truth path:

```bash
profuse evaluate data/benchmarks/cafa3/dataset.json predictions/my_predictions.csv --save-dir results/custom_eval
```

## Summary

- Use Hydra configs for standard training and reproducibility.
- Use preset configs for quick model iteration.
- Use `build_*` preset builders for Python-native model construction.
- Use direct Python orchestration when integrating profuse into custom pipelines.
