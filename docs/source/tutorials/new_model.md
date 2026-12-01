# Adding a New Model to profuse

This tutorial covers three ways of adding a model: composing existing components through configuration, writing a custom model class, and registering the model so that it can be saved to and loaded from the Hugging Face Hub.

## Model components

A profuse model is composed of the following components:

```
Input → Encoder → Pooling → Fusion → Prediction Head → Output
```

1. **Encoder**: transforms protein inputs (sequence/structure) into embeddings
2. **Pooling**: aggregates residue-level embeddings to protein level (optional)
3. **Fusion**: combines multiple modalities or feature sources (optional)
4. **Prediction Head**: maps embeddings to GO term predictions
5. **Loss Function**: training objective (configured separately from the model)

## Composing existing components

Existing components can be combined through configuration files without new code.

### Example 1: ESM-MLP

Create `experiments/configs/model/my_esm_model.yaml`:

```yaml
_target_: profuse.models.sequential.esm_mlp.build_esm_mlp
cfg:
  _target_: profuse.models.sequential.esm_mlp.ESMMLPPresetConfig
  esm_model: "ESM-2-150M"
  layers: null                    # Use last layer
  layer_merge: concat
  pooling: mean                   # Mean pooling over residues
  head_hidden: [1024, 512, 256]   # MLP head hidden sizes
  head_dropout: 0.2
  finetune: false                 # Freeze ESM weights
  num_classes: ${dataset.num_classes}
  aspect: ${dataset.aspect}
```

Train with:
```bash
profuse train model=my_esm_model dataset=blast_knn
```

### Example 2: Multi-layer ESM with concatenation

```yaml
_target_: profuse.models.sequential.esm_mlp.build_esm_mlp
cfg:
  _target_: profuse.models.sequential.esm_mlp.ESMMLPPresetConfig
  esm_model: "ESM-2-650M"
  layers: [30, 31, 32, 33]       # Use last 4 layers
  layer_merge: concat             # Concatenate layer outputs
  pooling: mean
  head_hidden: [2048, 1024, 512]  # Head for concatenated features
  head_dropout: 0.15
  finetune: false
  num_classes: ${dataset.num_classes}
  aspect: ${dataset.aspect}
```

## Writing a custom model

The example below encodes one-hot sequences with an LSTM, mean-pools the residue states and scores GO terms with an MLP head. The model subclasses `HubBaseModel` (`BaseModel` with Hugging Face Hub support) and passes its components to `BaseModel.__init__`, which requires `protein_encoder`, `pooling` and `heads`; `featuriser`, `go_encoder`, `fusion`, `go_featuriser`, `task_transform` and `hierarchy_constraint` are optional. `BaseModel.forward` takes a `BatchProteinInput` (a training batch carries `protein_ids`, raw `sequences` and `labels`), applies the featuriser, encoder, pooling and heads in that order, and returns a `BatchAnnotationOutput` with `(B, num_classes)` logits.

### Step 1: Define the model

Create `profuse/models/sequential/lstm_model.py`:

```python
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from profuse.features.featurizer import (
    ProteinFeaturizer,
    ProteinFeaturizerConfig,
    SequenceConfig,
)
from profuse.features.sequence import NUM_AAS
from profuse.models.encoders.base import BaseProteinEncoder
from profuse.models.hub import HubBaseModel, register_model
from profuse.models.pooling.base import MeanPooling
from profuse.models.prediction_heads.classifier import FunctionPredictionHead
from profuse.models.schema.inputs import BatchProteinInput
from profuse.models.schema.outputs import BatchResidueEmbeddingOutput


@dataclass
class LSTMModelConfig:
    """Hyperparameters of LSTMModel; also the payload saved by save_pretrained()."""
    num_classes: int = 1
    hidden_dim: int = 512
    num_layers: int = 2
    lstm_dropout: float = 0.3
    bidirectional: bool = True
    head_hidden: List[int] = field(default_factory=lambda: [512, 256])
    head_dropout: float = 0.1
    max_seq_len: int = 1000
    aspect: Optional[str] = None


class LSTMEncoder(BaseProteinEncoder):
    """LSTM over one-hot residues; returns padded residue embeddings and a residue mask."""

    def __init__(
        self,
        input_dim: int = NUM_AAS,
        hidden_dim: int = 512,
        num_layers: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = True,
        feature_key: str = "seq",
    ):
        super().__init__()
        self.feature_key = feature_key
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
            batch_first=True,
        )
        self.output_dim = hidden_dim * (2 if bidirectional else 1)

    def forward(self, protein_input: BatchProteinInput, **kwargs) -> BatchResidueEmbeddingOutput:
        x = protein_input.features[self.feature_key]  # (B, L, 23), padded to max_seq_len
        L = x.shape[1]
        lengths = torch.tensor([min(len(s), L) for s in protein_input.sequences]).clamp_min(1)
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=L)  # (B, L, output_dim)
        mask = torch.arange(L).unsqueeze(0) < lengths.unsqueeze(1)  # (B, L), True at residues
        return BatchResidueEmbeddingOutput(embeddings=out, batch_info=mask.to(x.device))


@register_model("lstm")
class LSTMModel(HubBaseModel):
    """One-hot sequence -> LSTM -> masked mean pooling -> MLP head."""

    def __init__(
        self,
        num_classes: int,
        hidden_dim: int = 512,
        num_layers: int = 2,
        lstm_dropout: float = 0.3,
        bidirectional: bool = True,
        head_hidden: Sequence[int] = (512, 256),
        head_dropout: float = 0.1,
        max_seq_len: int = 1000,
        aspect: Optional[str] = None,
        label2id: Optional[Dict[str, int]] = None,
    ):
        hparams = LSTMModelConfig(
            num_classes=int(num_classes),
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            lstm_dropout=lstm_dropout,
            bidirectional=bidirectional,
            head_hidden=list(head_hidden),
            head_dropout=head_dropout,
            max_seq_len=max_seq_len,
            aspect=aspect,
        )
        featuriser = ProteinFeaturizer(
            ProteinFeaturizerConfig(
                mode="sequence",
                seq_cfg=SequenceConfig(amino_acid_one_hot=True, max_seq_len=max_seq_len),
            )
        )  # writes the one-hot tensor to protein_input.features["seq"]
        encoder = LSTMEncoder(
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=lstm_dropout,
            bidirectional=bidirectional,
        )
        head = FunctionPredictionHead(
            input_dim=encoder.output_dim,
            output_dim=hparams.num_classes,
            hidden_dims=hparams.head_hidden,
            dropout=head_dropout,
        )
        # BaseModel.forward runs featuriser -> protein_encoder -> pooling -> heads.
        super().__init__(
            protein_encoder=encoder,
            pooling=MeanPooling(),
            heads=head,
            featuriser=featuriser,
        )
        self.model_config = hparams
        self.aspect = aspect
        # Filled by bind_dataset() during `profuse train` when left as None.
        self.label2id = label2id
        self.id2label = None if label2id is None else {v: k for k, v in label2id.items()}

    @classmethod
    def from_config(cls, cfg: LSTMModelConfig) -> "LSTMModel":
        return cls(**asdict(cfg))

    def to_config_dict(self) -> Dict[str, Any]:
        return {
            "model_key": self.model_key,
            **asdict(self.model_config),
            "label2id": self.label2id,
        }

    @classmethod
    def from_config_dict(cls, cfg: Dict[str, Any]) -> "LSTMModel":
        kwargs = dict(cfg)
        kwargs.pop("model_key", None)
        return cls(**kwargs)
```

The featuriser writes the one-hot tensor to `protein_input.features["seq"]`, padded to `max_seq_len` with the unknown-residue index. The encoder packs the sequences so that the LSTM skips the padding, and returns the residue states with a `(B, L)` residue mask in `batch_info`; `MeanPooling` averages over the masked residues only. `@register_model("lstm")` adds the class to `MODEL_REGISTRY` under the key `lstm` and sets `model_key`. `to_config_dict()` and `from_config_dict()` serialize the hyperparameters and the label map for `save_pretrained()` and `from_pretrained()`. During `profuse train`, `bind_dataset()` sets `label2id` and `id2label` from the dataset.

### Step 2: Create the configuration file

Create `experiments/configs/model/lstm.yaml`:

```yaml
_target_: profuse.models.sequential.lstm_model.LSTMModel
num_classes: ${dataset.num_classes}
hidden_dim: 512
num_layers: 2
lstm_dropout: 0.3
bidirectional: true
head_hidden: [512, 256]
head_dropout: 0.1
max_seq_len: 1000
aspect: ${dataset.aspect}
```

Hydra calls `_target_` with the remaining keys as keyword arguments; `${dataset.num_classes}` and `${dataset.aspect}` are resolved after the dataset is loaded. A model config with both `protein_encoder` and `heads` at the top level is built as a component-level `BaseModel` instead, so a custom model should not use these two names as configuration keys.

### Step 3: Train the model

```bash
# Train on CAFA5 MFO
profuse train model=lstm dataset=cafa5 dataset.aspect=MFO

# Train on BlastKNN
profuse train model=lstm dataset=blast_knn dataset.aspect=BPO

# Custom training parameters
profuse train model=lstm dataset=cafa5 \
  model.hidden_dim=1024 \
  model.num_layers=3 \
  trainer.max_epochs=50
```

## Model registration and Hub integration

### Unified model creation

`BaseModel.create(...)` accepts several model specifications through one interface:

- Hydra-style config objects
- Registered model keys such as `"deepgoplus"` or `"embedding_mlp"`
- Explicit model classes
- Hub config payloads containing `model_key`
- Full component-level `BaseModel` configs

```python
from profuse.models.base_model import BaseModel
from profuse.models.sequential.emb_mlp import EmbeddingMLP, EmbeddingMLPConfig

# From a registry key + kwargs
model = BaseModel.create(
    model="embedding_mlp",
    init_kwargs={"encoder_dim": 1280, "source_name": "esm1b_hf"},
)

# From an explicit class + structured config
model = BaseModel.create(
    model=EmbeddingMLP,
    config=EmbeddingMLPConfig(encoder_dim=1280, source_name="esm1b_hf"),
)

# From a loaded config payload
model = BaseModel.create(config=cfg)
```

Direct class construction, config-driven construction and deserialization all go through this entrypoint.

### Hub compatibility

A model can be saved to and loaded from the Hugging Face Hub when it:

1. **Inherits from `HubBaseModel`**, which provides `save_pretrained()` and `from_pretrained()`
2. **Uses the `@register_model` decorator**, which adds it to the profuse model registry
3. **Implements**:
   - `to_config_dict()`: serialize the model configuration
   - `from_config_dict()`: build the model from that configuration

`LSTMModel` above meets these requirements. `from_pretrained()` rebuilds the model from the `model_key` stored in `config.json`, so the module that defines the class must be imported before loading. For `profuse inference` to import it, add the key and module path to `CANONICAL_MODEL_IMPORT_PATHS` in `profuse/models/hub.py`:

```python
CANONICAL_MODEL_IMPORT_PATHS: Dict[str, str] = {
    # ... existing entries
    "lstm": "profuse.models.sequential.lstm_model",
}
```

### Saving and loading

```python
from profuse.models.sequential.lstm_model import LSTMModel

model = LSTMModel(num_classes=7224, aspect="MFO")
# ... train model ...

# Save locally
model.save_pretrained("./my_model")

# Push to Hub
model.push_to_hub("username/my-protein-model")
```

Artifact formats:

- `save_pretrained()` writes `config.json` and `pytorch_model.safetensors`
- `BaseModel.save(...)` writes `config.yaml` and `model.pt`

Both layouts are loaded by the unified loader, including `from_pretrained(...)` and `profuse inference inference.model_source=hf ...`. `save_pretrained()` also stores the Hub config payload and `model_key`, so it is the layout to use for Hub uploads.

Load from the Hub:

```python
import profuse.models.sequential.lstm_model  # registers the "lstm" key
from profuse.models.hub import MODEL_REGISTRY
from profuse.models.schema.inputs import BatchProteinInput

# Load from Hub
model = MODEL_REGISTRY["lstm"].from_pretrained(
    "username/my-protein-model"
)

# Use for inference
protein_input = BatchProteinInput(protein_ids=["P1"], sequences=["MKTAYIAKQRQISFVKSHFSRQ"])
predictions = model.predict(protein_input)
```

## Testing the model

### Unit tests

Create `tests/models/test_lstm_model.py`:

```python
import torch

from profuse.models.base_model import BaseModel
from profuse.models.schema.inputs import BatchProteinInput
from profuse.models.sequential.lstm_model import LSTMModel, LSTMModelConfig


def _batch():
    return BatchProteinInput(
        protein_ids=["P1", "P2", "P3"],
        sequences=["MKTAYIAKQR", "MALWMRLLPLLALLALWGPDPAAA", "MSE"],
    )


def test_lstm_model_forward():
    model = LSTMModel(num_classes=100, hidden_dim=32, num_layers=1, head_hidden=[64], max_seq_len=50)
    output = model(_batch())
    assert output.logits.shape == (3, 100)
    assert output.protein_ids == ["P1", "P2", "P3"]


def test_lstm_model_create_from_config():
    model = BaseModel.create(model=LSTMModel, config=LSTMModelConfig(num_classes=10, hidden_dim=32))
    assert isinstance(model, LSTMModel)


def test_lstm_model_save_load(tmp_path):
    model = LSTMModel(num_classes=10, hidden_dim=32, num_layers=1, max_seq_len=50,
                      label2id={f"GO:{i:07d}": i for i in range(10)})
    model.save_pretrained(tmp_path / "model")
    loaded = LSTMModel.from_pretrained(str(tmp_path / "model"))

    assert loaded.to_config_dict() == model.to_config_dict()
    model.eval()
    loaded.eval()
    with torch.no_grad():
        assert torch.allclose(model(_batch()).logits, loaded(_batch()).logits)
```

Run tests:

```bash
pytest tests/models/test_lstm_model.py -v
```

### Integration test

Train on a few batches. Trainer arguments that are not in the trainer config take a `+` prefix:

```bash
# Quick training test (3 batches)
profuse train model=lstm dataset=blast_knn \
  +trainer.limit_train_batches=3 \
  +trainer.limit_val_batches=3 \
  trainer.max_epochs=2

# Run 1 batch of train/val/test
profuse train model=lstm dataset=blast_knn \
  +trainer.fast_dev_run=true
```

## Reference implementations

- [`profuse/models/sequential/protein_cnn.py`](https://github.com/boun-tabi-lifelu/profuse/blob/main/profuse/models/sequential/protein_cnn.py) (ProteinCNN, the DeepGOPlus CNN): multi-kernel 1D CNN encoder for protein sequences, configurable prediction head with dropout, featuriser integration, `@register_model`.
- [`profuse/models/sequential/esm_mlp.py`](https://github.com/boun-tabi-lifelu/profuse/blob/main/profuse/models/sequential/esm_mlp.py) (ESM-MLP): pre-trained ESM embeddings, layer selection and merging, fine-tuned or frozen encoders, pooling of residue-level features.
- [`profuse/models/sequential/protein_go_fusion.py`](https://github.com/boun-tabi-lifelu/profuse/blob/main/profuse/models/sequential/protein_go_fusion.py) (ProteinGOFusion): a protein branch and a GO-term branch, each with its own featuriser and encoder; fusion modules that score proteins against GO-term embeddings (LatentFusion, CrossAttnFusion); GO-term representations from learnt index embeddings, anc2vec and SBERT.

## Troubleshooting

**"Unknown model_key '...' and no import path is registered for it"**: the module that defines the model was not imported before loading, or the class lacks `@register_model`. Import the module first, or add the key to `CANONICAL_MODEL_IMPORT_PATHS` as described under Hub compatibility.

**"Shape mismatch in prediction head"**: the encoder output dimension must equal the head input dimension:
```python
# Encoder output
encoder_output_dim = encoder.output_dim

# Head input
head = FunctionPredictionHead(input_dim=encoder_output_dim, ...)
```

**"Config not found"**: check the YAML location and the Hydra search path:
```bash
# Config should be in experiments/configs/model/
ls experiments/configs/model/my_model.yaml

# Test config loading
profuse train model=my_model --cfg job
```

**Out of memory during training**: reduce the batch size or use mixed precision:
```yaml
dataset:
  batch_size: 16

trainer:
  precision: 16
```

## Further reading

- [Model Architecture Overview](../architectural_overview.md)
- [Quick Start](../quickstart.md)
- [Evaluation Metrics](../modules/evaluation.rst)
- [Hugging Face Hub documentation](https://huggingface.co/docs/hub/models)
