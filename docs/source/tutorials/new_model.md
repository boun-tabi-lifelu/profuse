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

Create a configuration file `conf/model/my_esm_model.yaml`:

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

The example below implements a bidirectional LSTM model. `forward` takes a `BatchProteinInput` and returns a `BatchAnnotationOutput`, the input and output types used by the training pipeline.

### Step 1: Define the model

Create `profuse/models/sequential/lstm_model.py`:

```python
from typing import Any, Dict, List, Optional, Union
from dataclasses import dataclass, field, asdict, is_dataclass

import torch
import torch.nn as nn
import json

from profuse.models.hub import register_model, HubBaseModel
from profuse.models.prediction_heads.classifier import (
    FunctionPredictionHead,
    FunctionHeadConfig,
)
from profuse.models.schema.inputs import ProteinInput, BatchProteinInput
from profuse.models.schema.outputs import (
    BatchProteinEmbeddingOutput,
    BatchAnnotationOutput,
)
from profuse.features.featurizer import (
    ProteinFeaturizer,
    ProteinFeaturizerConfig,
    SequenceConfig,
)


# ==============================
# Configuration Dataclasses
# ==============================
@dataclass
class LSTMEncoderConfig:
    """Configuration for LSTM encoder."""
    input_dim: int = 23              # Amino acid one-hot dimension
    hidden_dim: int = 512            # LSTM hidden dimension
    num_layers: int = 2              # Number of LSTM layers
    dropout: float = 0.3             # Dropout between LSTM layers
    bidirectional: bool = True       # Use bidirectional LSTM


@dataclass
class LSTMModelConfig:
    """Full configuration for LSTM model."""
    encoder: LSTMEncoderConfig = field(default_factory=LSTMEncoderConfig)
    head: FunctionHeadConfig = field(
        default_factory=lambda: FunctionHeadConfig(
            output_dim=1, hidden_dims=[512, 256], dropout=0.1
        )
    )
    featuriser: Optional[nn.Module] = None
    task_transform: Optional[nn.Module] = None
    label2id: Optional[Dict[str, int]] = None
    id2label: Optional[Dict[int, str]] = None
    aspect: Optional[str] = None


@dataclass
class LSTMModelPresetConfig:
    """Flat preset configuration used by build_lstm_model."""
    hidden_dim: int = 512
    num_layers: int = 2
    lstm_dropout: float = 0.3
    bidirectional: bool = True
    head_hidden: List[int] = field(default_factory=lambda: [512, 256])
    head_dropout: float = 0.1
    num_classes: int = 1
    label2id: Optional[Union[Dict[str, int], str]] = None
    id2label: Optional[Dict[int, str]] = None
    aspect: Optional[str] = None


# ==============================
# LSTM Encoder Component
# ==============================
class LSTMEncoder(nn.Module):
    """Bidirectional LSTM encoder for protein sequences."""
    
    def __init__(
        self,
        input_dim: int = 23,
        hidden_dim: int = 512,
        num_layers: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = True,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
            batch_first=True,
        )
        
        # Output dimension
        self.output_dim = hidden_dim * 2 if bidirectional else hidden_dim
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through LSTM.
        
        Args:
            x: (batch_size, seq_len, input_dim)
        
        Returns:
            (batch_size, seq_len, hidden_dim * 2) if bidirectional
        """
        # LSTM forward
        lstm_out, (h_n, c_n) = self.lstm(x)
        return lstm_out
    
    def get_config(self) -> Dict[str, Any]:
        return {
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "bidirectional": self.bidirectional,
        }


# ==============================
# Builder Function
# ==============================
def build_lstm_model(cfg: LSTMModelPresetConfig) -> "LSTMModel":
    """Build LSTM model from preset config."""
    
    # Handle label2id from JSON file or dict
    if isinstance(cfg.label2id, str):
        with open(cfg.label2id, "r") as f:
            cfg.label2id = json.load(f)
    
    # Construct full config
    full_config = LSTMModelConfig(
        encoder=LSTMEncoderConfig(
            input_dim=23,  # One-hot amino acids
            hidden_dim=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            dropout=cfg.lstm_dropout,
            bidirectional=cfg.bidirectional,
        ),
        head=FunctionHeadConfig(
            output_dim=cfg.num_classes,
            hidden_dims=cfg.head_hidden,
            dropout=cfg.head_dropout,
        ),
        label2id=cfg.label2id,
        id2label=cfg.id2label,
        aspect=cfg.aspect,
    )
    
    return LSTMModel.from_config(full_config)


# ==============================
# Model Definition
# ==============================
@register_model("lstm_model")
class LSTMModel(HubBaseModel):
    """
    LSTM-based protein function prediction model.
    
    Architecture:
        Input (one-hot) → Bi-LSTM → Mean Pooling → MLP Head → Predictions
    """
    
    def __init__(
        self,
        encoder: Union[LSTMEncoderConfig, Dict[str, Any], None] = None,
        head: Union[FunctionHeadConfig, Dict[str, Any], None] = None,
        featuriser: Optional[nn.Module] = None,
        task_transform: Optional[nn.Module] = None,
        aspect: Optional[str] = None,
        label2id: Optional[Dict[str, int]] = None,
        id2label: Optional[Dict[int, str]] = None,
    ):
        super().__init__()
        
        # Normalize encoder config
        if encoder is None:
            encoder = LSTMEncoderConfig()
        if is_dataclass(encoder):
            encoder = asdict(encoder)
        
        # Normalize head config
        if head is None:
            head = FunctionHeadConfig(output_dim=1, hidden_dims=[512, 256])
        if is_dataclass(head):
            head = asdict(head)
        
        # Build encoder
        self.encoder = LSTMEncoder(**encoder)
        
        # Build prediction head
        self.prediction_head = FunctionPredictionHead(
            input_dim=self.encoder.output_dim,
            **head,
        )
        
        # Setup featuriser (default: one-hot amino acids)
        if featuriser is None:
            default_seq_cfg = SequenceConfig(
                amino_acid_one_hot=True,
                use_positional_encoding=False,
            )
            default_feat_cfg = ProteinFeaturizerConfig(
                mode="sequence",
                seq_cfg=default_seq_cfg,
            )
            featuriser = ProteinFeaturizer(cfg=default_feat_cfg)
        elif is_dataclass(featuriser):
            featuriser = ProteinFeaturizer(cfg=featuriser)
        elif isinstance(featuriser, dict):
            feat_cfg = ProteinFeaturizerConfig(**featuriser)
            featuriser = ProteinFeaturizer(cfg=feat_cfg)
        
        self.featuriser = featuriser
        self.task_transform = task_transform
        
        # Metadata
        self.aspect = aspect
        self.label2id = label2id or {}
        self.id2label = id2label or {}
        if not self.id2label and self.label2id:
            self.id2label = {v: k for k, v in self.label2id.items()}
        
        self.model_key = "lstm_model"
    
    def forward(self, protein_input: BatchProteinInput) -> BatchAnnotationOutput:
        """Forward pass."""
        
        # Apply featuriser to get one-hot encoded sequences
        if self.featuriser is not None:
            protein_input = self.featuriser(protein_input)
        
        if self.task_transform is not None:
            protein_input = self.task_transform(protein_input)
        
        # Get sequence features: (B, L, 23)
        x = protein_input.features["sequence"]
        
        # LSTM encoding: (B, L, hidden_dim * 2)
        lstm_out = self.encoder(x)
        
        # Mean pooling over sequence length: (B, hidden_dim * 2)
        pooled = lstm_out.mean(dim=1)
        
        # Wrap in BatchProteinEmbeddingOutput
        protein_emb = BatchProteinEmbeddingOutput(
            embeddings=pooled,
            sources=["lstm"],
        )
        
        # Prediction head: (B, num_classes)
        output = self.prediction_head(protein_emb)
        output.protein_ids = protein_input.protein_ids
        
        return output
    
    @classmethod
    def from_config(cls, cfg: LSTMModelConfig) -> "LSTMModel":
        """Build model from full config."""
        return cls(
            encoder=cfg.encoder,
            head=cfg.head,
            featuriser=cfg.featuriser,
            task_transform=cfg.task_transform,
            aspect=cfg.aspect,
            label2id=cfg.label2id,
            id2label=cfg.id2label,
        )
    
    @classmethod
    def from_config_dict(cls, cfg: Dict[str, Any]) -> "LSTMModel":
        """Load from config dict (for Hub loading)."""
        if "cfg" in cfg:
            return cls.from_config(
                LSTMModelConfig(**cfg["cfg"])
            )
        return cls(**cfg)
    
    def to_config_dict(self) -> Dict[str, Any]:
        """Save config dict (for Hub saving)."""
        return {
            "model_key": self.model_key,
            "cfg": {
                "encoder": self.encoder.get_config(),
                "head": {
                    "output_dim": self.prediction_head.classifier[-1].out_features,
                    "hidden_dims": [
                        layer.out_features
                        for layer in self.prediction_head.classifier[:-1]
                        if isinstance(layer, nn.Linear)
                    ],
                },
                "aspect": self.aspect,
                "label2id": self.label2id,
                "id2label": self.id2label,
            },
        }
```

### Step 2: Create the configuration file

Create `profuse/conf/model/lstm_preset.yaml`:

```yaml
_target_: profuse.models.sequential.lstm_model.build_lstm_model
cfg:
  _target_: profuse.models.sequential.lstm_model.LSTMModelPresetConfig
  hidden_dim: 512
  num_layers: 2
  lstm_dropout: 0.3
  bidirectional: true
  head_hidden: [512, 256]
  head_dropout: 0.1
  num_classes: ${dataset.num_classes}
  aspect: ${dataset.aspect}
  label2id: ${dataset.label_map_path}
  id2label: null
```

### Step 3: Train the model

```bash
# Train on CAFA5 MFO
profuse train model=lstm_preset dataset=cafa5 dataset.aspect=MFO

# Train on BlastKNN
profuse train model=lstm_preset dataset=blast_knn dataset.aspect=BPO

# Custom training parameters
profuse train model=lstm_preset dataset=cafa5 \
  model.cfg.hidden_dim=1024 \
  model.cfg.num_layers=3 \
  trainer.max_epochs=50
```

## Multi-modal models

The following sketch combines a sequence encoder and a structure encoder through a fusion module.

Create `profuse/models/multimodal/seq_struct_model.py`:

```python
from profuse.models.hub import register_model, HubBaseModel
from profuse.models.encoders.sequence.esm import ESMProteinEncoder
from profuse.models.encoders.structure.gnn import ProteinGNN
from profuse.models.fusion.mlp_fusion import MLPFusion
from profuse.models.prediction_heads.classifier import FunctionPredictionHead


@register_model("seq_struct_model")
class SequenceStructureModel(HubBaseModel):
    """Fusion model combining sequence and structure."""
    
    def __init__(
        self,
        seq_encoder_config: dict,
        struct_encoder_config: dict,
        fusion_config: dict,
        head_config: dict,
        **kwargs
    ):
        super().__init__()
        
        # Build encoders
        self.seq_encoder = ESMProteinEncoder(**seq_encoder_config)
        self.struct_encoder = ProteinGNN(**struct_encoder_config)
        
        # Fusion layer
        fusion_input_dim = (
            self.seq_encoder.output_dim + 
            self.struct_encoder.output_dim
        )
        self.fusion = MLPFusion(
            input_dim=fusion_input_dim,
            **fusion_config
        )
        
        # Prediction head
        self.head = FunctionPredictionHead(
            input_dim=self.fusion.output_dim,
            **head_config
        )
    
    def forward(self, protein_input: BatchProteinInput):
        # Encode sequence
        seq_emb = self.seq_encoder(protein_input)
        
        # Encode structure
        struct_emb = self.struct_encoder(protein_input)
        
        # Fuse modalities
        fused = self.fusion(seq_emb, struct_emb)
        
        # Predict
        return self.head(fused)
```

Configuration `conf/model/seq_struct_fusion.yaml`:

```yaml
_target_: profuse.models.multimodal.seq_struct_model.SequenceStructureModel
seq_encoder_config:
  model: "ESM-2-150M"
  finetune: false
struct_encoder_config:
  hidden_dim: 512
  num_layers: 3
fusion_config:
  hidden_dims: [1024, 512]
  dropout: 0.2
head_config:
  output_dim: ${dataset.num_classes}
  hidden_dims: [512, 256]
  dropout: 0.1
aspect: ${dataset.aspect}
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

`LSTMModel` above implements both methods. A minimal skeleton:

```python
from profuse.models.hub import register_model, HubBaseModel

@register_model("my_custom_model")
class MyCustomModel(HubBaseModel):
    def __init__(self, ...):
        super().__init__()
        self.model_key = "my_custom_model"
        # ... initialize components
    
    def forward(self, protein_input: BatchProteinInput):
        # ... forward logic
        pass
    
    def to_config_dict(self) -> Dict[str, Any]:
        """Save configuration for Hub."""
        return {
            "model_key": self.model_key,
            "cfg": {
                "param1": self.param1,
                "param2": self.param2,
                # ... all hyperparameters
            },
        }
    
    @classmethod
    def from_config_dict(cls, cfg: Dict[str, Any]):
        """Load from Hub configuration."""
        if "cfg" in cfg:
            return cls(**cfg["cfg"])
        return cls(**cfg)
```

### Saving and loading

```python
# In your training script
model = MyCustomModel(...)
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
from profuse.models.hub import MODEL_REGISTRY

# Load from Hub
model = MODEL_REGISTRY["my_custom_model"].from_pretrained(
    "username/my-protein-model"
)

# Use for inference
predictions = model.predict(protein_input)
```

## Testing the model

### Unit tests

Create `tests/models/test_lstm_model.py`:

```python
import pytest
import torch
from profuse.models.sequential.lstm_model import LSTMModel, LSTMModelConfig
from profuse.models.schema.inputs import BatchProteinInput


def test_lstm_model_forward():
    """Test LSTM model forward pass."""
    config = LSTMModelConfig(
        encoder={"hidden_dim": 256, "num_layers": 2},
        head={"output_dim": 100, "hidden_dims": [256, 128]},
    )
    model = LSTMModel.from_config(config)
    
    # Create dummy input
    batch_size, seq_len = 4, 100
    protein_input = BatchProteinInput(
        protein_ids=["P1", "P2", "P3", "P4"],
        sequences=["A" * seq_len] * batch_size,
    )
    
    # Forward pass
    output = model(protein_input)
    
    assert output.logits.shape == (batch_size, 100)
    assert len(output.protein_ids) == batch_size


def test_lstm_model_save_load(tmp_path):
    """Test model serialization."""
    model = LSTMModel.from_config(LSTMModelConfig())
    
    # Save
    save_path = tmp_path / "model"
    model.save_pretrained(str(save_path))
    
    # Load
    loaded_model = LSTMModel.from_pretrained(str(save_path))
    
    # Verify config matches
    assert model.to_config_dict() == loaded_model.to_config_dict()
```

Run tests:

```bash
pytest tests/models/test_lstm_model.py -v
```

### Integration test

Train on a few batches:

```bash
# Quick training test (3 batches)
profuse train model=lstm_preset dataset=blast_knn \
  trainer.limit_train_batches=3 \
  trainer.limit_val_batches=3 \
  trainer.max_epochs=2

# Run 1 batch of train/val/test
profuse train model=my_model dataset=blast_knn \
  trainer.fast_dev_run=true
```

## Reference implementations

- [`profuse/models/sequential/protein_cnn.py`](../../../profuse/models/sequential/protein_cnn.py) (ProteinCNN, the DeepGOPlus CNN): multi-kernel 1D CNN encoder for protein sequences, configurable prediction head with dropout, featuriser integration, `@register_model`.
- [`profuse/models/sequential/esm_mlp.py`](../../../profuse/models/sequential/esm_mlp.py) (ESM-MLP): pre-trained ESM embeddings, layer selection and merging, fine-tuned or frozen encoders, pooling of residue-level features.
- [`profuse/models/sequential/protein_go_fusion.py`](../../../profuse/models/sequential/protein_go_fusion.py) (ProteinGOFusion): a protein branch and a GO-term branch, each with its own featuriser and encoder; fusion modules that score proteins against GO-term embeddings (LatentFusion, CrossAttnFusion); GO-term representations from learnt index embeddings, anc2vec and SBERT.

## Troubleshooting

**"Model not found in registry"**: the model class is missing the decorator:
```python
@register_model("my_model")
class MyModel(HubBaseModel):
    pass
```

**"Shape mismatch in prediction head"**: the encoder output dimension must equal the head input dimension:
```python
# Encoder output
encoder_output_dim = encoder.output_dim

# Head input
head = FunctionPredictionHead(input_dim=encoder_output_dim, ...)
```

**"Config not found"**: check the YAML location and the Hydra search path:
```bash
# Config should be in profuse/conf/model/
ls profuse/conf/model/my_model.yaml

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
