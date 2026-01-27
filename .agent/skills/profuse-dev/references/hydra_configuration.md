# Hydra Configuration Guide

## Overview

Profuse uses [Hydra](https://hydra.cc/) for managing experiment configurations. This enables:
- **Composable configs**: Mix and match components
- **CLI overrides**: Change parameters without editing files
- **Multi-run sweeps**: Run experiments with different parameters
- **Reproducibility**: Track all configurations

## Configuration Structure

```
profuse/conf/
├── train.yaml          # Main entry point for training
├── baseline.yaml       # Entry point for baselines
├── inference.yaml      # Entry point for inference
├── dataset/            # Dataset configurations
├── model/              # Model architectures
├── encoder/            # Protein encoders
├── trainer/            # PyTorch Lightning trainer settings
├── callbacks/          # Training callbacks
├── optimizer/          # Optimizers
├── scheduler/          # Learning rate schedulers
└── logger/             # Experiment loggers (wandb, tensorboard)
```

## Basic Usage

### Running with Default Config

```bash
# Uses profuse/conf/train.yaml with all defaults
profuse train
```

### Overriding Config Groups

```bash
# Use different dataset and model
profuse train dataset=cafa5 model=esm

# Override specific values
profuse train dataset=cafa5 dataset.aspect=MFO trainer.max_epochs=50
```

### Multi-Run Sweeps

```bash
# Run with multiple parameter combinations
profuse train -m dataset=cafa5,pdb model=esm,prottrans

# Parameter grid
profuse train -m optimizer.lr=1e-4,1e-5,1e-6 dataset.aspect=MFO,BPO,CCO
```

## Config File Anatomy

### Main Config (train.yaml)

```yaml
# Defaults specify which config to load from each group
defaults:
  - dataset: cafa5
  - model: esm
  - encoder: esm
  - trainer: default
  - optimizer: adam
  - scheduler: reduce_on_plateau
  - callbacks: default
  - logger: wandb

# Top-level parameters
exp_name: my_experiment
seed: 42
test: true  # Run testing after training
save_model: false

# Can override nested values
trainer:
  max_epochs: 100
  accelerator: gpu
```

### Dataset Config (dataset/cafa5.yaml)

```yaml
_target_: profuse.data.modules.datamodule.ProteinDataModule

# Dataset loading
benchmark_name: cafa5
aspect: MFO  # or BPO, CCO
propagate: true

# Data loading
batch_size: 32
num_workers: 4
pin_memory: true

# Optional filtering
max_sequence_length: 1024
min_annotations: 1
```

### Model Config (model/esm.yaml)

```yaml
_target_: profuse.models.MyModel

# Model architecture
encoder:
  _target_: profuse.models.encoders.ESMEncoder
  model_name: "facebook/esm2_t33_650M_UR50D"
  freeze: false

pooling:
  _target_: profuse.models.pooling.MeanPooling

prediction_head:
  _target_: profuse.models.prediction_heads.MLPHead
  hidden_dim: 512
  dropout: 0.1

# Training
num_classes: ${dataset.num_classes}  # Reference other config
```

## Variable Interpolation

### Referencing Other Config Values

```yaml
# In train.yaml
dataset:
  batch_size: 32

model:
  # Reference dataset.batch_size
  effective_batch_size: ${dataset.batch_size}
```

### Environment Variables

```yaml
# Read from environment
data_dir: ${env:PROFUSE_DATA_DIR, "data"}  # Default to "data"
wandb_api_key: ${env:WANDB_API_KEY}
```

### Hydra Runtime Variables

```yaml
# Access Hydra's working directory
output_dir: ${hydra:run.dir}/outputs
checkpoint_dir: ${hydra:run.dir}/checkpoints
```

## Common Patterns

### Conditional Configuration

```yaml
# Enable specific callbacks based on trainer
callbacks:
  - early_stopping:
      patience: 10
      monitor: val_loss
  - model_checkpoint:
      save_top_k: 3
      monitor: val_fmax
```

### Config Inheritance

```yaml
# dataset/cafa5_mfo.yaml
defaults:
  - cafa5  # Inherit from cafa5.yaml

# Override just aspect
aspect: MFO
```

### Structured Configs with _target_

```yaml
# Instantiate Python class
optimizer:
  _target_: torch.optim.AdamW
  lr: 1e-4
  weight_decay: 0.01
  betas: [0.9, 0.999]
```

## Accessing Config in Code

### Training Script

```python
import hydra
from omegaconf import DictConfig, OmegaConf

@hydra.main(config_path="conf", config_name="train", version_base="1.1")
def main(cfg: DictConfig):
    # Print full config
    print(OmegaConf.to_yaml(cfg))
    
    # Access values
    batch_size = cfg.dataset.batch_size
    learning_rate = cfg.optimizer.lr
    
    # Instantiate objects using _target_
    model = hydra.utils.instantiate(cfg.model)
    optimizer = hydra.utils.instantiate(cfg.optimizer, params=model.parameters())
    
    # Output directory
    from hydra.core.hydra_config import HydraConfig
    run_dir = HydraConfig.get().run.dir
    print(f"Outputs will be saved to: {run_dir}")

if __name__ == "__main__":
    main()
```

### CLI Overrides in Code

```python
# Launch programmatically with overrides
from hydra import compose, initialize

with initialize(config_path="conf"):
    cfg = compose(
        config_name="train",
        overrides=["dataset=cafa5", "model=esm", "trainer.max_epochs=10"]
    )
    # Use cfg...
```

## Best Practices

### ✅ DO

- **Use config groups** for related settings (dataset/, model/)
- **Reference other configs** with `${dataset.num_classes}`
- **Set sensible defaults** that work out-of-the-box
- **Document parameters** with comments in YAML
- **Use _target_** for Python classes that need instantiation

### ❌ DON'T

- **Don't hardcode paths** - use env variables or CLI overrides
- **Don't duplicate values** - use interpolation instead
- **Don't put secrets in configs** - use environment variables
- **Don't make configs too deep** - keep hierarchy simple

## Example Workflow

```bash
# 1. Quick test with small dataset
profuse train dataset=cafa5 trainer.limit_train_batches=10 trainer.max_epochs=1

# 2. Full training run
profuse train dataset=cafa5 model=esm trainer.max_epochs=50 exp_name=esm_cafa5_mfo

# 3. Hyperparameter sweep
profuse train -m \
    optimizer.lr=1e-4,5e-5,1e-5 \
    model.prediction_head.dropout=0.1,0.2,0.3 \
    dataset.aspect=MFO

# 4. Resume from checkpoint
profuse train ckpt_path=/path/to/checkpoint.ckpt

# 5. Override multiple params from command line
profuse train \
    dataset=cafa5 \
    dataset.aspect=BPO \
    dataset.batch_size=64 \
    model=esm \
    model.encoder.freeze=true \
    trainer.max_epochs=100 \
    optimizer.lr=1e-4 \
    exp_name=esm_frozen_bpo
```

## Debugging Config Issues

```bash
# Print resolved config without running
profuse train --cfg job

# Print all config groups available
profuse train --help

# Check for config errors
python -c "from hydra import compose, initialize; initialize(config_path='profuse/conf'); cfg = compose(config_name='train'); print(cfg)"
```

## Common Issues

### Issue: Config file not found
```
Error: Could not find 'dataset/my_dataset.yaml'
```
**Solution**: Ensure file exists at `profuse/conf/dataset/my_dataset.yaml`

### Issue: Missing _target_
```
Error: Missing _target_ in config
```
**Solution**: Add `_target_: path.to.YourClass` when config should instantiate a Python class

### Issue: Variable interpolation error
```
Error: Could not resolve ${dataset.num_classes}
```
**Solution**: Ensure referenced value exists and is set before being referenced

## Additional Resources

- [Hydra Documentation](https://hydra.cc/)
- [OmegaConf Documentation](https://omegaconf.readthedocs.io/)
- Profuse examples in `experiments/scripts/`
