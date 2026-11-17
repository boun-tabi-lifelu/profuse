# Tutorials

The tutorials follow the workflow stages. Each stage can be run in several ways:
- CLI commands
- Hydra config composition
- Preset configs from `experiments/configs/`
- Python API snippets (including `build_*` preset-style builders)

```{toctree}
:maxdepth: 1

dataset_download
embedding_creation
dataset_creation
split_creation
blastknn_dataset_creation
cafa5_dataset_creation
cafa6_dataset_creation
baseline_training
neural_model_training
ensemble_training
homology_combinations
new_model
evaluation
plotting
```

## Suggested order

1. [Dataset Creation](dataset_creation.md)
2. [Embedding Creation](embedding_creation.md)
3. [Split Creation](split_creation.md)
4. [Neural Model Training](neural_model_training.md)
5. [Training Alignment-Based Baselines](baseline_training.md)
6. [Evaluation](evaluation.md)
7. [Plotting](plotting.md)

## Config layout

- Library defaults: `profuse/conf/`
- Experiment-specific configs: `experiments/configs/`
- Shared script runners: `experiments/scripts/`

Reusable defaults belong in `profuse/conf`; benchmark- or experiment-specific presets belong in `experiments/configs`.

## Approaches

- **CLI**: direct execution and debugging.
- **Hydra config composition**: reproducible runs and sweeps.
- **Preset configs** (`*_preset.yaml`): model selection with a reduced set of parameters.
- **Builder APIs** (`build_protein_cnn`, `build_embedding_mlp`, etc.): model construction in Python code.
