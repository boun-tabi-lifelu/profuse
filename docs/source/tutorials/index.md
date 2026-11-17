# Tutorials

This section is organized by workflow stage and includes multiple ways to run each stage:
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

## Recommended learning order

1. [Dataset Creation](dataset_creation.md)
2. [Embedding Creation](embedding_creation.md)
3. [Split Creation](split_creation.md)
4. [Neural Model Training](neural_model_training.md)
5. [Training Alignment-Based Baselines](baseline_training.md)
6. [Evaluation](evaluation.md)
7. [Plotting](plotting.md)

## Current config layout

- Library defaults: `profuse/conf/`
- Experiment-specific configs: `experiments/configs/`
- Shared script runners: `experiments/scripts/`

Use this rule of thumb:
- Put reusable defaults in `profuse/conf`
- Put benchmark- or experiment-specific presets in `experiments/configs`

## Notes on approaches

- **CLI-first** is useful for quick execution and debugging.
- **Hydra config composition** is best for reproducibility and sweep-friendly experimentation.
- **Preset configs** (`*_preset.yaml`) provide simple model-selection shortcuts.
- **Builder APIs** (`build_deepgoplus`, `build_esm_mlp`, etc.) are useful when integrating directly into Python code.
