---
name: profuse-dev
description: >
  Use this skill when working on the profuse protein function annotation framework.
  Applies to tasks like: adding dataset loaders, modifying benchmark statistics,
  working with GO ontology propagation, refactoring CLI commands, extending the
  ProteinDatasetManager, training models with Hydra configs, adding baselines,
  implementing evaluation metrics, or any architectural changes to the profuse codebase.
---

# Profuse Development Skill

## Goal
Assist with development tasks in the profuse protein function annotation framework,
ensuring adherence to established architecture patterns and best practices.

## System Overview

**ProFuSE** is a comprehensive benchmarking library for protein function prediction using:
- **Sequences + Structures**: Multi-modal protein representations
- **GO Ontology**: Hierarchical Gene Ontology annotations
- **Hydra Configs**: Composable experiment configuration
- **PyTorch Lightning**: Scalable model training
- **CAFA Evaluation**: Standardized CAFA-compliant metrics

## Core Architecture Principles

### 1. Dataset Management
- **ALWAYS** use `ProteinDatasetManager` for dataset loading operations
- **Store splits in `dataset.metadata['splits']`**, NOT as a separate `dataset.splits` attribute
- Register loaders using `@register_loader` decorator in `profuse/data/io/__init__.py`
- Loader functions should return `ProteinDataset` with populated metadata

**Key Classes**:
- `ProteinDataset` - Main data structure (`profuse/data/dataset.py`)
- `ProteinDatasetManager` - Lifecycle management (`profuse/data/dataset_manager.py`)
- `ProteinDataModule` - PyTorch Lightning data module (`profuse/data/modules/datamodule.py`)

### 2. CLI Patterns
- CLI code should **delegate** to domain modules, NOT implement business logic
- Use `click` for all CLI commands with proper help text and examples
- Standard aspect order: `['MFO', 'BPO', 'CCO']`
- Standard split names: `['train', 'val', 'test']`

### 3. GO Ontology
- Use `GOOntology` class from `profuse.data.goontology`
- Check for bundled `go-basic.obo` file in benchmark directory first
- Propagation is handled by `ProteinDatasetManager` with `go_obo_path` parameter
- Aspect fixing and propagation are automatic when GO OBO path is provided

### 4. Hydra Configuration System
- **ALL training/inference uses Hydra configs** in `profuse/conf/`
- Config composition: `train.yaml` composes `model/`, `dataset/`, `trainer/`, etc.
- Override via CLI: `profuse train model=esm dataset=cafa5 trainer.max_epochs=10`
- Never hardcode hyperparameters - use configs

### 5. Model Architecture
- Base class: `BaseModel` in `profuse/models/base_model.py`
- Lightning wrapper: `BaseLightningModule` in `profuse/models/lightning_module.py`
- Components: Encoders → Fusion → Pooling → Prediction Heads
- Baselines: BLAST, DIAMOND, MMseqs2, DeepGOPlus in `profuse/models/baselines/`

### 6. Evaluation System
- **CAFA-compliant metrics**: Fmax, AUPR, AUC, Smin
- Use `Evaluator` class from `profuse/evaluation/evaluator.py`
- Metrics calculator: `profuse/evaluation/metrics_calculator.py`

## Design Patterns

### Delegation Pattern
CLI/training code delegates to domain modules:
- CLI → `stats_cache.py` for calculations
- CLI → `ProteinDatasetManager` for loading
- Training → `ProteinDataModule` for data
- Evaluation → `Evaluator` for metrics

### Configuration Pattern
- Use Hydra for all configuration
- Group configs by component (model, dataset, trainer)
- Support easy composition and overrides
- Never hardcode hyperparameters

### Registry Pattern
- Loaders registered via `@register_loader`
- Benchmarks registered in `BenchmarkRegistry`
- Models can use hub registry

## Constraints

- **NEVER** calculate heavy operations in CLI code
- **DO NOT** load datasets multiple times in the same command
- **DO NOT** modify `.benchmark_stats_cache.json` manually
- **FOLLOW** Hydra config patterns for training/inference
- **ENSURE** CAFA-compliance for evaluation metrics

## After Completing Work

When finishing a development task:
1. Run relevant tests: `pytest tests/test_<module>.py`
2. Check code style if you added Python code
3. Invoke the `git-commit-helper` skill to generate a commit message

## Documentation References

For detailed information, refer to the official documentation in `docs/source/`:

- **[Architectural Overview](../../../docs/source/architectural_overview.md)** - Complete system architecture, data schemas, model components, evaluation framework
- **[Quickstart Guide](../../../docs/source/quickstart.md)** - Getting started, installation, basic usage
- **[Contributing Guide](../../../docs/source/contributing.md)** - Development workflow, testing, code style

### Tutorials (`docs/source/tutorials/`)

- **Dataset Management**:
  - [Dataset Download](../../../docs/source/tutorials/dataset_download.md)
  - [Dataset Creation](../../../docs/source/tutorials/dataset_creation.md)
  - [Split Creation](../../../docs/source/tutorials/split_creation.md)
  - [CAFA5 Dataset Creation](../../../docs/source/tutorials/cafa5_dataset_creation.md)
  - [BlastKNN Dataset Creation](../../../docs/source/tutorials/blastknn_dataset_creation.md)

- **Model Training**:
  - [Baseline Training](../../../docs/source/tutorials/baseline_training.md)
  - [Neural Model Training](../../../docs/source/tutorials/neural_model_training.md)
  - [Ensemble Training](../../../docs/source/tutorials/ensemble_training.md)
  - [Adding New Models](../../../docs/source/tutorials/new_model.md)

- **Evaluation**:
  - [Evaluation Guide](../../../docs/source/tutorials/evaluation.md)

When working on specific tasks, consult these tutorials for detailed workflows and examples.
