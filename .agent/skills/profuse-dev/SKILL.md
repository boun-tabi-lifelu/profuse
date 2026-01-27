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

### 2. Statistics and Caching
- **Heavy calculations belong in `stats_cache.py`**, NOT inline in CLI code
- Use helper functions:
  - `compute_propagated_stats()` - for propagation statistics
  - `compute_split_stats_from_dataset()` - for split-level statistics
  - `format_aspect_distribution()` - for consistent aspect formatting
- Statistics are cached in `.benchmark_stats_cache.json`
- Extend `SplitStats` or `BenchmarkStats` dataclasses for new metrics

### 3. CLI Patterns
- CLI code should **delegate** to domain modules, NOT implement business logic
- Use `click` for all CLI commands with proper help text and examples
- Standard aspect order: `['MFO', 'BPO', 'CCO']`
- Display format: `"MFO: {proteins:,} proteins/{annotations:,} annots"`
- Keep CLI focused on user interaction and formatting

**Main CLI Commands**:
- `profuse benchmark [show|list|download]` - Benchmark management
- `profuse train` - Model training (uses Hydra config)
- `profuse baseline run` - Baseline methods (BLAST, DIAMOND, MMseqs2)
- `profuse embed` - Generate protein embeddings
- `profuse evaluate` - Run CAFA-compliant evaluation

### 4. GO Ontology
- Use `GOOntology` class from `profuse.data.goontology`
- Check for bundled `go-basic.obo` file in benchmark directory first
- Propagation is handled by `ProteinDatasetManager` with `go_obo_path` parameter
- Aspect fixing and propagation are automatic when GO OBO path is provided
- GO terms follow hierarchical DAG structure (use goatools internally)

### 5. Hydra Configuration System
- **ALL training/inference uses Hydra configs** in `profuse/conf/`
- Config composition: `train.yaml` composes `model/`, `dataset/`, `trainer/`, etc.
- Override via CLI: `profuse train model=esm dataset=cafa5 trainer.max_epochs=10`
- Access in code: `@hydra.main(config_path="conf", config_name="train")`
- Never hardcode hyperparameters - use configs

**Config Structure**:
```
prof use/conf/
├── train.yaml          # Main training config
├── baseline.yaml       # Baseline methods
├── dataset/            # Dataset configs (cafa5, pdb, etc.)
├── model/              # Model architectures
├── encoder/            # Protein encoders (ESM, etc.)
├── trainer/            # PyTorch Lightning trainer
├── callbacks/          # Training callbacks
├── optimizer/          # Optimizers (Adam, SGD, etc.)
└── scheduler/          # LR schedulers
```

### 6. Model Architecture
- Base class: `BaseModel` in `profuse/models/base_model.py`
- Lightning wrapper: `BaseLightningModule` in `profuse/models/lightning_module.py`
- Components:
  - **Encoders**: Sequence (ESM, ProtTrans) and structure encoders
  - **Fusion**: Multi-modal fusion strategies
  - **Pooling**: Sequence to protein-level pooling
  - **Prediction Heads**: GO term classification heads
  - **Baselines**: BLAST, DIAMOND, MMseqs2, DeepGOPlus

**Key Files**:
- `profuse/mo dels/encoders/` - ESM, structure encoders
- `profuse/models/fusion/` - Multi-modal fusion
- `profuse/models/baselines/` - Traditional baselines
- `profuse/models/prediction_heads/` - Classification heads

### 7. Evaluation System
- **CAFA-compliant metrics**: Fmax, AUPR, AUC, Smin
- Use `Evaluator` class from `profuse/evaluation/evaluator.py`
- Metrics calculator: `profuse/evaluation/metrics_calculator.py`
- Output records: `profuse/evaluation/records.py`
- Plotting utilities: `profuse/evaluation/plotting.py`

**Evaluation Workflow**:
1. Generate predictions (CSV format: protein_id, go_term, score)
2. Load ground truth annotations
3. Apply GO propagation to both predictions and ground truth
4. Calculate metrics per aspect (MFO, BPO, CCO)
5. Generate plots and reports

### 8. Testing
- Use `pytest` for all tests
- Fixtures in `tests/conftest.py` for common test data
- Test structure mirrors code structure:
  - `tests/data/` - Dataset and loader tests
  - `tests/models/` - Model tests
  - `tests/evaluation/` - Evaluation tests
  - `tests/test_cli.py` - CLI integration tests

**Testing Commands**:
```bash
pytest tests/                          # All tests
pytest tests/test_cli.py -v -k benchmark  # Specific tests
pytest --cov=profuse                   # With coverage
```

## Common Development Tasks

### Adding a New Dataset Loader

1. Create loader function in `profuse/data/io/__init__.py`
2. Use `@register_loader("format-name")` decorator
3. Return `ProteinDataset` with `metadata['splits']` properly populated
4. If it's a benchmark, register it in `profuse/data/benchmarks/builtin.py`

Example:
```python
@register_loader("my-format")
def _load_my_format(dataset_path: Path, **kwargs) -> ProteinDataset:
    # Load data
    dataset = ProteinDataset(records=records)
    
    # Populate splits metadata
    dataset.metadata['splits'] = {
        'train': train_protein_ids,
        'val': val_protein_ids,
        'test': test_protein_ids
    }
    
    return dataset
```

### Adding a New Model Architecture

1. Create model class inheriting from `BaseModel` in `profuse/models/`
2. Implement required methods: `forward()`, `get_config()`, `from_pretrained()`
3. Add Hydra config in `profuse/conf/model/your_model.yaml`
4. Register in model registry if using dynamic loading

### Adding a New Baseline

1. Implement in `profuse/models/baselines/`
2. Follow interface: `run(proteins, database) -> predictions`
3. Add config in `profuse/conf/baseline/`
4. Add CLI command in `profuse/cli.py` under `baseline` group

### Running Training with Hydra

```bash
# Basic training
profuse train model=esm dataset=cafa5

# With overrides
profuse train model=esm dataset=cafa5 trainer.max_epochs=10 dataset.aspect=MFO

# Multi-run sweep
profuse train -m model=esm dataset=cafa5,pdb optimizer.lr=1e-4,1e-5
```

### Adding Evaluation Metrics

1. Implement metric in `profuse/evaluation/metrics_calculator.py`
2. Add to `calculate_metrics()` method
3. Update `MetricsRecord` schema in `profuse/evaluation/records.py`
4. Add plotting function in `profuse/evaluation/plotting.py` if needed

## File Organization

```
profuse/
├── profuse/
│   ├── cli.py                      # CLI entry points (minimal logic)
│   ├── train.py                    # Training entry point (uses Hydra)
│   ├── baseline.py                 # Baseline methods entry point
│   ├── embed_protein.py            # Embedding generation
│   ├── ensemble.py                 # Ensemble methods
│   ├── data/
│   │   ├── dataset.py              # ProteinDataset class
│   │   ├── dataset_manager.py      # ProteinDatasetManager
│   │   ├── io/                     # Dataset loaders (@register_loader)
│   │   ├── goontology.py           # GO ontology handling
│   │   ├── modules/                # PyTorch Lightning data modules
│   │   └── benchmarks/
│   │       ├── builtin.py          # Benchmark registry
│   │       ├── downloader.py       # Dataset downloaders
│   │       └── stats_cache.py      # Statistics computation & caching
│   ├── models/
│   │   ├── base_model.py           # Base model class
│   │   ├── lightning_module.py     # Lightning wrapper
│   │   ├── encoders/               # Sequence/structure encoders
│   │   ├── fusion/                 # Multi-modal fusion
│   │   ├── baselines/              # BLAST, DIAMOND, MMseqs2
│   │   └── prediction_heads/       # Classification heads
│   ├── evaluation/
│   │   ├── evaluator.py            # Main evaluator
│   │   ├── metrics_calculator.py   # CAFA metrics
│   │   └── plotting.py             # Visualization
│   ├── features/                   # Feature extraction
│   └── conf/                       # Hydra configuration
├── tests/                          # Test suite
├── docs/                           # Sphinx documentation
└── experiments/scripts/            # Experiment scripts
```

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
- Models can use hub registry
- Benchmarks registered in `BenchmarkRegistry`

## Constraints

- **NEVER** calculate statistics inline in CLI code
- **ALWAYS** use `dataset.metadata['splits']`, not `dataset.splits`
- **DO NOT** load datasets multiple times in the same command
- **ALWAYS** use helper functions from `stats_cache.py` for formatting
- **DO NOT** modify `.benchmark_stats_cache.json` manually
- **FOLLOW** Hydra config patterns for training/inference
- **USE** PyTorch Lightning for all model training
- **ENSURE** CAFA-compliance for evaluation metrics

## After Completing Work

When finishing a development task:
1. Run relevant tests: `pytest tests/test_<module>.py`
2. Check code style if you added Python code
3. Invoke the `git-commit-helper` skill to generate a commit message
4. Ensure commit message references profuse-specific components
5. For architectural changes, prefer detailed commit messages

## Quick Reference

### Common Commands
```bash
# Benchmarks
profuse benchmark list
profuse benchmark show <name>
profuse benchmark download <name>

# Training
profuse train model=<model> dataset=<dataset>

# Baselines
profuse baseline run --method blast --database <db>

# Evaluation  
profuse evaluate <predictions> <ground_truth> --aspect MFO

# Testing
pytest tests/ -v
pytest tests/test_cli.py -k benchmark
```

### Key Environment Variables
- `PROFUSE_DATA_DIR` - Data directory (default: `./data`)
- `WANDB_API_KEY` - Weights & Biases logging
- `HF_TOKEN` - Hugging Face authentication

## References

See `references/` and `examples/` directories for:
- Architecture patterns
- Code examples
- Common workflows
- Testing patterns
