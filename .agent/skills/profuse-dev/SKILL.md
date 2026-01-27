---
name: profuse-dev
description: >
  Use this skill when working on the profuse protein function annotation framework.
  Applies to tasks like: adding dataset loaders, modifying benchmark statistics,
  working with GO ontology propagation, refactoring CLI commands, extending the
  ProteinDatasetManager, or any architectural changes to the profuse codebase.
---

# Profuse Development Skill

## Goal
Assist with development tasks in the profuse protein function annotation framework,
ensuring adherence to established architecture patterns and best practices.

## Core Architecture Principles

### 1. Dataset Management
- **ALWAYS** use `ProteinDatasetManager` for dataset loading operations
- **Store splits in `dataset.metadata['splits']`**, NOT as a separate `dataset.splits` attribute
- Register loaders using `@register_loader` decorator in `profuse/data/io/__init__.py`
- Loader functions should return `ProteinDataset` with populated metadata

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
- Use `click` for all CLI commands
- Standard aspect order: `['MFO', 'BPO', 'CCO']`
- Display format: `"MFO: {proteins:,} proteins/{annotations:,} annots"`
- Keep CLI focused on user interaction and formatting

### 4. GO Ontology
- Use `GOOntology` class from `profuse.data.goontology`
- Check for bundled `go-basic.obo` file in benchmark directory first
- Propagation is handled by `ProteinDatasetManager` with `go_obo_path` parameter
- Aspect fixing and propagation are automatic when GO OBO path is provided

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

### Refactoring CLI Code

**Anti-pattern (DO NOT DO THIS):**
```python
# CLI code with inline calculations
for uid in split_proteins:
    if uid in dataset.records:
        # Complex calculation logic
        ...
```

**Correct pattern:**
```python
# Delegate to stats_cache module
from profuse.data.benchmarks.stats_cache import compute_split_stats_from_dataset

prop_stats = compute_propagated_stats(dataset)
aspect_dist = format_aspect_distribution(
    split.proteins_by_aspect,
    split.annotations_by_aspect
)
```

### Extending Statistics

1. Add field to `SplitStats` or `BenchmarkStats` dataclass in `stats_cache.py`
2. Update `_compute_split_stats()` to calculate the new metric
3. CLI should retrieve and display using pre-computed stats
4. Use helper functions for consistent formatting

## File Organization

```
profuse/
├── profuse/
│   ├── cli.py                      # CLI entry points (minimal logic)
│   ├── data/
│   │   ├── dataset.py              # ProteinDataset class
│   │   ├── dataset_manager.py     # ProteinDatasetManager
│   │   ├── io/__init__.py          # Dataset loaders (@register_loader)
│   │   ├── goontology.py           # GO ontology handling
│   │   └── benchmarks/
│   │       ├── builtin.py          # Benchmark registry
│   │       └── stats_cache.py      # Statistics computation & caching
```

## Constraints

- **NEVER** calculate statistics inline in CLI code
- **ALWAYS** use `dataset.metadata['splits']`, not `dataset.splits`
- **DO NOT** load datasets multiple times in the same command
- **ALWAYS** use helper functions from `stats_cache.py` for formatting
- **DO NOT** modify `.benchmark_stats_cache.json` manually
- **FOLLOW** the single responsibility principle - each module has one job

## After Completing Work

When finishing a development task:
1. Invoke the `git-commit-helper` skill to generate a commit message
2. Ensure commit message references profuse-specific components:
   - Module names: `stats_cache`, `dataset_manager`, `cli`, `io`
   - Key classes: `ProteinDataset`, `BenchmarkStats`, `SplitStats`, `ProteinDatasetManager`
3. For architectural changes, prefer detailed commit messages with:
   - What changed
   - Why it changed
   - Key design decisions

## References

See the `references/` and `examples/` directories for:
- Architecture patterns
- Code examples
- Common workflows
