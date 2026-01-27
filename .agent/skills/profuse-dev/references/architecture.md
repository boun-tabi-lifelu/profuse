# Profuse Architecture Reference

## Core Components

### ProteinDataset (`profuse/data/dataset.py`)
Main data structure for protein records with annotations.

**Key attributes:**
- `records: Dict[str, ProteinRecord]` - Protein data indexed by UID
- `metadata: Dict` - General metadata (includes `splits`, `aspect`, etc.)

**Important methods:**
- `__add__()` - Merges datasets, preserves metadata
- `filter_by_aspect()` - Filters to specific GO aspect
- `transform_labels()` - Converts GO terms to label IDs

### ProteinDatasetManager (`profuse/data/dataset_manager.py`)
Manages dataset lifecycle: download, load, filter, transform.

**Key methods:**
- `ensure_ready()` - Downloads if needed, loads dataset
- `_load()` - Main loading logic, handles propagation
- Uses benchmark specs or format-based loaders

### Statistics System (`profuse/data/benchmarks/stats_cache.py`)

**Dataclasses:**
- `BenchmarkStats` - Overall benchmark statistics
- `SplitStats` - Per-split statistics with aspect breakdowns
- `PropagatedStats` - Statistics after GO propagation

**Helper Functions:**
- `compute_propagated_stats(dataset)` - Computes all propagation stats
- `compute_split_stats_from_dataset(dataset, splits_meta)` - Split-level stats
- `format_aspect_distribution(proteins_by_aspect, annotations_by_aspect)` - Formatting

## Data Flow

### Loading with Splits
```
Loader Function (@register_loader)
    ↓
Returns ProteinDataset with metadata['splits']
    ↓
ProteinDatasetManager stores in self.dataset
    ↓
CLI or stats_cache accesses via manager.dataset
```

### Statistics Computation
```
User runs: profuse benchmark show <name>
    ↓
Check cache in .benchmark_stats_cache.json
    ↓
If miss: compute_benchmark_stats()
    ↓
Use ProteinDatasetManager to load
    ↓
Compute SplitStats for each split
    ↓
Cache and return BenchmarkStats
```

### GO Propagation
```
ProteinDatasetManager._load()
    ↓
If go_obo_path provided:
    Load GOOntology
    ↓
    Fix annotation aspects
    ↓
    Propagate annotations up the DAG
    ↓
    Update dataset.records
```

## Design Patterns

### Delegation Pattern
CLI code delegates to domain modules:
- CLI → `stats_cache.py` for calculations
- CLI → `ProteinDatasetManager` for loading
- CLI → Helper functions for formatting

### Metadata Storage
Store dataset-level metadata in `dataset.metadata`:
- `splits`: Dict mapping split names to protein ID sets
- `aspect`: GO aspect filter applied
- `propagated`: Whether GO propagation was performed

### Caching Strategy
- Cache expensive computations in `.benchmark_stats_cache.json`
- Cache includes timestamp and dataset format
- Invalidate on dataset changes or new computation

## Module Responsibilities

| Module | Responsibility |
|--------|---------------|
| `cli.py` | User interaction, display formatting |
| `dataset.py` | Data structure, basic operations |
| `dataset_manager.py` | Dataset lifecycle management |
| `io/__init__.py` | Format-specific loaders |
| `stats_cache.py` | Statistics computation & caching |
| `goontology.py` | GO DAG operations |
| `benchmarks/builtin.py` | Benchmark registry |
