# Example: Statistics Refactoring Pattern

This example shows the correct pattern for moving inline calculations to `stats_cache.py`.

## ❌ Anti-Pattern: Inline Calculations in CLI

```python
# In profuse/cli.py
@click.command()
def benchmark_show(name: str):
    # BAD: Loading dataset and calculating inline
    manager = ProteinDatasetManager(name)
    manager.ensure_ready()
    dataset = manager.dataset
    
    # BAD: Inline calculation
    for split_name in ['train', 'val', 'test']:
        split_proteins = dataset.metadata['splits'][split_name]
        
        aspect_stats = {'MFO': {'proteins': set(), 'annotations': 0}}
        for uid in split_proteins:
            if uid in dataset.records:
                record = dataset.records[uid]
                for ann in record.go_annotations:
                    aspect_stats[ann.aspect]['annotations'] += 1
                    aspect_stats[ann.aspect]['proteins'].add(uid)
        
        # More inline calculations...
```

## ✅ Correct Pattern: Delegate to stats_cache.py

### Step 1: Add Helper Function to stats_cache.py

```python
# In profuse/data/benchmarks/stats_cache.py

def compute_split_stats_from_dataset(
    dataset, 
    splits_meta: Dict[str, set]
) -> Dict[str, SplitStats]:
    """Compute statistics for each split from dataset."""
    split_stats_dict = {}
    
    for split_name in ['train', 'val', 'test']:
        if split_name in splits_meta:
            split_protein_ids = splits_meta[split_name]
            
            aspect_stats = {
                'MFO': {'proteins': set(), 'annotations': 0},
                'BPO': {'proteins': set(), 'annotations': 0},
                'CCO': {'proteins': set(), 'annotations': 0}
            }
            
            for uid in split_protein_ids:
                if uid in dataset.records:
                    record = dataset.records[uid]
                    for ann in record.go_annotations:
                        aspect = ann.aspect
                        if aspect in aspect_stats:
                            aspect_stats[aspect]['annotations'] += 1
                            aspect_stats[aspect]['proteins'].add(uid)
            
            split_stats_dict[split_name] = SplitStats(
                name=split_name,
                protein_count=len(split_protein_ids),
                proteins_by_aspect={k: len(v['proteins']) for k, v in aspect_stats.items()},
                annotations_by_aspect={k: v['annotations'] for k, v in aspect_stats.items()}
            )
    
    return split_stats_dict
```

### Step 2: Use Helper in CLI

```python
# In profuse/cli.py
from profuse.data.benchmarks.stats_cache import (
    compute_split_stats_from_dataset,
    format_aspect_distribution
)

@click.command()
def benchmark_show(name: str):
    # Get cached stats (already includes split stats)
    stats = stats_cache.get(name)
    
    # Display pre-computed stats
    for split_name in ['train', 'val', 'test']:
        if split_name in stats.splits:
            split = stats.splits[split_name]
            click.echo(f"  {split_name.capitalize()}:")
            click.echo(f"    Proteins: {split.protein_count:,}")
            
            # Use helper for consistent formatting
            aspect_dist = format_aspect_distribution(
                split.proteins_by_aspect,
                split.annotations_by_aspect
            )
            if aspect_dist:
                click.echo(f"    By Aspect: {aspect_dist}")
```

## Key Benefits

1. **Modularity**: Logic is in the right module
2. **Caching**: Computations are cached, not repeated
3. **Testability**: Helper functions can be unit tested
4. **Reusability**: Other code can use the same helpers
5. **Maintainability**: Changes to calculation logic in one place

## When to Refactor

Refactor inline calculations to `stats_cache.py` when:
- Calculation is more than 5-10 lines
- Same calculation is used in multiple places
- Calculation involves complex data processing
- Results should be cached for performance
- Logic is domain-specific (not UI formatting)
