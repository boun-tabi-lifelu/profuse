# Example: Adding a New Baseline Method

This example shows how to add a new baseline method (e.g., Foldseek-based similarity search) to profuse.

## Overview

Baselines in profuse are sequence or structure similarity-based methods that predict protein function by transferring annotations from similar proteins.

## Step-by-Step Guide

### 1. Implement the Baseline Class

Create a new file in `profuse/models/baselines/`:

```python
# profuse/models/baselines/foldseek.py

import subprocess
from pathlib import Path
from typing import Dict, List
import pandas as pd

class FoldseekBaseline:
    """Foldseek-based protein function prediction."""
    
    def __init__(self, database_path: Path, foldseek_bin: str = "foldseek"):
        """
        Args:
            database_path: Path to Foldseek database
            foldseek_bin: Path to foldseek executable
        """
        self.database_path = Path(database_path)
        self.foldseek_bin = foldseek_bin
        
    def run(self, query_proteins: Dict[str, str], 
            output_path: Path, 
            evalue: float = 0.001) -> pd.DataFrame:
        """
        Run Foldseek search and generate predictions.
        
        Args:
            query_proteins: Dict of {protein_id: structure_path}
            output_path: Where to save results
            evalue: E-value threshold
            
        Returns:
            DataFrame with columns: protein_id, go_term, score
        """
        # Create query database
        query_db = output_path / "query_db"
        self._create_database(query_proteins, query_db)
        
        # Run search
        results_path = output_path / "results.tsv"
        cmd = [
            self.foldseek_bin, "search",
            str(query_db), str(self.database_path),
            str(results_path), "tmp",
            "-e", str(evalue),
            "--format-output", "query,target,evalue,bits"
        ]
        subprocess.run(cmd, check=True)
        
        # Parse results and transfer annotations
        predictions = self._transfer_annotations(results_path)
        return predictions
    
    def _create_database(self, proteins: Dict, db_path: Path):
        """Create Foldseek database from protein structures."""
        # Implementation details...
        pass
    
    def _transfer_annotations(self, results_path: Path) -> pd.DataFrame:
        """Transfer GO annotations from hits to queries."""
        # Implementation details...
        pass
```

### 2. Add Hydra Configuration

Create `profuse/conf/baseline/foldseek.yaml`:

```yaml
_target_: profuse.models.baselines.foldseek.FoldseekBaseline

# Foldseek-specific settings
database_path: ${env:FOLDSEEK_DB_PATH, "data/foldseek_db"}
foldseek_bin: "foldseek"
evalue: 0.001
max_hits: 100

# Output settings
output_dir: "outputs/baseline/foldseek"
```

### 3. Register in CLI

Add to `profuse/baseline.py`:

```python
from profuse.models.baselines.foldseek import FoldseekBaseline

@click.command()
@click.option("--method", type=click.Choice(["blast", "diamond", "mmseqs2", "foldseek"]))
@click.option("--database", required=True, help="Path to database")
@click.option("--queries", required=True, help="Path to query proteins")
@click.option("--output", default="predictions.csv")
def run_baseline(method, database, queries, output):
    """Run baseline method for protein function prediction."""
    
    if method == "foldseek":
        baseline = FoldseekBaseline(database_path=database)
        queries_dict = load_query_structures(queries)  # Load PDB files
        predictions = baseline.run(queries_dict, Path(output).parent)
        predictions.to_csv(output, index=False)
        click.echo(f"Predictions saved to {output}")
```

### 4. Add Tests

Create `tests/models/test_foldseek.py`:

```python
import pytest
from pathlib import Path
from profuse.models.baselines.foldseek import FoldseekBaseline

def test_foldseek_initialization(tmp_path):
    """Test Foldseek baseline initialization."""
    db_path = tmp_path / "db"
    db_path.mkdir()
    
    baseline = FoldseekBaseline(database_path=db_path)
    assert baseline.database_path == db_path
    assert baseline.foldseek_bin == "foldseek"

@pytest.mark.integration
def test_foldseek_search(tmp_path, sample_structures):
    """Integration test for Foldseek search."""
    # Requires actual Foldseek installation
    baseline = FoldseekBaseline(database_path="data/test_db")
    predictions = baseline.run(sample_structures, tmp_path)
    
    assert isinstance(predictions, pd.DataFrame)
    assert all(col in predictions.columns for col in ["protein_id", "go_term", "score"])
```

### 5. Run Your Baseline

```bash
# Via Hydra config
profuse baseline run baseline=foldseek \
    baseline.database_path=/path/to/db \
    queries=/path/to/proteins.pdb

# Via CLI
profuse baseline run --method foldseek \
    --database /path/to/db \
    --queries /path/to/proteins.pdb \
    --output predictions.csv
```

## Key Points

1. **Follow existing patterns**: Look at BLAST/DIAMOND implementations
2. **Use Hydra configs**: All parameters should be configurable
3. **Proper error handling**: Check for missing dependencies, invalid inputs
4. **Add integration tests**: Mark with `@pytest.mark.integration` if requires external tools
5. **Document dependencies**: Add to README if requires external tool installation

## Common Pitfalls

❌ **Don't hardcode paths or parameters**
```python
# Bad
database_path = "/home/user/database"
```

✅ **Use configs and environment variables**
```python
# Good
database_path = Path(os.getenv("FOLDSEEK_DB", "data/db"))
```

❌ **Don't mix data loading with prediction logic**
```python
# Bad - loading data inside baseline
def run(self, query_file):
    queries = pd.read_csv(query_file)  # Loading here
    return self.predict(queries)
```

✅ **Separate concerns**
```python
# Good - accept already-loaded data
def run(self, queries: Dict[str, str]):
    return self.predict(queries)
```
