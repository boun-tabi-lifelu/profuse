# Testing Patterns and Best Practices

## Overview

Profuse uses `pytest` for testing. Tests are organized to mirror the source code structure and use fixtures for common test data.

## Test Structure

```
tests/
├── conftest.py              # Shared fixtures
├── test_cli.py              # CLI integration tests
├── data/                    # Data module tests
│   ├── test_dataset.py
│   ├── test_dataset_manager.py
│   └── test_goontology.py
├── models/                  # Model tests
│   ├── test_base_model.py
│   └── test_encoders.py
├── evaluation/              # Evaluation tests
│   ├── test_evaluator.py
│   └── test_metrics.py
└── test_data/               # Static test data files
    ├── sample_uniprot.dat
    ├── sample_go_annotations.csv
    └── sample_go_terms.obo
```

## Using Fixtures

### Common Fixtures (from conftest.py)

```python
# Test with temporary GO annotation file
def test_load_annotations(sample_go_annotations_file):
    annotations = pd.read_csv(sample_go_annotations_file)
    assert len(annotations) > 0
    assert 'term' in annotations.columns

# Test with GO ontology
def test_propagation(sample_obo_file):
    ontology = GOOntology(sample_obo_file)
    assert ontology.num_terms() > 0
```

### Creating Custom Fixtures

```python
# In test file or conftest.py
@pytest.fixture
def sample_protein_dataset(tmp_path):
    """Create a small ProteinDataset for testing."""
    records = {
        'P12345': ProteinRecord(
            uid='P12345',
            sequence='MKFLKL',
            go_annotations=[GOAnnotation(term_id='GO:0008150', aspect='BPO')]
        )
    }
    dataset = ProteinDataset(records=records)
    dataset.metadata['splits'] = {
        'train': {'P12345'},
        'test': set()
    }
    return dataset
```

## Test Categories

### Unit Tests

Test individual functions/classes in isolation:

```python
def test_protein_record_creation():
    """Test creating a ProteinRecord."""
    record = ProteinRecord(
        uid='P12345',
        sequence='MKFLKL'
    )
    assert record.uid == 'P12345'
    assert len(record.sequence) == 6
    assert record.go_annotations == []

def test_dataset_filter_by_aspect(sample_protein_dataset):
    """Test filtering dataset by GO aspect."""
    filtered = sample_protein_dataset.filter_by_aspect('BPO')
    assert len(filtered.records) == 1
```

### Integration Tests

Test interactions between components:

```python
@pytest.mark.integration
def test_dataset_manager_load_with_propagation(tmp_path):
    """Test loading dataset with GO propagation."""
    mgr = ProteinDatasetManager('cafa5', propagate=True)
    mgr.ensure_ready()
    
    dataset = mgr.dataset
    assert len(dataset.records) > 0
    assert dataset.metadata.get('propagated') is True
```

### CLI Tests

Test command-line interface:

```python
from click.testing import CliRunner

def test_benchmark_show_command():
    """Test 'profuse benchmark show' command."""
    runner = CliRunner()
    result = runner.invoke(cli, ['benchmark', 'show', 'cafa5'])
    
    assert result.exit_code == 0
    assert 'Total Proteins:' in result.output
    assert 'MFO' in result.output
```

## Common Patterns

### Testing with Temporary Files

```python
def test_save_predictions(tmp_path):
    """Test saving predictions to CSV."""
    predictions = pd.DataFrame({
        'protein_id': ['P12345'],
        'go_term': ['GO:0008150'],
        'score': [0.95]
    })
    
    output_file = tmp_path / "predictions.csv"
    predictions.to_csv(output_file, index=False)
    
    assert output_file.exists()
    loaded = pd.read_csv(output_file)
    assert len(loaded) == 1
```

### Parametrized Tests

```python
@pytest.mark.parametrize("aspect,expected_count", [
    ('MFO', 10),
    ('BPO', 25),
    ('CCO', 15),
])
def test_filter_by_aspect_counts(sample_dataset, aspect, expected_count):
    """Test annotation counts per aspect."""
    filtered = sample_dataset.filter_by_aspect(aspect)
    assert len(filtered.records) == expected_count
```

### Mocking External Dependencies

```python
from unittest.mock import Mock, patch

def test_download_with_mock():
    """Test download without actually downloading."""
    with patch('profuse.data.downloaders.requests.get') as mock_get:
        mock_get.return_value.status_code = 200
        mock_get.return_value.content = b"test data"
        
        downloader = DatasetDownloader()
        data = downloader.download("http://example.com/data.zip")
        
        assert data == b"test data"
        mock_get.assert_called_once()
```

### Testing Exceptions

```python
def test_invalid_aspect_raises_error():
    """Test that invalid aspect raises ValueError."""
    with pytest.raises(ValueError, match="Invalid aspect"):
        dataset = ProteinDataset()
        dataset.filter_by_aspect('INVALID')
```

## Running Tests

### Basic Commands

```bash
# Run all tests
pytest tests/

# Run specific test file
pytest tests/test_cli.py

# Run specific test
pytest tests/test_cli.py::test_benchmark_show_command

# Run tests matching pattern
pytest -k "benchmark"

# Verbose output
pytest -v

# With coverage
pytest --cov=profuse

# Stop on first failure
pytest -x
```

### Test Markers

```bash
# Run only integration tests
pytest -m integration

# Skip integration tests
pytest -m "not integration"

# Run slow tests
pytest -m slow
```

### Debugging Tests

```bash
# Print output (disable capture)
pytest -s

# Start debugger on failure
pytest --pdb

# Show local variables on failure
pytest -l
```

## Best Practices

### ✅ DO

- **Use descriptive test names**: `test_dataset_filters_by_aspect_correctly`
- **One assertion per test** (when possible)
- **Use fixtures** for common setup
- **Test edge cases**: empty inputs, None values, invalid data
- **Mark slow/integration tests**: `@pytest.mark.integration`
- **Use tmp_path** for file operations
- **Clean up resources** (pytest handles tmp_path automatically)

### ❌ DON'T

- **Don't test implementation details** - test behavior
- **Don't use real external services** - use mocks
- **Don't share state between tests** - each test should be independent
- **Don't ignore test failures**
- **Don't test library code** - test your own code

## Example: Complete Test Module

```python
"""Tests for ProteinDataset class."""

import pytest
from profuse.data.dataset import ProteinDataset, ProteinRecord
from profuse.data.goontology import GOAnnotation

@pytest.fixture
def sample_records():
    """Create sample protein records."""
    return {
        'P1': ProteinRecord(
            uid='P1',
            sequence='MKFLKL',
            go_annotations=[GOAnnotation('GO:0001', 'MFO')]
        ),
        'P2': ProteinRecord(
            uid='P2',
            sequence='ARNDCQ',
            go_annotations=[GOAnnotation('GO:0002', 'BPO')]
        ),
    }

@pytest.fixture
def sample_dataset(sample_records):
    """Create sample dataset."""
    dataset = ProteinDataset(records=sample_records)
    dataset.metadata['splits'] = {
        'train': {'P1'},
        'test': {'P2'}
    }
    return dataset

class TestProteinDataset:
    """Test suite for ProteinDataset."""
    
    def test_initialization(self, sample_records):
        """Test dataset initialization."""
        dataset = ProteinDataset(records=sample_records)
        assert len(dataset.records) == 2
        assert 'P1' in dataset.records
    
    def test_filter_by_aspect(self, sample_dataset):
        """Test filtering by GO aspect."""
        filtered = sample_dataset.filter_by_aspect('MFO')
        assert len(filtered.records) == 1
        assert 'P1' in filtered.records
    
    def test_dataset_addition(self, sample_dataset):
        """Test merging datasets with + operator."""
        new_record = {'P3': ProteinRecord(uid='P3', sequence='GATTACA')}
        new_dataset = ProteinDataset(records=new_record)
        
        merged = sample_dataset + new_dataset
        assert len(merged.records) == 3
        
    @pytest.mark.parametrize("aspect", ['MFO', 'BPO', 'CCO'])
    def test_valid_aspects(self, sample_dataset, aspect):
        """Test filtering with each valid aspect."""
        filtered = sample_dataset.filter_by_aspect(aspect)
        assert isinstance(filtered, ProteinDataset)
```

## Continuous Integration

Tests run automatically on GitHub Actions:

```yaml
# .github/workflows/tests.yml
name: Tests
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      - name: Set up Python
        uses: actions/setup-python@v2
        with:
          python-version: 3.10
      - name: Install dependencies
        run: pip install -e .[dev]
      - name: Run tests
        run: pytest tests/ --cov=profuse
```

## Coverage Reports

```bash
# Generate coverage report
pytest --cov=profuse --cov-report=html

# View HTML report
open htmlcov/index.html

# Coverage for specific module
pytest --cov=profuse.data tests/data/
```
