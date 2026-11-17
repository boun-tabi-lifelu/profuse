# profuse Model Tests

Tests of the profuse model components.

## Test Structure

### Core Model Tests

- **`test_esm_encoder.py`**: Tests for ESM protein encoder
  - Model configuration validation
  - Download functionality with progress bar
  - Single and batch protein encoding
  - Multi-layer representation extraction
  - Error handling and edge cases

- **`test_protein_encoders.py`**: Tests for base protein encoder functionality
  - Base encoder initialization and inheritance
  - Input/output format validation
  - Batch processing
  - Error handling for invalid inputs

- **`test_pooling.py`**: Tests for pooling architectures
  - Mean pooling functionality
  - Max pooling functionality
  - Attention pooling functionality
  - Multi-layer embedding handling
  - Attention mask support

- **`test_prediction_heads.py`**: Tests for prediction heads
  - Function prediction head initialization
  - Forward pass validation
  - Different activation functions
  - Dropout and regularization
  - Configuration management

## Running Tests

### Using the Test Runner

```bash
# Run all model tests
python tests/run_model_tests.py

# Run specific test types
python tests/run_model_tests.py --test-type esm
python tests/run_model_tests.py --test-type encoders
python tests/run_model_tests.py --test-type pooling
python tests/run_model_tests.py --test-type prediction-heads

# Run with verbose output
python tests/run_model_tests.py --verbose

# Run with coverage report
python tests/run_model_tests.py --coverage

# Run specific test files
python tests/run_model_tests.py --test-files tests/test_esm_encoder.py
```

### Using pytest directly

```bash
# Run all tests
pytest tests/

# Run specific test file
pytest tests/test_esm_encoder.py

# Run with verbose output
pytest -v tests/

# Run with coverage
pytest --cov=profuse.models tests/
```

## Test Features

- Model downloads and network requests are mocked.
- Unit tests of single components, integration tests of the pipeline, error handling for invalid inputs and edge
  cases, and configuration tests over parameter combinations.
- Shape parametrizations: batch sizes (1, 2, 4, 8), sequence lengths (10, 50, 100, 200), embedding dimensions
  (64, 128, 256, 512).

## Test Categories

### Fast Tests (Default)
- Model initialization
- Configuration validation
- Input/output format checking
- Mock forward passes

### Slow Tests (Marked with `@pytest.mark.slow`)
- Real model loading (requires internet)
- Large model downloads
- GPU-intensive operations

To run only fast tests:
```bash
pytest tests/ -m "not slow"
```

To run only slow tests:
```bash
pytest tests/ -m "slow"
```

## Test Dependencies

The tests require the following packages:
- `pytest`
- `torch`
- `requests`
- `tqdm` (optional, for progress bars)

Install test dependencies:
```bash
pip install pytest torch requests tqdm
```

## Adding New Tests

Name a new test file `test_<component>.py`, mock external dependencies, test both success and failure cases, and mark
tests that load real models with `@pytest.mark.slow`. Add new test files to the test runner.

## Troubleshooting

- **Import errors**: add the project root to `PYTHONPATH`.
- **Memory and GPU**: the tests use small tensors and run on CPU.

Run tests with debug output (full tracebacks, print statements, mock call information):
```bash
pytest tests/ -v -s --tb=long
```
