# profuse Model Tests

This directory contains comprehensive tests for the profuse model components.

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
  - Batch processing capabilities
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

### Mocking and Isolation
- Tests use extensive mocking to avoid downloading large models
- Network requests are mocked to ensure fast test execution
- GPU dependencies are handled gracefully

### Comprehensive Coverage
- **Unit tests**: Individual component functionality
- **Integration tests**: End-to-end pipeline testing
- **Error handling**: Invalid inputs and edge cases
- **Configuration tests**: Different parameter combinations

### Performance Testing
- Tests with different batch sizes (1, 2, 4, 8)
- Tests with different sequence lengths (10, 50, 100, 200)
- Tests with different embedding dimensions (64, 128, 256, 512)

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

When adding new model components, follow these guidelines:

1. **Create a new test file** following the naming convention `test_<component>.py`
2. **Use descriptive test names** that explain what is being tested
3. **Mock external dependencies** to ensure fast execution
4. **Test both success and failure cases**
5. **Add integration tests** for end-to-end functionality
6. **Update the test runner** to include new test files

### Example Test Structure

```python
class TestNewComponent:
    """Test new component functionality."""
    
    def test_initialization(self):
        """Test component initialization."""
        pass
    
    def test_forward_pass(self):
        """Test forward pass functionality."""
        pass
    
    def test_error_handling(self):
        """Test error handling."""
        pass
    
    @pytest.mark.slow
    def test_real_data(self):
        """Test with real data (slow)."""
        pass
```

## Continuous Integration

These tests are designed to run in CI/CD pipelines:

- **Fast execution**: Most tests complete in seconds
- **No external dependencies**: Mocked network requests
- **Comprehensive coverage**: Tests all major functionality
- **Clear error messages**: Descriptive failure information

## Coverage Goals

- **Unit tests**: >90% line coverage
- **Integration tests**: All major workflows
- **Error handling**: All exception paths
- **Configuration**: All parameter combinations

## Troubleshooting

### Common Issues

1. **Import errors**: Ensure the project root is in `PYTHONPATH`
2. **Mock failures**: Check that external dependencies are properly mocked
3. **Memory issues**: Tests use small tensors to avoid memory problems
4. **GPU issues**: Tests are designed to run on CPU

### Debug Mode

Run tests with debug output:
```bash
pytest tests/ -v -s --tb=long
```

This will show:
- Detailed error traces
- Print statements
- Mock call information 