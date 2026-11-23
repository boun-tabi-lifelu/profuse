# Contributing

Contributions include bug fixes, new features (loaders, models, utilities), documentation, tests and refactoring.

## Getting Started
### 1. Fork and Clone
```bash
# Fork the repository on GitHub, then clone your fork
git clone https://github.com/YOUR_USERNAME/profuse
cd profuse
```

### 2. Development Setup
```bash
# Install development dependencies
pip install -e ".[dev]"
```

### 3. Create a Branch
```bash
# Create a new branch for your feature/fix
git checkout -b feature/your-feature-name
# or
git checkout -b fix/issue-description
```

### 4. Running Tests
```bash
# Run all tests
pytest tests/

# Run specific test categories
pytest tests/data/          # Data loading tests
pytest tests/models/        # Model tests
pytest tests/io/           # I/O tests
```


## Adding New Features
### New Data Loaders
If adding a new benchmark/dataset loader:
1. Create loader in `profuse/data/io/`
2. Register with `@register_loader("name")`
3. Add tests in `tests/io/test_io.py`
4. Update documentation

### New Models
If adding a new model:
1. Create model in appropriate `profuse/models/` subdirectory
2. Follow existing patterns for configuration
3. Add unit tests
4. Add integration tests if applicable

In tests, mock external dependencies (APIs, file downloads).

## Pull Requests

Before submitting, run the tests and update the documentation if needed. The pull request template
(`.github/pull_request_template.md`) asks for a summary, the changes and how they were tested; also list any breaking
changes.

## Reporting Issues

### Bug Reports
- **Environment**: Python version, OS, profuse version
- **Steps to reproduce**: Minimal example
- **Expected vs actual behavior**
- **Error messages**: Full traceback if applicable

### Feature Requests
- **Use case**: Why is this feature needed?
- **Proposed solution**: How should it work?
- **Alternatives**: Other approaches considered?

## Useful Commands
```bash
# Build documentation locally
cd docs/
make html
open _build/html/index.html

# Run specific test file
pytest tests/data/test_downloaders.py -v

# Debug failing tests
pytest tests/data/test_downloaders.py::TestGOADownloaderAdditionalMethods::test_parse_goa -v -s
```

## Questions

- **Documentation**: Check the [docs](https://boun-tabi-lifelu.github.io/profuse/)
- **Issues**: Search [existing issues](https://github.com/boun-tabi-lifelu/profuse/issues)
- **Discussions**: Use [GitHub Discussions](https://github.com/boun-tabi-lifelu/profuse/discussions)
