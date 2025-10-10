# Contributing

We welcome contributions to **ProFuSE**! Whether you're fixing bugs, adding features, improving documentation, or reporting issues, your help is appreciated.

## Types of Contributions

-**Bug fixes**: Report or fix bugs
-**New features**: Add new loaders, models, or utilities
-**Documentation**: Improve docs, tutorials, or examples
-**Tests**: Add or improve test coverage
-**Code quality**: Refactor, optimize, or clean up code

1. Fork the repository  
2. Create a feature branch  
3. Make your changes  
4. Run the tests  
5. Submit a pull request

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

## Development Workflow
### Running Tests
```bash
# Run all tests
pytest tests/

# Run specific test categories
pytest tests/data/          # Data loading tests
pytest tests/models/        # Model tests
pytest tests/io/           # I/O tests
```

### Adding New Features

#### New Data Loaders
If adding a new benchmark/dataset loader:
1. Create loader in `profuse/data/io/`
2. Register with `@register_loader("name")`
3. Add comprehensive tests in `tests/io/test_io.py`
4. Update documentation

#### New Models
If adding a new model:
1. Create model in appropriate `profuse/models/` subdirectory
2. Follow existing patterns for configuration
3. Add unit tests
4. Add integration tests if applicable

### Testing Guidelines
- Write tests for all new functionality
- Ensure tests pass locally before submitting
- Add edge case testing
- Mock external dependencies (APIs, file downloads)
- Use descriptive test names

## Pull Request Process

### Before Submitting
- [ ] Tests pass locally
- [ ] Code follows style guidelines
- [ ] Documentation updated if needed

### PR Description
Please include:
- **Summary**: What does this PR do?
- **Motivation**: Why is this change needed?
- **Testing**: How was this tested?
- **Breaking changes**: Any backward compatibility issues?

### Example PR Template
```markdown
## Summary
Brief description of changes

## Changes
- Added new BlastKNN dataset loader
- Fixed bug in GOA annotation parsing
- Updated documentation

## Testing
- Added 15 new tests for BlastKNN loader
- All existing tests pass
- Tested with real BlastKNN data

## Breaking Changes
None / List any breaking changes
```

## Reporting Issues

When reporting bugs or requesting features:

### Bug Reports
- **Environment**: Python version, OS, ProFuSE version
- **Steps to reproduce**: Minimal example
- **Expected vs actual behavior**
- **Error messages**: Full traceback if applicable

### Feature Requests
- **Use case**: Why is this feature needed?
- **Proposed solution**: How should it work?
- **Alternatives**: Other approaches considered?

## Code of Conduct

- Be respectful and inclusive
- Focus on constructive feedback
- Help newcomers get started
- Acknowledge contributions of others

## Development Tips

### Useful Commands
```bash
# Build documentation locally
cd docs/
make html
open _build/html/index.html

# Run specific test file
pytest tests/data/test_downloaders.py -v

# Debug failing tests
pytest tests/data/test_downloaders.py::TestGOADownloader::test_parse_goa -v -s
```

## Questions?

- **Documentation**: Check the [docs](https://profuse.readthedocs.io/)
- **Issues**: Search [existing issues](https://github.com/boun-tabi-lifelu/profuse/issues)
- **Discussions**: Use [GitHub Discussions](https://github.com/boun-tabi-lifelu/profuse/discussions)

Thank you for contributing to ProFuSE! 🚀