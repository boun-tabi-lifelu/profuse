# Ensemble Tests

This directory contains comprehensive tests for the ensemble functionality.

## Test Files

- `test_label_space.py` - Tests for label space policies (GlobalFixedLabelSpace, GlobalDynamicLabelSpace)
- `test_file_member.py` - Tests for FilePredictionEnsembleMember
- `test_combiners.py` - Tests for WeightedSumCombiner and other combiners
- `test_ensemble_integration.py` - End-to-end integration tests

## Test Coverage

### Label Space Tests
- Label indexing determinism
- Round-trip conversions (triples → tensor → triples)
- Unknown label policies (error, warn, drop)
- Batching correctness

### File Member Tests
- Column name validation (go_term_id required)
- CSV/TSV file loading
- Prediction filtering by protein ID
- Score type conversion

### Combiner Tests
- Weighted sum correctness
- Shape and dtype preservation
- NaN safety
- Weight normalization

### Integration Tests
- File-based baseline ensemble (file members only)
- Label space alignment validation
- End-to-end prediction flow
