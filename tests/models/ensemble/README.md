# Ensemble Tests

This directory contains comprehensive tests for the ensemble functionality.

## Test Files

- `test_label_space.py` - Tests for label space policies (GlobalFixedLabelSpace, BatchLocalLabelSpace)
- `test_file_member.py` - Tests for FilePredictionEnsembleMember
- `test_members.py` - Tests for neural and baseline ensemble member adapters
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

### Member Adapter Tests
- Neural label-map orientation handling
- Neural probability conversion and dimension validation
- Baseline score and rank-score prediction paths
- Baseline batch shape validation

### Combiner Tests
- Weighted sum correctness
- Shape and dtype preservation
- NaN safety
- Weight normalization; a missing score counts as 0
- Alpha (scalar and per-aspect) and primary-fallback weight resolvers
- Meta-learner fit and prediction protocols

### Integration Tests
- File-based baseline ensemble (file members only)
- Label space alignment validation
- End-to-end prediction flow, without label-space padding
- DeepGOPlus combination and its config
