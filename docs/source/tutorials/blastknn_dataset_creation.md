# Generating BlastKNN-style Datasets with ProFuSE

This tutorial demonstrates how to recreate the BlastKNN benchmark dataset using only ProFuSE's integrated pipeline. Instead of downloading the pre-existing BlastKNN dataset, you'll learn to generate your own temporal benchmark with the same methodology - creating datasets from different time points and generating temporal splits. This approach gives you full control over time periods, evidence codes, and filtering criteria while maintaining the BlastKNN evaluation framework.

## Overview

The BlastKNN benchmark is a widely-used temporal evaluation dataset that tests how well protein function prediction models generalize to future annotations. Rather than using the pre-built BlastKNN dataset (available via `profuse download-dataset --blast-knn`), this tutorial shows you how to create your own BlastKNN-style benchmark from scratch using ProFuSE's pipeline.

**What is BlastKNN methodology?**
- Train models on older protein annotations (time point t0)
- Test on proteins that gained new annotations later (time point t1)  
- Evaluate temporal generalization performance

**Why create your own instead of using the existing BlastKNN?**
- **Custom time periods**: Choose your own temporal gaps
- **Updated annotations**: Use more recent GOA releases
- **Flexible filtering**: Apply different evidence codes or taxonomic filters
- **Reproducible workflow**: Generate datasets with full provenance tracking

This ProFuSE-only approach gives you complete control while maintaining the proven BlastKNN evaluation methodology.

## Complete Pipeline Workflow

### Step 1: Download Required Data

First, download the necessary GO annotation data for both time points:

```bash
# Download GOA data for the earlier time point (t0)
profuse download-dataset \
  --goa-version 2022-11-17

# Download GOA data for the later time point (t1)  
profuse download-dataset \
  --goa-version 2023-07-12
```

**Why these versions?**
- `2022-11-17`: Represents the training time point with established annotations
- `2023-07-12`: Represents the test time point with newer annotations
- This ~8-month gap provides sufficient temporal separation for meaningful evaluation

### Step 2: Create Temporal Datasets

Create datasets for both time points using the same filtering criteria to ensure consistency:

#### Time Point 0 (Training Era)
```bash
profuse create-dataset \
  --name exp_seq_t0 \
  --goa-version 2022-11-17 \
  --evidence-codes EXP,IDA,IPI,IMP,IGI,IEP,TAS,IC,HTP,HDA,HMP,HGI,HEP 
```

#### Time Point 1 (Test Era)
```bash
profuse create-dataset \
  --name exp_seq_t1 \
  --goa-version 2023-07-12 \
  --evidence-codes EXP,IDA,IPI,IMP,IGI,IEP,TAS,IC,HTP,HDA,HMP,HGI,HEP
```

**Evidence Code Explanation:**
- **Experimental**: `EXP,IDA,IPI,IMP,IGI,IEP` - Direct experimental evidence
- **Author Statement**: `TAS` - Traceable author statement
- **Computational**: `IC` - Inferred by curator
- **High-Throughput**: `HTP,HDA,HMP,HGI,HEP` - Large-scale experimental data

### Step 3: Create Temporal Split

Generate train/validation/test splits using temporal information:

```bash
profuse create-split temporal \
  --dataset exp_seq_t0 \
  --dataset-2 exp_seq_t1
```

## Understanding the Temporal Split

The temporal split creates three distinct subsets:

### Training Set
- **Source**: Proteins from t0 dataset only
- **Purpose**: Model training on historical annotations
- **Characteristics**: Well-established functional annotations

### Validation Set  
- **Source**: Subset of proteins from t0 dataset
- **Purpose**: Hyperparameter tuning and model selection
- **Characteristics**: Same temporal context as training

### Test Set
- **Source**: Proteins that gained new annotations between t0 and t1
- **Purpose**: Evaluate generalization to future annotations  
- **Characteristics**: Recently discovered functions

## Expected Output Structure

After completing the pipeline, your directory structure will look like:

```
data/
├── raw/
│   ├── goa/
│   │   ├── release_2022-11-17/
│   │   └── release_2023-07-12/
├── benchmarks/
│   ├── exp_seq_t0/
│   │   ├── dataset.json
│   │   ├── metadata.json
│   │   └── statistics.txt
│   ├── exp_seq_t1/
│   │   ├── dataset.json
│   │   ├── metadata.json
│   │   └── statistics.txt
│   └── exp_seq_t0/
│       └── temporal_split/
│           ├── train.json
│           ├── validation.json
│           ├── test.json
│           └── split_metadata.json
```

## Quality Control and Validation

### Check Dataset Statistics

Examine the created datasets to ensure quality:

```bash
# Check t0 dataset statistics
cat data/benchmarks/exp_seq_t0/statistics.txt

# Check t1 dataset statistics  
cat data/benchmarks/exp_seq_t1/statistics.txt
```

### Validate Temporal Split

Verify the temporal split results:

```bash
# Check split metadata
cat data/benchmarks/exp_seq_t0/temporal_split/split_metadata.json
```

Expected characteristics:
- **Training proteins**: Only from t0, no overlap with test
- **Test proteins**: New annotations from t1 timepoint
- **Temporal consistency**: Clear time-based separation

## Benchmarking Your Models

Once the temporal benchmark is created, evaluate your models:

```bash
# Evaluate predictions on the temporal test set
profuse evaluate \
  data/benchmarks/exp_seq_t0/temporal_split/test.json \
  my_predictions.tsv \
  --go-obo-version 2024-01-01 \
  --save-dir results/temporal_evaluation/
```

## Best Practices

### Evidence Code Selection
- **Experimental only**: `EXP,IDA,IPI,IMP,IGI,IEP` for highest confidence
- **Comprehensive**: Include `TAS,IC` for broader coverage
- **High-throughput**: Add `HTP,HDA,HMP,HGI,HEP` for large-scale data

### Time Point Selection  
- **Minimum gap**: 6+ months for meaningful temporal differences
- **Maximum gap**: <2 years to maintain relevance
- **Annotation stability**: Choose periods with stable GO structure

### Dataset Consistency
- Use identical filtering parameters for both time points
- Maintain consistent evidence codes across datasets
- Apply same structure requirements if using multi-modal data

## Troubleshooting

### Common Issues

1. **Insufficient temporal gap**: If test set is too small, increase time gap between t0 and t1
2. **Missing annotations**: Ensure GOA versions are available for chosen dates
3. **Memory issues**: For large datasets, consider filtering by organism or evidence codes

### Performance Optimization

```bash
# Use parallel workers for faster processing
profuse create-dataset \
  --name exp_seq_t0 \
  --goa-version 2022-11-17 \
  --evidence-codes EXP,IDA,IPI \
  --max-workers 16
```

## Next Steps

After creating your temporal benchmark:

1. **Model Training**: Train models on the training set
2. **Hyperparameter Tuning**: Use validation set for optimization  
3. **Final Evaluation**: Test on the temporal test set
4. **Comparison**: Compare against other temporal benchmarks
5. **Publication**: Share results with temporal performance metrics

This temporal benchmark pipeline enables robust evaluation of protein function prediction models across time, providing insights into model generalization and real-world performance.