# Generating CAFA5 Dataset with ProFuSE

This tutorial demonstrates how to recreate the CAFA5 benchmark dataset using ProFuSE's integrated pipeline. Instead of downloading the pre-existing CAFA5 dataset, you'll learn to generate your own CAFA5-compliant temporal benchmark with the same methodology - creating datasets from three different time points and generating comprehensive temporal splits. This approach gives you full control over time periods, evidence codes, and filtering criteria while maintaining the CAFA5 evaluation framework.

## Overview

The CAFA5 (Critical Assessment of protein Function Annotation) benchmark is the gold standard for evaluating protein function prediction methods. Rather than using the pre-built CAFA5 dataset (available via `profuse download-dataset --benchmark cafa5`), this tutorial shows you how to create your own CAFA5-style benchmark from scratch using ProFuSE's three-way temporal splitting pipeline.

**Important Distinction**: In the CAFA5 setup, participants are provided with a training set and a held-out protein set intended for blind inference, for which ground-truth annotations are released only after the challenge concludes. This design is well-suited for fair community-wide assessment, but it naturally limits iterative benchmarking during model development. ProFuSE complements this framework by constructing temporal benchmarks with fully annotated test sets, allowing continuous evaluation and systematic model refinement alongside rather than in place of the official CAFA evaluation.

**What is CAFA5 methodology?**
- Train models on historical protein annotations (time point t0)
- Validate on intermediate annotations (time point t1)  
- Test on proteins that gained new annotations later (time point t2)
- Evaluate temporal generalization performance across multiple time points

**Why create your own instead of using the existing CAFA5?**
- **Custom time periods**: Choose your own temporal gaps and evaluation windows
- **Updated annotations**: Use more recent GOA releases beyond the official CAFA5 timeline
- **Flexible filtering**: Apply different evidence codes or taxonomic filters
- **Reproducible workflow**: Generate datasets with full provenance tracking
- **Extended evaluation**: Create benchmarks with additional time points for longitudinal studies
- **Ground-truth test sets**: Key distinction - In the CAFA5 framework, participants receive a training set and a held-out protein set intended for blind inference, with ground-truth annotations released only after the challenge concludes. ProFuSE complements CAFA by constructing complete test sets with available ground truth, enabling continuous benchmarking and iterative model refinement without waiting for official challenge outcomes.

This ProFuSE-only approach gives you complete control while maintaining the proven CAFA5 evaluation methodology.

## Complete Pipeline Workflow

ProFuSE provides two methods for generating the CAFA5 benchmark:

1. **CLI Method**: Step-by-step commands for manual control
2. **Hydra Pipeline**: Automated end-to-end pipeline (recommended)

### Method 1: CLI Approach (Step-by-Step)

#### Step 1: Set Environment

```bash
# Set data directory
export PROFUSE_DATA_DIR=~/profuse/profuse_data
mkdir -p "$PROFUSE_DATA_DIR"
```

#### Step 2: Create Three-Way Temporal Datasets

Create datasets for all three time points using identical filtering criteria:

```bash
# Time Point 0 (Training reference - GOA 2022-11-17)
profuse create-dataset \
  --name cafa5_t0_filtered \
  --goa-version 2022-11-17 \
  --evidence-codes "EXP,IDA,IPI,IMP,IGI,IEP,HTP,HDA,HMP,HGI,HEP,TAS,IC" \
  --seq-sources current-swissprot,cafa5 \
  --go-version 2023-01-01 \
  --filter-cafa5 \
  --max-workers 8

# Time Point 1 (Validation reference - GOA 2023-07-12)
profuse create-dataset \
  --name cafa5_t1_filtered \
  --goa-version 2023-07-12 \
  --evidence-codes "EXP,IDA,IPI,IMP,IGI,IEP,HTP,HDA,HMP,HGI,HEP,TAS,IC" \
  --seq-sources current-swissprot,cafa5 \
  --go-version 2023-01-01 \
  --filter-cafa5 \
  --max-workers 8

# Time Point 2 (Test reference - GOA 2023-12-04)
profuse create-dataset \
  --name cafa5_t2_filtered \
  --goa-version 2023-12-04 \
  --evidence-codes "EXP,IDA,IPI,IMP,IGI,IEP,HTP,HDA,HMP,HGI,HEP,TAS,IC" \
  --seq-sources current-swissprot,cafa5 \
  --go-version 2023-01-01 \
  --filter-cafa5 \
  --max-workers 8
```

**Evidence Code Explanation:**
- **Experimental**: `EXP,IDA,IPI,IMP,IGI,IEP` - Direct experimental evidence following CAFA standards
- **High-Throughput**: `HTP,HDA,HMP,HGI,HEP` - Large-scale experimental data
- **Author Statement**: `TAS` - Traceable author statement
- **Computational**: `IC` - Inferred by curator
- **CAFA5 Compliance**: This evidence code combination matches official CAFA5 benchmark criteria

**CAFA5 Timeline Rationale:**
- `2022-11-17` (GOA 212): Historical annotations for model training
- `2023-07-12` (GOA 216): Intermediate annotations for validation and hyperparameter tuning
- `2023-12-04` (GOA 218): Latest annotations for final evaluation
- These intervals provide meaningful temporal separation while ensuring sufficient annotation growth

**Important Parameters:**
- `--go-version 2023-01-01`: GO ontology version for consistent term mapping across all time points. Using the same GO version ensures temporal consistency in aspect classification.
- `--filter-cafa5`: Filters the dataset to only include proteins present in the official CAFA5 training and test supersets. This ensures compatibility with CAFA5 evaluation protocols.
- `--max-workers 8`: Parallel workers for efficient data processing and sequence retrieval.

#### Step 3: Create Three-Way Temporal Split

```bash
profuse create-split temporal \
  --dataset cafa5_t0_filtered \
  --dataset-2 cafa5_t1_filtered \
  --dataset-3 cafa5_t2_filtered
```

### Method 2: Hydra Pipeline (Automated - Recommended)

For streamlined dataset generation, use the Hydra-based pipeline that handles everything automatically:

```bash
# Set environment
export PROFUSE_DATA_DIR=~/profuse/profuse_data
mkdir -p "$PROFUSE_DATA_DIR"

# Run complete CAFA5 pipeline
python -m profuse.data_pipeline pipeline=cafa5
```

**What this does:**
1. Creates `cafa5_t0_filtered` dataset (GOA 2022-11-17, filtered to CAFA5 proteins)
2. Creates `cafa5_t1_filtered` dataset (GOA 2023-07-12, filtered to CAFA5 proteins)
3. Creates `cafa5_t2_filtered` dataset (GOA 2023-12-04, filtered to CAFA5 proteins)
4. Generates three-way temporal split with NK/LK test sets
5. Saves output as `profuse-cafa5` in benchmarks directory
6. Applies consistent GO version (2023-01-01) across all time points for temporal consistency

**Override default parameters:**

```bash
# Custom evidence codes
python -m profuse.data_pipeline pipeline=cafa5 \
  dataset_creation.filtering.evidence_codes="[EXP,IDA,IPI]"

# Custom output directory
python -m profuse.data_pipeline pipeline=cafa5 \
  output.data_dir=/path/to/custom/dir

# Skip dataset creation (use existing datasets)
python -m profuse.data_pipeline pipeline=cafa5 \
  run_dataset_creation=false

# Only create datasets, skip splitting
python -m profuse.data_pipeline pipeline=cafa5 \
  run_split_creation=false
```

**Pipeline configuration** (`profuse/conf/pipeline/cafa5.yaml`):
- Automatically downloads GOA data if not present
- Uses consistent filtering across all three time points
- Creates standardized three-way temporal splits
- Generates metadata and statistics
- Enables quality control checks

**Advantages of Hydra Pipeline:**
- **Reproducible**: Configuration-driven approach
- **Efficient**: Automated workflow reduces errors
- **Flexible**: Easy parameter customization via config files
- **Documented**: Configuration files serve as documentation
- **Validated**: Built-in quality control checks

## Understanding the Three-Way Temporal Split

The three-way temporal split creates a sophisticated evaluation framework that follows the official CAFA5 methodology. This approach provides more realistic model evaluation by using three distinct temporal contexts:

### Training Set (t₀ → Model Learning)
- **Source**: Proteins from t₀ dataset with stable annotations
- **Purpose**: Model training on historical, well-established annotations
- **Characteristics**: Proteins with consistent annotations that don't change significantly
- **Selection Criteria**: Proteins with existing experimental evidence at t₀ that remain stable

### Validation Set (t₁ → Hyperparameter Tuning)
- **Source**: Proteins that gain new annotations between t₀ and t₁
- **Purpose**: Model selection and hyperparameter optimization
- **Characteristics**: Intermediate temporal context for unbiased validation
- **Temporal Logic**: New experimental evidence emerging after training cutoff

### Test Sets (t₂ → Final Evaluation)

The three-way split creates **multiple specialized test sets** following CAFA5 evaluation protocols:

#### 1. No-Knowledge (NK) Proteins
**Definition**: Completely new proteins discovered between t₁ and t₂

**Selection Criteria**:
- Protein ID exists in t₂ dataset but NOT in t₁ dataset
- Must acquire ≥1 experimental evidence annotation in t₂
- Represents novel proteins discovered after validation
- **Per-Aspect Breakdown**:
  - `test_datasets['nk']['MFO']`: NK proteins with new Molecular Function annotations
  - `test_datasets['nk']['BPO']`: NK proteins with new Biological Process annotations  
  - `test_datasets['nk']['CCO']`: NK proteins with new Cellular Component annotations

#### 2. Limited-Knowledge (LK) Proteins
**Definition**: Existing proteins gaining new experimental evidence in specific ontologies

**Selection Criteria**:
- Protein ID exists in both t₁ and t₂ datasets
- Had experimental evidence in some ontologies at t₁
- Had NO experimental evidence in the evaluated ontology at t₁
- Gains ≥1 new experimental annotation in the evaluated ontology by t₂
- **Per-Aspect Breakdown**:
  - `test_datasets['lk']['MFO']`: LK proteins gaining new MF annotations
  - `test_datasets['lk']['BPO']`: LK proteins gaining new BP annotations
  - `test_datasets['lk']['CCO']`: LK proteins gaining new CC annotations

#### 3. Full-Knowledge (FK) Proteins  
**Definition**: Well-annotated proteins gaining additional annotations

**Selection Criteria**:
- Protein ID exists in both t₁ and t₂ datasets
- Had experimental evidence in ALL three ontologies at t₁
- Gains ≥1 additional experimental annotation in any ontology by t₂
- Tests model ability to predict comprehensive functional expansion

#### 4. Combined Test Sets
- `test_datasets['nk_lk']`: Union of NK and LK proteins for general evaluation
- `test_datasets['all']`: Union of NK, LK, and FK proteins for comprehensive assessment
- Used for overall temporal generalization evaluation with CAFA5-compliant metrics

## Expected Output Structure

After completing the three-way temporal pipeline, your directory structure will look like:

```
data/
├── raw/
│   ├── goa/
│   │   ├── release_2022-11-17/
│   │   ├── release_2023-07-12/
│   └── go/
│       └── 2023-01-01/
│           └── go-basic.obo
├── benchmarks/
│   ├── cafa5_t0_filtered/
│   │   ├── dataset.json
│   │   ├── metadata.json
│   │   ├── statistics.txt
│   │   └── temporal_split/
│   │       ├── train.txt             # Training protein IDs
│   │       ├── train_annotations.tsv # Training annotations (protein_id, go_term, aspect)
│   │       ├── train_sequences.fasta # Training sequences
│   │       ├── val.txt               # Validation protein IDs
│   │       ├── val_annotations.tsv   # Validation annotations (CAFA5 format)
│   │       ├── val_sequences.fasta   # Validation sequences
│   │       ├── test.txt              # Test protein IDs
│   │       ├── test_annotations.tsv  # Test ground truth (CAFA5 format)
│   │       └── test_sequences.fasta  # Test sequences
│   ├── cafa5_t1_filtered/
│   │   ├── dataset.json
│   │   ├── metadata.json
│   │   └── statistics.txt
│   └── cafa5_t2_filteredistics.txt
│   └── cafa5_t2/
│       ├── dataset.json
│       ├── metadata.json
│       └── statistics.txt
```

## The Power of ProFuSE: Beyond CAFA5

**Important Note**: This tutorial uses CAFA5 as an example to demonstrate ProFuSE's three-way temporal splitting capabilities, but you're not limited to recreating existing benchmarks. ProFuSE provides a complete, flexible pipeline that empowers you to create **any temporal evaluation framework you can imagine** for protein function prediction research.

### What ProFuSE's Three-Way Splitting Offers You

The ProFuSE three-way temporal pipeline represents the **most sophisticated temporal evaluation methodology** available in the protein function prediction field:

**Advanced Temporal Modeling**
- Multi-point temporal progression (t₀ → t₁ → t₂)
- Realistic annotation evolution simulation
- Temporal dependency modeling
- Longitudinal performance tracking

**CAFA-Compliant Evaluation**
- NK/LK/FK protein categorization
- Aspect-specific performance metrics
- Hierarchical GO term handling
- Official CAFA evaluation protocols

### Learning Transferable Skills

By mastering this CAFA5 three-way temporal tutorial, you're learning the most advanced ProFuSE workflow that applies to **any complex evaluation scenario**:

1. **Multi-dataset coordination**: Managing multiple related datasets with temporal dependencies
2. **Advanced splitting strategies**: Understanding sophisticated evaluation methodologies
3. **Quality control workflows**: Ensuring temporal consistency and evaluation validity
4. **Performance analysis**: Interpreting results across multiple dimensions and categories

These skills transfer directly to other advanced ProFuSE applications and represent the cutting edge of protein function prediction evaluation methodology.

### Common Issues and Solutions

1. **Insufficient annotation growth**: If test sets are too small, adjust time intervals or evidence codes
2. **Memory constraints**: Use `--max-workers` parameter to control resource usage
3. **Temporal leakage**: Verify split metadata to ensure proper temporal separation
4. **Inconsistent evidence codes**: Ensure identical filtering across all time points
5. **Storage requirements**: Large temporal datasets require substantial disk space

## Next Steps

After creating your CAFA5-compliant temporal benchmark:

1. **Model Training**: Train models on the t₀ training set with proper temporal controls
2. **Hyperparameter Optimization**: Use t₁ validation set for unbiased model selection  
3. **Final Evaluation**: Test on t₂ test sets across all knowledge categories
4. **Comparative Analysis**: Compare against official CAFA5 results and other temporal benchmarks
5. **Publication**: Share results with comprehensive temporal performance analysis
6. **Extended Studies**: Create additional time points for longitudinal analysis

This three-way temporal benchmark pipeline enables the most sophisticated evaluation of protein function prediction models across time, providing deep insights into model generalization, temporal robustness, and real-world performance characteristics that match the gold standard CAFA evaluation framework.