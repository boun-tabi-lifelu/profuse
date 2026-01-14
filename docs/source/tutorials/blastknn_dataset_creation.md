# Generating BlastKNN Dataset with ProFuSE

This tutorial demonstrates how to recreate the BlastKNN benchmark dataset using only ProFuSE's integrated pipeline. Instead of downloading the pre-existing BlastKNN dataset, you'll learn to generate your own temporal benchmark with the same methodology - creating datasets from different time points and generating temporal splits. This approach gives you full control over time periods, evidence codes, and filtering criteria while maintaining the BlastKNN evaluation framework.

## Overview

The BlastKNN benchmark is a widely-used temporal evaluation dataset that tests how well protein function prediction models generalize to future annotations. Rather than using the pre-built BlastKNN dataset (available via `profuse download-dataset --benchmark blast_knn`), this tutorial shows you how to create your own BlastKNN-style benchmark from scratch using ProFuSE's pipeline.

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

ProFuSE provides two methods for generating the BlastKNN benchmark:

1. **CLI Method**: Step-by-step commands for manual control
2. **Hydra Pipeline**: Automated end-to-end pipeline (recommended)

### Method 1: CLI Approach (Step-by-Step)

#### Step 1: Set Environment

```bash
# Set data directory
export PROFUSE_DATA_DIR=~/profuse/profuse_data
mkdir -p "$PROFUSE_DATA_DIR"
```

#### Step 2: Create Temporal Datasets

Create datasets for both time points using the same filtering criteria:

```bash
# Time Point 0 (Training reference)
profuse create-dataset \
  --name blastknn_t0 \
  --goa-version 2022-11-17 \
  --evidence-codes "EXP,IDA,IPI,IMP,IGI,IEP,TAS,IC,HTP,HDA,HMP,HGI,HEP" \
  --go-version 2023-01-01 \
  --seq-sources current-swissprot,cafa5

# Time Point 1 (Test reference)
profuse create-dataset \
  --name blastknn_t1 \
  --goa-version 2023-07-12 \
  --evidence-codes "EXP,IDA,IPI,IMP,IGI,IEP,TAS,IC,HTP,HDA,HMP,HGI,HEP" \
  --go-version 2023-01-01 \
  --seq-sources current-swissprot,cafa5
```

**Evidence Code Explanation:**
- **Experimental**: `EXP,IDA,IPI,IMP,IGI,IEP` - Direct experimental evidence
- **Author Statement**: `TAS` - Traceable author statement
- **Computational**: `IC` - Inferred by curator
- **High-Throughput**: `HTP,HDA,HMP,HGI,HEP` - Large-scale experimental data

**Why these versions?**
- `2022-11-17`: Represents the training time point with established annotations
- `2023-07-12`: Represents the test time point with newer annotations
- This ~8-month gap provides sufficient temporal separation for meaningful evaluation

#### Step 3: Create Temporal Split

Generate train/validation/test splits using temporal information:

```bash
profuse create-split temporal \
  --dataset blastknn_t0 \
  --dataset-2 blastknn_t1
```

### Method 2: Hydra Pipeline (Automated - Recommended)

For streamlined dataset generation, use the Hydra-based pipeline that handles everything automatically:

```bash
# Set environment
export PROFUSE_DATA_DIR=~/profuse/profuse_data
mkdir -p "$PROFUSE_DATA_DIR"

# Run complete BlastKNN pipeline
python -m profuse.data_pipeline pipeline=blastknn
```

**What this does:**
1. Creates `blast_knn_t0` dataset (GOA 2022-11-17)
2. Creates `blast_knn_t1` dataset (GOA 2023-07-12)
3. Generates temporal split with NK/LK test sets
4. Saves output as `profuse-blastknn` in benchmarks directory

**Override default parameters:**

```bash
# Custom evidence codes
python -m profuse.data_pipeline pipeline=blastknn \
  dataset_creation.filtering.evidence_codes="[EXP,IDA,IPI]"

# Custom output directory
python -m profuse.data_pipeline pipeline=blastknn \
  output.data_dir=/path/to/custom/dir

# Skip dataset creation (use existing datasets)
python -m profuse.data_pipeline pipeline=blastknn \
  run_dataset_creation=false
```

**Pipeline configuration** (`profuse/conf/pipeline/blastknn.yaml`):
- Automatically downloads GOA data if not present
- Uses consistent filtering across all time points
- Creates standardized temporal splits
- Generates metadata and statistics

**Advantages of Hydra Pipeline:**
- **Reproducible**: Configuration-driven approach
- **Efficient**: Automated workflow reduces errors
- **Flexible**: Easy parameter customization
- **Documented**: Configuration files serve as documentation

## Understanding the Temporal Split

The temporal split creates multiple distinct subsets based on a sophisticated time-aware protocol that follows the CAFA benchmark methodology. Here's how the actual implementation works:

### Training Set
- **Source**: Proteins from t₀ dataset that do NOT gain new experimental annotations by t₁
- **Purpose**: Model training on historical, stable annotations
- **Characteristics**: Well-established functional annotations with no temporal bias
- **Selection Criteria**: Proteins with existing annotations at t₀ that remain unchanged

### Validation Set  
- **Source**: Random subset of the training set proteins
- **Purpose**: Hyperparameter tuning and model selection
- **Characteristics**: Same temporal context as training (t₀ annotations only)
- **Split Ratio**: Configurable via `--val-ratio` (default: 10% of training set)

### Test Sets (Multiple Categories)

The temporal split creates **multiple test sets** to evaluate different aspects of model generalization:

#### 1. No-Knowledge (NK) Proteins
**Definition**: Brand-new UniProt IDs that appear between t₀ and t₁

**Selection Criteria**:
- Protein ID exists in t₁ dataset but NOT in t₀ dataset
- Must acquire ≥1 experimental evidence annotation in t₁
- Represents completely novel proteins discovered after training
**Per-Aspect Breakdown**:
- `test_datasets['nk']['MFO']`: NK proteins with new Molecular Function annotations
- `test_datasets['nk']['BPO']`: NK proteins with new Biological Process annotations  
- `test_datasets['nk']['CCO']`: NK proteins with new Cellular Component annotations

#### 2. Limited-Knowledge (LK) Proteins
**Definition**: Existing proteins that gain new experimental annotations in specific ontologies

**Selection Criteria**:
- Protein ID exists in both t₀ and t₁ datasets
- Had experimental evidence in 1-2 ontologies at t₀ 
- Had NO experimental evidence in the evaluated ontology at t₀
- Gains ≥1 new experimental annotation in the evaluated ontology by t₁
- `test_datasets['lk']['MFO']`: LK proteins gaining new MF annotations
- `test_datasets['lk']['BPO']`: LK proteins gaining new BP annotations
- `test_datasets['lk']['CCO']`: LK proteins gaining new CC annotations

#### 3. Combined Test Set
- `test_datasets['nk_lk']`: Union of all NK and LK proteins across all aspects
- Used for overall temporal generalization evaluation
- Eliminates duplicates when proteins appear in multiple aspect-specific sets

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
│   │   ├── statistics.txt
│   │   └── temporal_split/
│           ├── train.tsv             
│           ├── val.tsv               
│           ├── test.tsv            
│   ├── exp_seq_t1/
│   │   ├── dataset.json
│   │   ├── metadata.json
│   │   └── statistics.txt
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
  data/benchmarks/exp_seq_t0/temporal_split/nk_lk.txt \
  my_predictions.tsv \
  --go-obo-version 2024-01-01 \
  --save-dir results/temporal_evaluation/
```

## The Power of ProFuSE: Beyond BlastKNN

**Important Note**: This tutorial uses BlastKNN as an example to demonstrate ProFuSE's capabilities, but you're not limited to recreating existing benchmarks. ProFuSE provides a complete, flexible pipeline that empowers you to create **any dataset you can imagine** for protein function prediction research.

### What ProFuSE Offers You

The ProFuSE pipeline is designed to be **completely customizable and unlimited** in scope. This tutorial teaches you the fundamental building blocks that you can combine and adapt for your specific research needs:

**Flexible Data Sources**
- Any UniProt release version
- Any GOA annotation timeline
- Custom protein lists or taxonomic filters
- Multiple structure databases (PDB, AlphaFold)

**Custom Filtering Criteria**
- Choose your own evidence codes
- Filter by organism, protein family, or functional category
- Apply quality thresholds or annotation confidence levels
- Create domain-specific or species-specific benchmarks

**Advanced Split Strategies**
- Temporal splits (as shown here)
- Species-based splits for cross-organism evaluation
- Structural similarity-based splits
- Custom evaluation protocols

**Research Scenario Examples**:
- **Cross-species evaluation**: Train on human proteins, test on mouse
- **Structural-based splits**: Train on crystal structures, test on AlphaFold predictions
- **Functional-specific datasets**: Focus on specific GO aspects or pathways
- **Longitudinal studies**: Track annotation evolution over multiple years
- **Domain-specific benchmarks**: Create datasets for membrane proteins, enzymes, or specific protein families

**The ProFuSE Advantage**:
- **No programming required**: Pure command-line workflow
- **Reproducible**: Full provenance tracking and metadata
- **Scalable**: From small focused studies to genome-wide analyses
- **Standardized**: Compatible with common evaluation frameworks
- **Extensible**: Easy to add new data sources or split strategies

### Learning Transferable Skills

By mastering this BlastKNN tutorial, you're learning the core ProFuSE dataset workflow that applies to **any dataset creation task**:

1. **`download-dataset`** → Get your raw data from any source (UniProt, GO, GOA, SIFTS, structures)
2. **`create-dataset`** → Filter and process according to your criteria  
3. **`create-split`** → Apply your evaluation methodology (temporal, sequence similarity, structural similarity)

These three steps can be combined, customized, and repeated to create exactly the dataset your research requires. The BlastKNN example is just one possibility among infinite research directions.

### Advanced Dataset Customization

ProFuSE's dataset pipeline offers powerful customization options:

**Time-Based Variations**
- Custom GOA release dates for different temporal gaps
- Multi-way temporal splits (2-way, 3-way for train/val/test)
- Flexible time windows for longitudinal studies

**Filtering Options**
- Evidence code selection: Choose from experimental (EXP, IDA, IPI), computational (IC), high-throughput (HTP, HDA), or author statements (TAS)
- Sequence sources: Combine current-swissprot, cafa5, or custom protein lists
- Organism filtering: Focus on specific taxonomic groups
- Annotation quality thresholds: Filter by support levels or confidence

**Data Formats**
- JSON format for human-readable datasets
- Parquet format for large-scale datasets (improved performance)
- Multiple structure formats: PDB, mmCIF, CIF, BCIF

**Split Strategies**
- Temporal splits (as shown here): Evaluate generalization to future annotations
- Sequence similarity splits: Test on dissimilar sequences (CD-HIT clustering)
- Structural similarity splits: Test on structurally diverse proteins (Foldseek)
- Species-based splits: Cross-organism evaluation

**GO Processing**
- Annotation propagation using GO ontology hierarchy
- Obsolete term handling strategies (remove, replace, keep)
- Aspect mapping (MFO, BPO, CCO)
- Support-based term pruning

### Common Issues

1. **Insufficient temporal gap**: If test set is too small, increase time gap between t0 and t1
2. **Missing annotations**: Ensure GOA versions are available for chosen dates
3. **Memory issues**: For large datasets, consider filtering by organism or evidence codes

## Next Steps

After creating your temporal benchmark:

1. **Model Training**: Train models on the training set
2. **Hyperparameter Tuning**: Use validation set for optimization  
3. **Final Evaluation**: Test on the temporal test set
4. **Comparison**: Compare against other temporal benchmarks
5. **Publication**: Share results with temporal performance metrics

This temporal benchmark pipeline enables robust evaluation of protein function prediction models across time, providing insights into model generalization and real-world performance.