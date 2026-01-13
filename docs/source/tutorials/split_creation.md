# Dataset Splitting Tutorial

This tutorial explains how to split protein datasets into train/validation/test subsets using the `profuse create-split` command.  
Different split strategies are supported, including random, sequence-based, structure-based, temporal, and species-level splits.

## Overview

Dataset splitting is a critical step for evaluating protein function prediction models.  
The `create-split` command allows users to create reproducible and standardized dataset partitions for benchmarking.

Each split method serves a specific purpose:

- **random**: randomly divides data into train/val/test sets.  
  Useful for quick baselines or balanced datasets.

- **sequence_similarity**: groups proteins by sequence identity using CD-HIT.  
  Prevents data leakage between homologous sequences.

- **structural_similarity**: groups proteins by 3D structure similarity using Foldseek.  
  Tests model generalization across structural diversity.

- **temporal**: splits by time using two or three dataset releases from different annotation time points.  
  Two-way split: Uses older annotations for training/validation and newer annotations for testing.  
  Three-way split: Uses three time points—oldest for training, middle for validation, newest for testing.  
  This approach evaluates how well models predict newly discovered protein functions and tests generalization to proteins with annotations that appeared after the training cutoff. Essential for assessing real-world model performance where predictions are made before experimental validation.  
  Temporal splits enable evaluation in two key scenarios:
  - **NK (No Knowledge)**: Proteins with no annotations at training time that gain annotations by test time. Tests prediction on completely novel proteins.
  - **LK (Limited Knowledge)**: Proteins with some annotations at training time that gain additional annotations by test time. Tests discovery of new functions for partially characterized proteins.
- **species**: splits by organism (train on one, test on another).  
  Useful for cross-species or domain adaptation studies.


## Example Workflows

### 1. Random Split
A simple baseline split that divides data randomly.
```bash
profuse create-split random \
--dataset exp_seq_only
```

Creates train, validation, and test splits under:
`data/benchmarks/exp_seq_only/random_split/`


### 2. Sequence Similarity Split
Split based on sequence identity thresholds using CD-HIT clustering.
```bash
profuse create-split sequence_similarity \
--dataset exp_seq_only \
--thresholds 0.4,0.6,0.9
```
- Uses CD-HIT to cluster proteins by sequence identity.  
- Proteins from the same cluster are placed in the same subset to prevent leakage.  
- Multiple thresholds can be specified for different similarity regimes.

Output directory:
`data/benchmarks/exp_seq_only/sequence_similarity_split/`


### 3. Structural Similarity Split
Split proteins based on 3D structure similarity using Foldseek.
```bash
profuse create-split structural_similarity \
--dataset pdb_structures \
--thresholds 0.4,0.6,0.9
```
Requirements:
- Foldseek must be installed and accessible in your PATH.
- The dataset must contain valid PDB or AlphaFold structure files.

Output directory:
`data/benchmarks/pdb_structures/structural_similarity_split/`


### 4. Temporal Split
Split datasets based on time, comparing two or three UniProt/GOA releases. This splitting strategy simulates real-world scenarios where models must predict protein functions before experimental validation becomes available.

#### Two-Way Temporal Split
```bash
profuse create-split temporal \
--dataset blastknn_t0 \
--dataset-2 blastknn_t1
```

**How it works:**
- `--dataset` (t0): Older GOA release with annotations up to a cutoff date (e.g., 2022-11-17). Used for training and validation.
- `--dataset-2` (t1): Newer GOA release with annotations up to a later date (e.g., 2023-07-12). Used for testing.
- The split identifies proteins and annotations that appeared between t0 and t1.

**Evaluation scenarios:**
- **NK (No Knowledge)**: Proteins with zero annotations at t0 that gain annotations by t1. Tests prediction on completely unannotated proteins.
- **LK (Limited Knowledge)**: Proteins with some annotations at t0 that gain additional annotations by t1. Tests discovery of new functions for partially characterized proteins.

**Output:** Creates `train.txt`, `valid.txt`, `test.txt` containing protein IDs, plus annotation files for evaluation.

#### Three-Way Temporal Split (CAFA5-Style)
```bash
profuse create-split temporal \
--dataset cafa5_t0_filtered \
--dataset-2 cafa5_t1_filtered \
--dataset-3 cafa5_t2_filtered
```

**How it works:**
- `--dataset` (t0): Oldest GOA release (e.g., 2022-11-17). Used for training.
- `--dataset-2` (t1): Middle GOA release (e.g., 2023-07-12). Used for validation.
- `--dataset-3` (t2): Newest GOA release (e.g., 2023-12-04). Used for testing.
- Each split contains proteins with new annotations that appeared in the respective time window.

**Why three time points:**
- Enables proper hyperparameter tuning on validation set (t0→t1) without contaminating test set (t0→t2).
- Mirrors CAFA challenge protocol where validation and test sets are released sequentially.
- Validation performance guides model selection before final test evaluation.

**Evaluation scenarios (both NK and LK):**
- Validation proteins: Gained annotations between t0 and t1.
- Test proteins: Gained annotations between t0 and t2 (or between t1 and t2 for strict temporal splits).

**Output:** Creates `train.txt`, `valid.txt`, `test.txt` with protein IDs, plus ground truth annotations in CAFA5 format for both validation and test sets.

**Recommended for:** CAFA-style benchmarks, publication-ready evaluations, rigorous temporal generalization testing.

Output directory:
`data/benchmarks/cafa5_t0_filtered/temporal_split/`


### 5. Species Split
Create splits by species — train on one organism and test on another.
```bash
profuse create-split species \
--dataset exp_seq_only \
--species "Homo sapiens" \
--test-species "Mus musculus"
```

Note: Species-based splitting is currently under development.  
Supported species will be listed in the documentation.

Output directory:
`data/benchmarks/exp_seq_only/species_split/`


## 🔧 Command Parameters

The `profuse create-split` command supports these parameters:

- `split_type`: (required, positional)
  One of: random, sequence_similarity, structural_similarity, temporal, species.

- `--dataset`: (required)
  Name of the dataset folder under `./data/benchmarks/` containing dataset.json.

- `--dataset-2`: (optional)
  Name of the second dataset (required for temporal split).

- `--dataset-3`: (optional)
  Name of the third dataset (for three-way temporal split). When provided with `--dataset` and `--dataset-2`, creates a train/val/test split across three time points.

- `--output`: (optional)
  Output directory for the split. Defaults to `<data_root>/benchmarks/<dataset>/<split_type>_split/`.

- `--test-ratio`: (optional, default: 0.1)
  Fraction of samples used for the test set.

- `--val-ratio`: (optional, default: 0.1)
  Fraction of samples used for the validation set.

- `--seed`: (optional, default: 42)
  Random seed for reproducibility.

- `--thresholds`: (optional, default: "0.4,0.5,0.7,0.95")
  Similarity thresholds for sequence or structure splits.  
  Accepts multiple comma-separated values, e.g. `--thresholds 0.4,0.6,0.9`.

- `--species`: (optional)
  Species name (train/val source) for the species split.

- `--test-species`: (optional)
  Species name (test target) for the species split.

## Notes

- The dataset folder must contain a valid `dataset.json` or `dataset.parquet`.  
- Sequence and structure splits require CD-HIT or Foldseek installed (see [Installation Guide](../installation.md)).  
- Thresholds define similarity cutoffs — lower means stricter clustering.  
- Temporal splits require two (`--dataset-2`) or three (`--dataset-3`) consistent dataset releases.  
- Three-way temporal splits create train/val/test partitions across three time points (CAFA5-style).  
- If `--output` is not provided, results are saved automatically under the dataset folder.
- **Implementation Status**: Random, structural_similarity, and species splits are currently under development. Use sequence_similarity or temporal splits for production workflows.

## Hydra Pipeline for Split Creation

For complex splitting workflows and reproducible experiments, ProFuSE provides **Hydra-based configuration management** for split creation.

### Using Hydra for Split Creation

#### Basic Usage

Instead of using `profuse create-split` CLI with flags, use the Hydra approach:

```bash
# Create split using CAFA5 configuration (3-way temporal)
python -m profuse.create_split split_creation=cafa5_split

# Create split using BlastKNN configuration (2-way temporal)
python -m profuse.create_split split_creation=blastknn_split

# Create split using CAFA6 configuration
python -m profuse.create_split split_creation=cafa6_split
```

#### Configuration Structure

Hydra split configurations are stored in `profuse/conf/split_creation/`. Example (`cafa5_split.yaml`):

```yaml
# Dataset paths
datasets:
  paths:
    - "data/benchmarks/cafa5_t0/dataset.json"
    - "data/benchmarks/cafa5_t1/dataset.json"
    - "data/benchmarks/cafa5_t2/dataset.json"

# Split metadata
split_name: "cafa5_temporal_split"

# Split configuration
split:
  type: temporal
  strategy: three_way  # two_way or three_way
  dataset_names:
    - cafa5_t0
    - cafa5_t1
    - cafa5_t2
  protein_ids: true
  annotations: true
  annotation_format: "cafa5"
  sequences: true
  output_name: profuse-cafa5

# Output configuration
output:
  data_dir: ${env.paths.data_dir}
  save_splits: true
  save_metadata: true
```

#### Overriding Parameters

Override any parameter from the command line:

```bash
# Override dataset paths
python -m profuse.create_split split_creation=cafa5_split \
  'datasets.paths=[/custom/path/t0.json,/custom/path/t1.json,/custom/path/t2.json]'

# Override output name
python -m profuse.create_split split_creation=cafa5_split \
  split.output_name=my_cafa5_split

# Override split strategy
python -m profuse.create_split split_creation=cafa5_split \
  split.strategy=two_way

# Override output directory
python -m profuse.create_split split_creation=blastknn_split \
  output.data_dir=/data/profuse
```

#### Creating Custom Split Configurations

Create your own configuration in `profuse/conf/split_creation/my_split.yaml`:

```yaml
datasets:
  paths:
    - "data/benchmarks/my_dataset_t0/dataset.json"
    - "data/benchmarks/my_dataset_t1/dataset.json"

split_name: "my_temporal_split"

split:
  type: temporal
  strategy: two_way
  dataset_names:
    - my_dataset_t0
    - my_dataset_t1
  protein_ids: true
  annotations: true
  annotation_format: "cafa5"
  sequences: true
  output_name: my-benchmark

output:
  data_dir: ${env.paths.data_dir}
  save_splits: true
  save_metadata: true
```

Use it:

```bash
python -m profuse.create_split split_creation=my_split
```

#### Viewing Configuration

Inspect the full configuration before running:

```bash
# Print configuration
python -m profuse.create_split split_creation=cafa5_split --cfg job

# Print with overrides
python -m profuse.create_split split_creation=cafa5_split \
  split.output_name=custom_name \
  --cfg job
```

### Complete Data Pipeline: Dataset Creation + Splitting

For end-to-end workflows, ProFuSE provides a **unified pipeline** that creates datasets and splits them automatically.

#### Using the Data Pipeline

```bash
# Run complete CAFA5 pipeline (creates 3 datasets + 3-way split)
python -m profuse.data_pipeline pipeline=cafa5

# Run complete BlastKNN pipeline (creates 2 datasets + 2-way split)
python -m profuse.data_pipeline pipeline=blastknn

# Run complete CAFA6 pipeline
python -m profuse.data_pipeline pipeline=cafa6
```

#### What the Pipeline Does

**CAFA5 Pipeline** (`pipeline=cafa5`):
1. **Dataset Creation**:
   - Downloads GOA data for three time points (2022-11-17, 2023-07-12, 2023-12-04)
   - Downloads sequences from SwissProt and CAFA5
   - Creates three filtered datasets (cafa5_t0, cafa5_t1, cafa5_t2)
   - Applies evidence code filtering (EXP, IDA, IPI, IMP, IGI, IEP, HTP, HDA, HMP, HGI, HEP, TAS, IC)
   - Performs quality control checks

2. **Split Creation**:
   - Creates three-way temporal split (train from t0, val from t0→t1, test from t0→t2)
   - Generates NK (No Knowledge) and LK (Limited Knowledge) test sets
   - Saves splits to `data/benchmarks/profuse-cafa5/`
   - Creates protein ID files, annotation files, and sequence files

#### Pipeline Configuration

Pipeline configs are in `profuse/conf/pipeline/`. Example (`cafa5.yaml`):

```yaml
defaults:
  - /dataset_creation: cafa5
  - /split_creation: cafa5_split
  - _self_

name: "cafa5_pipeline"

run_dataset_creation: true
run_split_creation: true
```

#### Skipping Pipeline Steps

```bash
# Only create datasets, skip splitting
python -m profuse.data_pipeline pipeline=cafa5 \
  run_split_creation=false

# Only create splits (datasets must already exist)
python -m profuse.data_pipeline pipeline=cafa5 \
  run_dataset_creation=false
```

#### Overriding Pipeline Parameters

```bash
# Override dataset creation parameters
python -m profuse.data_pipeline pipeline=cafa5 \
  dataset_creation.processing.max_workers=16 \
  dataset_creation.output.format=parquet

# Override split creation parameters
python -m profuse.data_pipeline pipeline=cafa5 \
  split_creation.split.output_name=my_cafa5_benchmark

# Override both
python -m profuse.data_pipeline pipeline=cafa5 \
  dataset_creation.filtering.evidence_codes="[EXP,IDA,IPI]" \
  split_creation.split.annotation_format="tsv" \
  output.data_dir=/data/profuse
```

### Advantages of Hydra Pipeline

**Reproducibility**
- Complete pipeline documented in version-controlled YAML
- Automatic logging of all configurations
- Easy to share and replicate experiments

**Efficiency**
- One command for complete workflow
- Automatic path management between steps
- No manual coordination of dataset names

**Flexibility**
- Override any parameter without editing configs
- Selectively run pipeline steps
- Support for custom pipelines

**Maintainability**
- Clear separation of concerns (dataset creation vs splitting)
- Reusable configuration components
- Easy debugging with config inspection

### Example Workflows

#### Workflow 1: Complete CAFA5 Benchmark

```bash
# Create complete CAFA5 benchmark with custom settings
python -m profuse.data_pipeline pipeline=cafa5 \
  dataset_creation.processing.max_workers=16 \
  dataset_creation.output.format=parquet \
  output.data_dir=/data/profuse
```

Output:
- Datasets: `/data/profuse/benchmarks/cafa5_t{0,1,2}/`
- Splits: `/data/profuse/benchmarks/profuse-cafa5/`
- Logs: `outputs/data_pipeline/<timestamp>/`

#### Workflow 2: BlastKNN with Fewer Workers

```bash
# Create BlastKNN benchmark with 4 workers
python -m profuse.data_pipeline pipeline=blastknn \
  dataset_creation.processing.max_workers=4
```

Output:
- Datasets: `data/benchmarks/blast_knn_t{0,1}/`
- Splits: `data/benchmarks/profuse-blastknn/`

#### Workflow 3: Custom Evidence Codes

```bash
# Create CAFA5 with only direct experimental evidence
python -m profuse.data_pipeline pipeline=cafa5 \
  dataset_creation.filtering.evidence_codes="[EXP,IDA,IPI]"
```

#### Workflow 4: Inspect Before Running

```bash
# View complete pipeline configuration
python -m profuse.data_pipeline pipeline=cafa5 --cfg job

# View with overrides
python -m profuse.data_pipeline pipeline=cafa5 \
  dataset_creation.processing.max_workers=16 \
  --cfg job
```


## Troubleshooting

### Common Issues

1. **FileNotFoundError: dataset.json not found**: The dataset name does not exist under `./data/benchmarks/`. Create it first using `profuse create-dataset`.

2. **ValueError: Invalid split_type**: The first argument must be one of: random, sequence_similarity, structural_similarity, temporal, species.

3. **CD-HIT executable not found**: CD-HIT is required for sequence splits. See the [Installation Guide - Installing CD-HIT](../installation.md) for installation instructions.

4. **Foldseek not found**: Required for structural splits. See the [Installation Guide - Installing Foldseek](../installation.md) for installation instructions.

5. **--dataset-2 missing for temporal split**: Temporal split needs two or three datasets. Examples:
     
     Two-way split:
     ```
     profuse create-split temporal --dataset old_release --dataset-2 new_release
     ```
     
     Three-way split:
     ```
     profuse create-split temporal --dataset oldest_release --dataset-2 middle_release --dataset-3 newest_release
     ```

6. **Species not recognized**: The species name is missing in the dataset metadata. Check available species:
     ```
     cat data/benchmarks/<dataset>/dataset.json | grep "species"
     ```

7. **Output directory already exists**: Delete or rename it before re-running:
     ```
     rm -rf data/benchmarks/<dataset>/<split_type>_split/
     ```

## Next Steps

After successfully splitting your dataset, you can proceed with the following steps:

1. **Model Training**:
   Use the generated splits to train your protein function prediction models. Refer to the training tutorial for detailed instructions.

2. **Evaluation**:
   Evaluate your trained models on the test splits using the `profuse evaluate` command. This benchmarks their performance with metrics like Fmax, AUPR, and AUC. For advanced evaluation options, parameter details, and performance tuning, see the [Evaluation Tutorial](evaluation.md).