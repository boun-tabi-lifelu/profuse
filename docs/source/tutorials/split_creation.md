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