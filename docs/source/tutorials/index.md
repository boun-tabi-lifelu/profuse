# Tutorials

This section provides detailed tutorials and examples for using ProFuSE effectively. Each tutorial is designed to guide you through specific tasks, from downloading datasets to evaluating model performance.

```{toctree}
:maxdepth: 1

dataset_download
dataset_creation
split_creation
blastknn_dataset_creation
cafa5_dataset_creation
baseline_training
neural_model_training
ensemble_training
new_model
evaluation
```

## Tutorial Overview

### Dataset Preparation
- **[Dataset Download](dataset_download.md)**: Learn how to download datasets, including UniProt, GO annotations, and pre-configured benchmarks like CAFA5 and BlastKNN.
- **[Dataset Creation](dataset_creation.md)**: Step-by-step guide to creating custom datasets with sequences and structures.
- **[Dataset Splitting](split_creation.md)**: Instructions for splitting datasets into train/validation/test subsets using various strategies.
- **[BlastKNN Dataset Creation](blastknn_dataset_creation.md)**: Complete tutorial for generating BlastKNN benchmark using CLI commands or automated Hydra pipeline.
- **[CAFA5 Dataset Creation](cafa5_dataset_creation.md)**: Complete tutorial for generating CAFA5 three-way temporal benchmark using CLI commands or automated Hydra pipeline.

### Model Training
- **[Training Alignment-Based Baselines](baseline_training.md)**: Comprehensive guide to training BLAST, Diamond, and MMseqs2 baselines. Covers pipeline architecture, database creation, scoring schemes, and performance optimization.
- **[Training Neural Models](neural_model_training.md)**: In-depth tutorial on training DeepGOPlus, PO2GO (OneHot and Transformer GO encoder variants), and other neural models. Explains GO encoder-based multi-modal approaches, support threshold mechanism, label space pruning, training loops, and configuration options.
- **[Training Ensemble Models](ensemble_training.md)**: Complete guide to creating ensembles that combine neural and alignment-based methods. Covers auto-detection, weight tuning, multi-member ensembles, and advanced techniques.

### Advanced Topics
- **[Adding a New Model](new_model.md)**: Guidelines for incorporating new models into the ProFuSE framework.
- **[Evaluation](evaluation.md)**: Advanced evaluation options, parameter tuning, and performance optimization for benchmarking models.

```{note}
**Additional Scripts and Examples**

The `experiments/scripts/` directory contains many production-ready scripts for dataset creation, training and evaluation. While this tutorial section covers the most common workflows (Diamond, MMseqs2, DeepGOPlus, and ensemble training), you'll find additional scripts for:

- Different baseline methods
- Alternative neural architectures
- Various ensemble combinations
- Multi-aspect training pipelines
- Hyperparameter sweep configurations

Feel free to explore and adapt these scripts for your research. They follow the same patterns explained in the tutorials and provide practical examples of advanced configurations.
```

## Pipeline Approaches

ProFuSE offers two approaches for dataset creation:

1. **CLI Approach**: Use individual `profuse` commands for step-by-step control. Ideal for learning the workflow and customizing individual steps.

2. **Hydra Pipeline**: Use `python -m profuse.data_pipeline` for automated end-to-end workflows. Ideal for production use and reproducibility. Pipelines are configuration-driven using Hydra YAML files in `profuse/conf/`.

**Available Pipelines:**
- `pipeline=blastknn`: Two-way temporal split (training/test)
- `pipeline=cafa5`: Three-way temporal split (training/validation/test)
- `pipeline=cafa6`: Future CAFA6 benchmark (when available)

Both approaches produce identical results - choose based on your workflow preferences.

### Creating Custom Pipelines

You can create your own pipelines by defining custom Hydra configuration files in `profuse/conf/`:

1. **Create dataset configuration** (`profuse/conf/dataset_creation/my_custom.yaml`):
   ```yaml
   name: my_custom_benchmark
   description: "My custom benchmark dataset"
   
   sources:
     goa:
       enabled: true
       versions:
         - "2024-01-01"
         - "2024-06-01"
     seq_sources:
       - current-swissprot
   
   filtering:
     evidence_codes:
       - EXP
       - IDA
       - IPI
   
   datasets:
     - name: custom_t0
       goa_version: "2024-01-01"
     - name: custom_t1
       goa_version: "2024-06-01"
   ```

2. **Create split configuration** (`profuse/conf/split_creation/my_custom_split.yaml`):
   ```yaml
   split_name: "my_custom_temporal_split"
   split_type: temporal
   
   split:
     dataset_names:
       - custom_t0
       - custom_t1
   
   output:
     output_name: my-custom-benchmark
   ```

3. **Create pipeline configuration** (`profuse/conf/pipeline/my_custom.yaml`):
   ```yaml
   defaults:
     - /dataset_creation: my_custom
     - /split_creation: my_custom_split
     - _self_
   
   name: "my_custom_pipeline"
   run_dataset_creation: true
   run_split_creation: true
   ```

4. **Run your custom pipeline**:
   ```bash
   python -m profuse.data_pipeline pipeline=my_custom
   ```

This modular configuration system allows you to:
- Define reusable dataset configurations
- Combine different filtering criteria and time points
- Create specialized benchmarks for your research
- Share reproducible pipeline configurations with collaborators

## Getting Started

If you are new to ProFuSE, follow these steps to get started:

1. **Download Datasets**:
   Begin by downloading the required datasets using the `profuse download-dataset` command. Refer to the [Dataset Download Tutorial](dataset_download.md) for details.

2. **Create Custom Datasets**:
   Use the downloaded data to create tailored datasets for your research. See the [Dataset Creation Tutorial](dataset_creation.md).

3. **Split Datasets**:
   Divide your datasets into train, validation, and test subsets for model training and evaluation. Check the [Dataset Splitting Tutorial](split_creation.md).

4. **Generate Benchmark Datasets** (Optional):
   - **BlastKNN**: Generate two-way temporal benchmark using the [BlastKNN Dataset Creation Tutorial](blastknn_dataset_creation.md)
   - **CAFA5**: Generate three-way temporal benchmark using the [CAFA5 Dataset Creation Tutorial](cafa5_dataset_creation.md)
   - **Automated Pipeline**: Use `python -m profuse.data_pipeline pipeline=blastknn` or `pipeline=cafa5` for one-command generation

5. **Train Models**:
   Choose the appropriate training approach for your research:
   - **Alignment-Based Baselines**: Train Diamond or MMseqs2 baselines using the [Baseline Training Tutorial](baseline_training.md). These methods transfer annotations from homologous proteins.
   - **Neural Models**: Train DeepGOPlus, PO2GO (OneHot and Transformer GO encoders), or other deep learning models using the [Neural Model Training Tutorial](neural_model_training.md). Learn about GO encoder-based multi-modal approaches, support threshold filtering, and label space pruning.
   - **Ensemble Models**: Combine neural and alignment-based predictions using the [Ensemble Training Tutorial](ensemble_training.md) to achieve superior performance.

6. **Evaluate Performance**:
   Benchmark your trained models against standard metrics (Fmax, Smin, AUPR) using the [Evaluation Tutorial](evaluation.md).

7. **Extend ProFuSE**:
   Add new models or customize the framework to suit your needs. Refer to the [Adding a New Model Tutorial](new_model.md).