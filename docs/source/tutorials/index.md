# Tutorials

This section provides detailed tutorials and examples for using ProFuSE effectively. Each tutorial is designed to guide you through specific tasks, from downloading datasets to evaluating model performance.

```{toctree}
:maxdepth: 1

dataset_download
dataset_creation
split_creation
blastknn_dataset_creation
new_model
evaluation
```

## Tutorial Overview

- **[Dataset Download](dataset_download.md)**: Learn how to download datasets, including UniProt, GO annotations, and pre-configured benchmarks like CAFA5 and BlastKNN.
- **[Dataset Creation](dataset_creation.md)**: Step-by-step guide to creating custom datasets with sequences and structures.
- **[Dataset Splitting](split_creation.md)**: Instructions for splitting datasets into train/validation/test subsets using various strategies.
- **[BlastKNN Dataset Creation](blastknn_dataset_creation.md)**: Complete tutorial for generating BlastKNN-style temporal benchmarks using only the ProFuSE pipeline.
- **[Adding a New Model](new_model.md)**: Guidelines for incorporating new models into the ProFuSE framework.
- **[Evaluation](evaluation.md)**: Advanced evaluation options, parameter tuning, and performance optimization for benchmarking models.

## Getting Started

If you are new to ProFuSE, follow these steps to get started:

1. **Download Datasets**:
   Begin by downloading the required datasets using the `profuse download-dataset` command. Refer to the [Dataset Download Tutorial](dataset_download.md) for details.

2. **Create Custom Datasets**:
   Use the downloaded data to create tailored datasets for your research. See the [Dataset Creation Tutorial](dataset_creation.md).

3. **Split Datasets**:
   Divide your datasets into train, validation, and test subsets for model training and evaluation. Check the [Dataset Splitting Tutorial](split_creation.md).

4. **Generate BlastKNN Benchmark** (Optional):
   Generate temporal benchmarks following the BlastKNN methodology using the [BlastKNN Dataset Creation Tutorial](blastknn_dataset_creation.md).

5. **Train and Evaluate Models**:
   Train your models on the curated datasets and evaluate their performance using the [Evaluation Tutorial](evaluation.md).

6. **Extend ProFuSE**:
   Add new models or customize the framework to suit your needs. Refer to the [Adding a New Model Tutorial](new_model.md).