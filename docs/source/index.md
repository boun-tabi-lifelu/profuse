# Welcome to ProFuSE

ProFuSE (Protein Function Sequence and Structure based Evaluation) is a benchmarking library for sequence and structure based protein function prediction. It provides a standardized framework to address the critical challenges in computational biology by offering consistent data pipelines, reproducible benchmarking protocols, and comprehensive evaluation metrics.

## What is ProFuSE?

ProFuSE is designed to solve the reproducibility and standardization problems in protein function prediction research. The field currently suffers from inconsistent evaluation practices, with different studies using varying datasets, splits, and metrics, making it impossible to fairly compare different methods.

The library provides a unified solution that handles the complete workflow from data collection to model evaluation:

**Data Management**
ProFuSE collects and curates protein data from multiple authoritative sources including UniProt for protein sequences and functional annotations, PDB for experimental structures, AlphaFold DB for predicted structural models, and Gene Ontology for hierarchical functional classifications. The system includes quality control mechanisms and automated filtering based on GO evidence codes.

**Dataset Creation and Splitting** 
The library supports multiple dataset splitting strategies to ensure fair model comparison. These include random splits for standard benchmarking, temporal splits based on annotation release dates, species-based splits for cross-species evaluation, and similarity-based clustering using both sequence similarity (CD-HIT) and structural similarity (Foldseek).

**Flexible Model Architecture**
ProFuSE features a modular framework that supports both sequence and structure-based approaches. It integrates protein language models like ESM-2 and InterPLM, provides structure encoders for 3D representations, supports multi-modal fusion for combining sequence and structure information, and includes hierarchical prediction capabilities that respect GO term relationships.

**Comprehensive Evaluation**
The evaluation framework implements industry-standard metrics with CAFA compliance, including Fmax (maximum F1-score), AUPR (area under precision-recall curve), AUC (area under ROC curve), and Smin (semantic distance-based evaluation). All metrics properly handle the hierarchical nature of GO term predictions.

## Core Philosophy

ProFuSE is built on the principle that reproducible science requires standardized tools and protocols. By providing a common framework for protein function prediction benchmarking, the library enables researchers to focus on developing better methods rather than reimplementing data processing pipelines.

The modular architecture allows for easy experimentation with different components while maintaining consistency in evaluation protocols. This approach ensures that method comparisons are fair and results are reproducible across different research groups.

## Supported Data Sources and Formats

ProFuSE works with established benchmark datasets including CAFA5 (Critical Assessment of Functional Annotation), PDBch for PDB chain-level predictions, and AFDB for AlphaFold structure-based evaluation. The library also supports custom datasets, allowing researchers to evaluate their methods on proprietary or specialized data while maintaining consistent evaluation standards.

```{toctree}
:caption: Contents
:maxdepth: 2
:hidden:

installation
quickstart
architectural_overview
tutorials/index
```

```{toctree}
:caption: Development
:maxdepth: 1
:hidden:

contributing
license
```

```{toctree}
:caption: API Reference
:maxdepth: 2
:hidden:

modules/data
modules/evaluation
```

## 🤝 Community

ProFuSE is developed by the [TABI Lab](https://tabilab.cmpe.boun.edu.tr/) at Boğaziçi University and is open source under the MIT license. We welcome contributions from the community!

- **GitHub**: [github.com/boun-tabi-lifelu/profuse](https://github.com/boun-tabi-lifelu/profuse)
- **Issues**: Report bugs and request features
- **Discussions**: Ask questions and share ideas
- **Contributing**: See our [contribution guide](contributing.md)

---

*ProFuSE: Enabling reproducible and fair evaluation in structure-based protein function prediction.*

