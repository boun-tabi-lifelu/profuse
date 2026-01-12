# Welcome to ProFuSE

**ProFuSE** (Protein Function Sequence and Structure-based Evaluation) is a comprehensive benchmarking library and toolkit for protein function prediction research. It provides end-to-end solutions for dataset creation, baseline model training, and standardized evaluation with CAFA-compliant metrics.

## What is ProFuSE?

ProFuSE addresses the reproducibility and standardization challenges in protein function prediction by providing:

- **Unified Data Pipeline**: Automated downloading and processing of protein data from UniProt, GO, GOA, SIFTS, PDB, and AlphaFold DB
- **Flexible Dataset Creation**: Build custom datasets with sequence-only or structure-based annotations, filtering, and quality control
- **Intelligent Splitting Strategies**: Multiple splitting methods including sequence similarity, structural similarity, temporal, and random splits
- **Baseline Models**: Built-in alignment-based baselines (BLAST, DIAMOND, MMseqs2, Naive) for benchmarking
- **Advanced Neural Models**: Extensible framework supporting CNNs, Transformers, PLMs (ESM, ProtBERT), GNNs, multimodal fusion, and ensemble methods
- **Comprehensive Evaluation**: CAFA-compliant metrics (Fmax, AUPR, Smin) with hierarchical GO term handling
- **Benchmark Management**: Curated benchmark datasets (CAFA5, BlastKNN) with bundled ontologies and evaluation files

The library handles the complete workflow from raw data to reproducible evaluation results, enabling fair comparison of protein function prediction methods.

## Key Features

### **Data Management & Processing**
- **Multi-Source Integration**: Download and parse data from UniProt (SwissProt), Gene Ontology, GOA annotations, SIFTS mappings, PDB structures, and AlphaFold DB
- **Evidence-Based Filtering**: Filter annotations by GO evidence codes (EXP, IDA, IPI, IMP, IGI, IEP, etc.)
- **GO Term Management**: Automatic propagation of GO annotations using ontology hierarchy, handling of obsolete terms (remove/replace/keep strategies)
- **Quality Control**: Support thresholds for minimum protein-level annotation support, SIFTS-based structure validation
- **Multiple Formats**: Export datasets as JSON or Parquet for optimal performance with large-scale data

### **Dataset Creation & Curation**
- **Sequence-Only Datasets**: Create protein datasets filtered by evidence codes, species, or custom protein ID lists
- **Structure-Based Datasets**: Include experimental structures (PDB) or predicted structures (AlphaFold DB)
- **Chain-Level Extraction**: Extract and annotate individual PDB chains with transferred annotations
- **GOA Integration**: Build datasets from current SwissProt or CAFA5 sequences with GOA annotations
- **Temporal Filtering**: Filter datasets to specific time periods for temporal evaluation scenarios

### **Advanced Splitting Strategies**
- **Sequence Similarity**: CD-HIT-based clustering at multiple identity thresholds (0.3-1.0)
- **Structural Similarity**: Foldseek-based splits for structure-aware evaluation
- **Temporal Splits**: Time-based splits simulating real-world deployment (No-Knowledge and Limited-Knowledge protocols)
- **Three-Way Temporal**: Train/validation/test splits across three chronological releases
- **Random Splits**: Standard train/val/test splitting with configurable ratios
- **Species-Based Splits**: Cross-species evaluation (in development)

### **Model Framework**
ProFuSE provides a comprehensive and extensible framework for protein function prediction, supporting both traditional alignment-based methods and advanced neural architectures.

**Alignment-Based Baselines**:
- **BLAST**: Gold standard seed-and-extend with Smith-Waterman gapped alignment for maximum sensitivity
- **DIAMOND**: Double-indexed search with reduced amino acid alphabet for balanced speed/sensitivity trade-offs
- **MMseqs2**: Cascaded ungapped alignment with iterative profile searches optimized for large-scale database searches
- **Naive**: Frequency-based baseline using most common GO terms from training data

**Advanced Neural Models**:
- **Featurizers**: Support for sequence tokenization (protein language models), structural graphs (from PDB or AlphaFold), and protein-protein interaction features
- **Encoders**: CNN/Transformer-based sequence models, pretrained language models (ESM, ProtBERT), and graph neural networks for structural representations
- **GO Encoders**: MLP or transformer-based encoders capturing semantic and hierarchical relationships in the ontology
- **Fusion & Pooling**: Multimodal architectures integrating sequence, structure, and ontology-derived information
- **Prediction Heads**: Multi-label classification with various loss functions (binary cross-entropy, class-balanced, ontology-aware regularizers)
- **Ensemble Integration**: Combine predictions from neural models, alignment-based methods, and external sources using fixed/learned weighting or meta-learning

**Modular Design**: All components are configurable through a unified system, enabling component-wise evaluation and fair comparison across architectures within a shared experimental framework.

### **Comprehensive Evaluation Framework**
- **CAFA Metrics**: Fmax, AUPR, AUC, Smin with proper hierarchical term handling
- **Information Accretion**: Automatic computation or use of custom IA files for weighted metrics
- **Visualization**: Precision-recall curves, threshold-based performance plots
- **Multi-Aspect Support**: Evaluate MFO, BPO, and CCO predictions separately or combined
- **Memory Efficient**: Streaming evaluation for large-scale predictions
- **Parallel Processing**: Multi-core support for faster evaluation

### **Benchmark Management**
- **Registered Benchmarks**: Pre-configured datasets with bundled GO ontologies and IA files
- **CAFA5**: Complete CAFA5 challenge dataset with train/test splits
- **BlastKNN**: Blast-based K-nearest neighbor benchmark dataset
- **Auto-Download**: Automatic dataset retrieval with integrity validation
- **Consistent Evaluation**: Standardized protocols ensuring fair method comparison

## Why ProFuSE?

### Reproducibility First
The protein function prediction field faces significant reproducibility challenges due to inconsistent data processing, varying evaluation protocols, and non-standardized metrics. ProFuSE provides:
- **Version-Controlled Datasets**: Explicit versioning of UniProt, GO, and GOA releases
- **Deterministic Splits**: Reproducible train/val/test splits with fixed random seeds
- **Built-in Models**: Alignment-Based Baselines and Advanced Neural Models
- **Standardized Metrics**: CAFA-compliant evaluation ensuring consistent method comparison
- **Complete Provenance**: Metadata tracking for all dataset creation and processing steps

### Easy to Use
ProFuSE is designed for researchers at all levels:
- **Simple CLI**: Intuitive command-line interface for all operations
- **Comprehensive Documentation**: Step-by-step tutorials and API reference
- **Sensible Defaults**: Works out-of-the-box with minimal configuration
- **Flexible Configuration**: Extensive customization options when needed

## **Research & Development**
- Develop and benchmark new protein function prediction algorithms
- Compare your method against standardized baselines
- Create custom datasets for specialized research domains
- Evaluate on temporal splits to simulate real-world deployment

```{toctree}
:caption: Getting Started
:maxdepth: 2
:hidden:

installation
quickstart
architectural_overview
```

```{toctree}
:caption: Tutorials
:maxdepth: 2
:hidden:

tutorials/index
tutorials/dataset_creation
tutorials/split_creation
tutorials/evaluation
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

modules/cli
modules/data
modules/models
modules/evaluation
```

## Citation

If you use ProFuSE in your research, please cite:

```bibtex
@article{profuse2025,
  title={ProFuSE: Protein Function Prediction through Sequence and Structure-based Evaluation},
  author={TABI Lab, Boğaziçi University},
  journal={Bioinformatics},
  year={2025},
  note={In preparation}
}
```

## 🤝 Community

ProFuSE is developed by the [TABI Lab](https://tabilab.cmpe.boun.edu.tr/) at Boğaziçi University and is open source under the MIT license. We welcome contributions from the community!

- **GitHub**: [github.com/boun-tabi-lifelu/profuse](https://github.com/boun-tabi-lifelu/profuse)
- **Issues**: Report bugs and request features
- **Discussions**: Ask questions and share ideas
- **Contributing**: See our [contribution guide](contributing.md)

---

*ProFuSE: Enabling reproducible and fair evaluation in sequence and structure-based protein function prediction.*

