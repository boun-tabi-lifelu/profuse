# ProFuSE

#### A Comprehensive Benchmarking Library for Protein Function Prediction

[![PyPI](https://img.shields.io/pypi/v/profuse)](https://pypi.org/project/profuse/)
[![Conda](https://img.shields.io/conda/v/conda-forge/profuse?label=conda&color=success)](https://anaconda.org/conda-forge/profuse)
[![PyPI - Downloads](https://img.shields.io/pypi/dm/profuse)](https://pypi.org/project/profuse/)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/profuse)](https://pypi.org/project/profuse/)
[![Code license](https://img.shields.io/badge/Code%20License-MIT-green.svg)](https://github.com/boun-tabi-lifelu/profuse/blob/main/LICENSE)
[![GitHub Repo stars](https://img.shields.io/github/stars/boun-tabi-lifelu/profuse)](https://github.com/boun-tabi-lifelu/profuse/stargazers)
[![arXiv](https://img.shields.io/badge/arxiv-ID.svg)](https://arxiv.org/pdf/<arxiv-ID>.pdf)

## What is ProFuSE?

**ProFuSE** (Protein Function Sequence and Structure based Evaluation) is a comprehensive Python library designed to standardize and streamline the benchmarking of protein function prediction methods. Built specifically for the computational biology and bioinformatics community, ProFuSE addresses the critical need for reproducible and fair comparison of protein function prediction algorithms.

### The Problem ProFuSE Solves

The protein function prediction field currently suffers from **inconsistent evaluation practices**, with different studies using varying datasets, splits, and metrics, making it impossible to fairly compare different methods. This leads to:

- **Reproducibility issues** - Studies are difficult to reproduce due to different data processing pipelines
- **Data leakage** - Temporal and similarity-based leakage can inflate performance estimates  
- **Unfair comparisons** - Methods evaluated on different datasets cannot be meaningfully compared
- **Technical barriers** - Researchers spend significant time reimplementing data processing rather than developing novel methods

### How ProFuSE Addresses These Challenges

ProFuSE provides a **unified solution** that handles the complete workflow from data collection to model evaluation:

**Unified Data Management**  
ProFuSE collects and curates protein data from multiple authoritative sources including UniProt for protein sequences and functional annotations, PDB for experimental structures, AlphaFold DB for predicted structural models, and Gene Ontology for hierarchical functional classifications. The system includes automated quality control mechanisms and filtering based on GO evidence codes, ensuring consistent and high-quality datasets.

**Robust Dataset Creation and Splitting**  
The library supports multiple dataset splitting strategies to ensure fair model comparison: random splits for standard benchmarking, temporal splits based on annotation release dates (2-way and 3-way), species-based splits for cross-organism evaluation, and similarity-based clustering using both sequence similarity (CD-HIT) and structural similarity (Foldseek). All splits are reproducible and follow established protocols like CAFA5/6.

**Flexible Model Architecture**  
ProFuSE features a modular framework supporting both sequence and structure-based approaches. It integrates state-of-the-art protein language models like ESM-2 and InterPLM, provides structure encoders for 3D representations, supports multi-modal fusion for combining sequence and structure information, and includes hierarchical prediction capabilities that respect GO term relationships.

**Comprehensive Evaluation Framework**  
The evaluation system implements industry-standard metrics with CAFA compliance, including Fmax (maximum F1-score), AUPR (area under precision-recall curve), AUC (area under ROC curve), and Smin (semantic distance-based evaluation). All metrics properly handle the hierarchical nature of GO term predictions and provide statistical significance testing.

**Developer-Friendly Tools**  
ProFuSE offers both command-line interfaces for easy operation and Python APIs for programmatic access. The system integrates with Hydra for flexible experiment configuration and PyTorch Lightning for scalable training, making it accessible to both newcomers and experienced researchers.

### Core Philosophy

ProFuSE is built on the principle that **reproducible science requires standardized tools and protocols**. By providing a common framework for protein function prediction benchmarking, the library enables researchers to focus on developing better methods rather than reimplementing data processing pipelines.

The modular architecture allows for easy experimentation with different components while maintaining consistency in evaluation protocols. This approach ensures that method comparisons are fair and results are reproducible across different research groups.

### Supported Data Sources

ProFuSE works with established benchmark datasets including **CAFA5** (Critical Assessment of Functional Annotation), **PDBch** for PDB chain-level predictions, and **AFDB** for AlphaFold structure-based evaluation. The library also supports custom datasets, allowing researchers to evaluate their methods on proprietary or specialized data while maintaining consistent evaluation standards.

## Installation

```bash
pip install profuse
```

## Documentation

For comprehensive documentation including installation guides, tutorials, API reference, and examples:

**📚 [ProFuSE Documentation](file:///Users/omerozanmart/Desktop/profuse/docs/_build/html/index.html)**

The documentation covers:
- **[Installation Guide](file:///Users/omerozanmart/Desktop/profuse/docs/_build/html/installation.html)** - Detailed setup instructions
- **[Quick Start](file:///Users/omerozanmart/Desktop/profuse/docs/_build/html/quickstart.html)** - Get up and running quickly
- **[Tutorials](file:///Users/omerozanmart/Desktop/profuse/docs/_build/html/tutorials/index.html)** - Step-by-step guides for common workflows
- **[API Reference](file:///Users/omerozanmart/Desktop/profuse/docs/_build/html/modules/data.html)** - Complete module documentation
- **[Architecture Overview](file:///Users/omerozanmart/Desktop/profuse/docs/_build/html/architectural_overview.html)** - System design and components

## Citation

If you use ProFuSE in your research, please cite our paper:

```bibtex
@article{profuse2024,
  title={ProFuSE: A Benchmarking Library for Protein Function Prediction},
  author={[Authors]},
  journal={[Journal]},
  year={2024},
  publisher={[Publisher]}
}
```

## Contributing

We welcome contributions from the community! See our [Contributing Guide](file:///Users/omerozanmart/Desktop/profuse/docs/_build/html/contributing.html) for details.

## Support

- **Issues**: [GitHub Issues](https://github.com/boun-tabi-lifelu/profuse/issues) - Report bugs and request features
- **Discussions**: [GitHub Discussions](https://github.com/boun-tabi-lifelu/profuse/discussions) - Ask questions and share ideas
- **Documentation**: [Full Documentation](file:///Users/omerozanmart/Desktop/profuse/docs/_build/html/index.html) - Complete guides and references
---

ProFuSE is released under the MIT License. See [LICENSE](LICENSE) for details.

---

*ProFuSE is developed and maintained by the [TABILab](https://tabilab.cmpe.bogazici.edu.tr) at Boğaziçi University.*