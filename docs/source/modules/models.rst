Models Module
=============

The models module provides a comprehensive framework for protein function prediction, including alignment-based baselines and advanced neural architectures.

Overview
--------

profuse supports two categories of models:

1. **Alignment-Based Baselines**: BLAST, DIAMOND, MMseqs2, and Naive frequency-based methods
2. **Neural Models**: Modular architectures with featurizers, encoders, fusion layers, and prediction heads

Baseline Models
---------------

profuse provides built-in alignment-based baseline methods for protein function prediction.

Available baselines:

- **BLAST**: Gold standard seed-and-extend with Smith-Waterman gapped alignment
- **DIAMOND**: Double-indexed search with reduced amino acid alphabet
- **MMseqs2**: Cascaded ungapped alignment with iterative profile searches
- **Naive**: Frequency-based baseline using most common GO terms

These can be trained using the CLI command::

    profuse train-baseline [blast|diamond|mmseqs2|naive] --dataset <path> --output <path>

For detailed usage, see :doc:`../quickstart`.

Neural Model Architecture
-------------------------

profuse's neural models follow a modular design with the following components.

Featurizers
^^^^^^^^^^^

Handle input protein representations including sequences, structures, and precomputed embeddings.

.. automodule:: profuse.features.base
   :members:
   :undoc-members:
   :show-inheritance:
   :ignore-module-all:

.. automodule:: profuse.features.embedding_archive
   :members:
   :undoc-members:
   :show-inheritance:
   :ignore-module-all:

.. automodule:: profuse.features.embedding_registry
   :members:
   :undoc-members:
   :show-inheritance:
   :ignore-module-all:

Encoders
^^^^^^^^

Process protein representations with various neural architectures.

.. automodule:: profuse.models.encoders
   :members:
   :undoc-members:
   :show-inheritance:
   :ignore-module-all:

Fusion Modules
^^^^^^^^^^^^^^

Combine multimodal information from different protein representations.

.. automodule:: profuse.models.fusion
   :members:
   :undoc-members:
   :show-inheritance:
   :ignore-module-all:

Pooling Modules
^^^^^^^^^^^^^^^

Various pooling mechanisms for sequence and graph representations.

.. automodule:: profuse.models.pooling
   :members:
   :undoc-members:
   :show-inheritance:
   :ignore-module-all:

Prediction Heads
^^^^^^^^^^^^^^^^

Multi-label classification heads with various loss functions.

.. automodule:: profuse.models.prediction_heads
   :members:
   :undoc-members:
   :show-inheritance:
   :ignore-module-all:

Loss Functions
^^^^^^^^^^^^^^

Custom loss functions for protein function prediction.

.. automodule:: profuse.models.losses
   :members:
   :undoc-members:
   :show-inheritance:
   :ignore-module-all:

Ensemble Models
^^^^^^^^^^^^^^^

Combine predictions from multiple sources with flexible weighting strategies.

.. automodule:: profuse.models.ensemble
   :members:
   :undoc-members:
   :show-inheritance:
   :ignore-module-all:

Model Utilities
^^^^^^^^^^^^^^^

Helper functions and utilities for model construction.

.. automodule:: profuse.models.utils
   :members:
   :undoc-members:
   :show-inheritance:
   :ignore-module-all:

