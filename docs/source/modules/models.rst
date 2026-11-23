Models Module
=============

The models module contains the alignment-based baselines and the components of the neural models.

Overview
--------

profuse supports two categories of models:

1. **Alignment-Based Baselines**: BLAST, DIAMOND, MMseqs2, and Naive frequency-based methods
2. **Neural Models**: featurizers, encoders, fusion layers and prediction heads

Baseline Models
---------------

Available baselines:

- **BLAST**: Seed-and-extend with Smith-Waterman gapped alignment
- **DIAMOND**: Double-indexed search with reduced amino acid alphabet
- **MMseqs2**: Cascaded ungapped alignment with iterative profile searches
- **Naive**: Frequency-based baseline using most common GO terms

They are trained with the CLI command::

    profuse train-baseline [blast|diamond|mmseqs2|naive] --dataset <path> --output <path>

For usage, see :doc:`../quickstart`.

Neural Model Architecture
-------------------------

The neural models are assembled from the following components.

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

Neural encoders of protein representations.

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

Pooling for sequence and graph representations.

.. automodule:: profuse.models.pooling
   :members:
   :undoc-members:
   :show-inheritance:
   :ignore-module-all:

Prediction Heads
^^^^^^^^^^^^^^^^

Multi-label classification heads.

.. automodule:: profuse.models.prediction_heads
   :members:
   :undoc-members:
   :show-inheritance:
   :ignore-module-all:

Loss Functions
^^^^^^^^^^^^^^

Loss functions for protein function prediction.

.. automodule:: profuse.models.losses
   :members:
   :undoc-members:
   :show-inheritance:
   :ignore-module-all:

Ensemble Models
^^^^^^^^^^^^^^^

Combine predictions from multiple sources with weighting strategies.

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

