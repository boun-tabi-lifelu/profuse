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

.. automodule:: profuse.models.encoders.base
   :members:
   :undoc-members:
   :show-inheritance:
   :ignore-module-all:

.. automodule:: profuse.models.encoders.sequence.cnn
   :members:
   :undoc-members:
   :show-inheritance:
   :ignore-module-all:

.. automodule:: profuse.models.encoders.sequence.esm
   :members:
   :undoc-members:
   :show-inheritance:
   :ignore-module-all:

.. automodule:: profuse.models.encoders.sequence.interplm
   :members:
   :undoc-members:
   :show-inheritance:
   :ignore-module-all:

.. automodule:: profuse.models.encoders.sequence.interprot
   :members:
   :undoc-members:
   :show-inheritance:
   :ignore-module-all:

.. automodule:: profuse.models.encoders.structure.gnn
   :members:
   :undoc-members:
   :show-inheritance:
   :ignore-module-all:

.. automodule:: profuse.models.encoders.go.simple
   :members:
   :undoc-members:
   :show-inheritance:
   :ignore-module-all:

.. automodule:: profuse.models.encoders.go.transformer_go
   :members:
   :undoc-members:
   :show-inheritance:
   :ignore-module-all:

.. automodule:: profuse.models.encoders.go.sbert
   :members:
   :undoc-members:
   :show-inheritance:
   :ignore-module-all:

.. automodule:: profuse.models.encoders.go.pretrained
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

.. automodule:: profuse.models.fusion.base
   :members:
   :undoc-members:
   :show-inheritance:
   :ignore-module-all:

.. automodule:: profuse.models.fusion.latent_fusion
   :members:
   :undoc-members:
   :show-inheritance:
   :ignore-module-all:

.. automodule:: profuse.models.fusion.mlp_fusion
   :members:
   :undoc-members:
   :show-inheritance:
   :ignore-module-all:

.. automodule:: profuse.models.fusion.cross_attn_fusion
   :members:
   :undoc-members:
   :show-inheritance:
   :ignore-module-all:

.. automodule:: profuse.models.fusion.adaaf
   :members:
   :undoc-members:
   :show-inheritance:
   :ignore-module-all:

.. automodule:: profuse.models.fusion.go_attention_fusion
   :members:
   :undoc-members:
   :show-inheritance:
   :ignore-module-all:

.. automodule:: profuse.models.fusion.go_global_fusion
   :members:
   :undoc-members:
   :show-inheritance:
   :ignore-module-all:

.. automodule:: profuse.models.fusion.go_residue_attention_fusion
   :members:
   :undoc-members:
   :show-inheritance:
   :ignore-module-all:

.. automodule:: profuse.models.fusion.within_modality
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

.. automodule:: profuse.models.pooling.base
   :members:
   :undoc-members:
   :show-inheritance:
   :ignore-module-all:

.. automodule:: profuse.models.pooling.attention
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

.. automodule:: profuse.models.prediction_heads.base
   :members:
   :undoc-members:
   :show-inheritance:
   :ignore-module-all:

.. automodule:: profuse.models.prediction_heads.classifier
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

.. automodule:: profuse.models.losses.base
   :members:
   :undoc-members:
   :show-inheritance:
   :ignore-module-all:

.. automodule:: profuse.models.losses.classification
   :members:
   :undoc-members:
   :show-inheritance:
   :ignore-module-all:

.. automodule:: profuse.models.losses.zlpr
   :members:
   :undoc-members:
   :show-inheritance:
   :ignore-module-all:

.. automodule:: profuse.models.losses.fbeta
   :members:
   :undoc-members:
   :show-inheritance:
   :ignore-module-all:

.. automodule:: profuse.models.losses.interlabelgo
   :members:
   :undoc-members:
   :show-inheritance:
   :ignore-module-all:

.. automodule:: profuse.models.losses.hierarchy
   :members:
   :undoc-members:
   :show-inheritance:
   :ignore-module-all:

.. automodule:: profuse.models.losses.weighting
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

.. automodule:: profuse.models.ensemble.base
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

