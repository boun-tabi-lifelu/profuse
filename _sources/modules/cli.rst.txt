CLI Module
==========

``profuse.cli`` is the command-line interface of profuse: it downloads and creates datasets, splits them, trains models and baselines, predicts, combines predictions and evaluates them.

Main Commands
-------------

Commands:

- ``download-dataset``: Download protein data from various sources
- ``create-dataset``: Create custom protein datasets
- ``create-split``: Split datasets for machine learning
- ``train``: Train a neural model (Hydra overrides, as ``python -m profuse.train``)
- ``inference``: Predict with a trained model (Hydra overrides, as ``python -m profuse.inference``)
- ``ensemble``: Combine prediction files (Hydra overrides, as ``python -m profuse.ensemble``)
- ``embed``: Compute embeddings (Hydra overrides, as ``python -m profuse.embed_protein``)
- ``baseline``: Run an alignment or naive baseline (Hydra overrides, as ``python -m profuse.baseline``)
- ``train-baseline``: Train and evaluate baseline models
- ``evaluate``: Evaluate protein function predictions
- ``plot-pr-curves``: Plot precision-recall curves from saved evaluation results
- ``benchmark``: Work with registered benchmark datasets (``list``, ``show``, ``run``)
- ``collect-predictions``: Combine multi-aspect predictions
- ``embeddings``: Manage precomputed embedding artifacts (``push``, ``push-parquet``)
- ``models``: Manage trained model artifacts (``push``)

The Hydra commands (``train``, ``inference``, ``ensemble``, ``embed``, ``baseline``) pass their arguments unchanged to the module, so they take Hydra overrides, ``--cfg job`` and ``-m``; ``--help`` prints the Hydra help.

For usage examples, see :doc:`../quickstart`.

API Reference
-------------

.. autofunction:: profuse.cli.cli

.. autofunction:: profuse.cli.download_dataset

.. autofunction:: profuse.cli.create_dataset

.. autofunction:: profuse.cli.create_split

.. autofunction:: profuse.cli.train_baseline

.. autofunction:: profuse.cli.evaluate

.. autofunction:: profuse.cli.plot_pr_curves_command

.. autofunction:: profuse.cli.benchmark

.. autofunction:: profuse.cli.collect_predictions

.. autofunction:: profuse.cli.embeddings

.. autofunction:: profuse.cli.models

