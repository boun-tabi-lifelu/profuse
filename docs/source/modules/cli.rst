CLI Module
==========

The CLI module provides the command-line interface for profuse, enabling users to download datasets, create custom datasets, split data, train baselines, and evaluate predictions.

Main Commands
-------------

The profuse CLI includes the following commands:

- ``download-dataset``: Download protein data from various sources
- ``create-dataset``: Create custom protein datasets
- ``create-split``: Split datasets for machine learning
- ``train-baseline``: Train alignment-based baseline models
- ``evaluate``: Evaluate protein function predictions
- ``benchmark``: Work with registered benchmark datasets
- ``collect-predictions``: Combine multi-aspect predictions

For detailed usage examples, see the :doc:`../quickstart` guide.

API Reference
-------------

.. autofunction:: profuse.cli.cli

.. autofunction:: profuse.cli.download_dataset

.. autofunction:: profuse.cli.create_dataset

.. autofunction:: profuse.cli.create_split

.. autofunction:: profuse.cli.train_baseline

.. autofunction:: profuse.cli.evaluate

.. autofunction:: profuse.cli.benchmark

.. autofunction:: profuse.cli.collect_predictions

