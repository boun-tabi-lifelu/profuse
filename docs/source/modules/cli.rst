CLI Module
==========

``profuse.cli`` is the command-line interface of profuse: it downloads and creates datasets, splits them, trains baselines and evaluates predictions.

Main Commands
-------------

Commands:

- ``download-dataset``: Download protein data from various sources
- ``create-dataset``: Create custom protein datasets
- ``create-split``: Split datasets for machine learning
- ``train-baseline``: Train alignment-based baseline models
- ``evaluate``: Evaluate protein function predictions
- ``benchmark``: Work with registered benchmark datasets
- ``collect-predictions``: Combine multi-aspect predictions

For usage examples, see :doc:`../quickstart`.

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

